"""Pipeline V2 — Step 4c: Filter Summary Graph Links (batch mode).

Mirrors step1c for dialogue: post-filters summary causal links using the same
speech act theory prompt. Uses OpenAI Batch API or parallel workers.

Summary graphs are smaller (~50-70 sentences, ~100-200 links) so this is
much cheaper and faster than dialogue filtering.

Usage:
  # Prepare batch
  python step4c_filter_summary.py prepare --sg sg_structured_n250.json \
    --out filter_sg_batch.jsonl

  # Submit batch
  python step4c_filter_summary.py submit --batch-file filter_sg_batch.jsonl

  # Check status + download + cache
  python step4c_filter_summary.py status --batch-id batch_xxx \
    --batch-input filter_sg_batch.jsonl --out filter_sg_output.jsonl

  # Apply results
  python step4c_filter_summary.py apply --sg sg_structured_n250.json \
    --results filter_sg_output.jsonl --out sg_filtered_n250.json

  # Or just run with parallel workers (faster for small graphs)
  python step4c_filter_summary.py run --sg sg_structured_n250.json \
    --out sg_filtered_n250.json --workers 16
"""
import json, os, sys, time, argparse
import concurrent.futures
import requests
from collections import defaultdict, deque, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (OPENAI_KEY, _cache_key, _cache_get, _cache_set,
                    _cache_stats)

# Use same filter model and prompt as step1c for consistency
FILTER_MODEL = "gpt-5.4-mini"

# ── Same V5 filter prompt as step1c (speech act theory) ────────────────
#
# Grounded in:
#   - Speech Act Theory (Austin 1962, Searle 1969)
#   - Force Dynamics (Talmy 1988)
#   - Topological Ordering Bias (Yamin et al. 2024)
#   - Centering Theory (Grosz, Joshi & Weinstein 1995)

FILTER_SYSTEM = """You audit causal links between sentences in a narrative summary.

NOTE: Summaries are written in narrative prose by a single author. Unlike dialogue
(where different speakers take turns), a summary has one narrator describing a sequence
of events. Adjacent sentences that continue describing the same event sequence ARE
often genuinely causal — treat narrative continuations as valid unless clearly unrelated.

## Formal definition: when does A cause B in a narrative summary?

A causes B if A describes an event/action/state that is a DIRECT REASON for the event in B.
Same definition as for dialogue causation (speech act theory + force dynamics):

1. SPEECH ACT TRIGGER (Austin 1962, Searle 1969): A describes a speech act (question, request,
   command, assertion, joke, threat) that elicits the event in B.
   Examples: "Vex asks about Kima" → "The bartender reveals Kima stayed at the inn"

2. INFORMATIONAL TRIGGER: A provides information that directly changes the course of action in B.
   Examples: "They learn the mine is dangerous" → "They decide to prepare weapons"

3. FORCE DYNAMICS (Talmy 1988): A describes an action whose outcome is B, OR A removes a blocker
   that enables B. Both "causing" and "letting" count.
   Examples: "Grog refused to kill the elder" → "He was exiled from his herd"
   Examples: "Pike healed Grog" → "He survived and joined her"

4. NARRATIVE CONTINUATION / ELABORATION: B elaborates, specifies, or is a direct next step
   of what A describes. This includes:
   - Same agent continues: "Percy watched his family destroyed" → "He escaped with his sister"
   - Same topic elaborated: "Donations will be accepted" → "Half goes to charity 826LA"
   - Specification: "Allura requests aid" → "She reveals Kima warned of evil beneath the city"
   - Contrasting outcome: "Keyleth fails to touch Balgus" → "Vex succeeds by stroking his ego"
   NOT continuation: "Keyleth tries flirting with Balgus" → "Scanlan and Grog find lady companionship elsewhere" (different agents, different scene, independent actions)

## When A does NOT cause B

- TOPIC CHANGE: A and B describe UNRELATED events that happen to be adjacent in the summary.
  The narrator moved to a new topic. Key signal: different characters, different location,
  different scene — with no causal connection between them.
  Example: "Keyleth's father sent her on a quest" → "Percy's backstory is darker"
  (Two unrelated character backstories placed adjacent — no causation)

- PARALLEL EVENTS: A and B happen in the same time period but are independent actions by
  different characters. Just because the narrator mentions them together doesn't mean one caused
  the other.
  Example: "Percy and Keyleth make comment cards" → "Scanlan and Grog find companionship"
  (Simultaneous independent actions — not causal)

- THEMATIC/EXISTENCE LINKS: The reason says A involves an entity (character, item, location)
  and B also involves that entity, so A "explains" B. Entity existence is not causation.
  Example: "Vex has a bear named Trinket" → "Trinket is prodded into a fight" (50 sentences later)
  (Trinket existing doesn't CAUSE the fight — many independent events led to that situation)

- TRANSITIVE CHAIN: The reason traces a path through intermediate events not mentioned in SOURCE.
  Key signal: the reason says "leads to X which leads to Y" naming events not in the source.

- WRONG ATTRIBUTION: The reason describes event X causing TARGET, but X is not what SOURCE says.

- SELF-CONTRADICTORY: The reason says "no causal link" or "unrelated."

## Examples

KEEP — action→consequence:
  "Grog refused to kill an elderly gnome" → "He was exiled and left near death"
  REASON: "Grog's refusal directly led to his punishment and exile"

KEEP — narrative continuation:
  "Mercer welcomes viewers to the first episode" → "He explains the show is loosely house-ruled"
  REASON: "Mercer's opening leads directly into his explanation of the format"

KEEP — same-topic elaboration:
  "Donations will be accepted in the following weeks" → "Half goes to charity 826LA"
  REASON: "The donation announcement leads directly to specifying where donations go"

KEEP — specification/reveal:
  "Allura requests the party's aid" → "She reveals Kima warned of an evil presence beneath the city"
  REASON: "Allura's request leads to her explaining why — Kima's warning"

KEEP — contrasting outcome (same scene):
  "Keyleth tries to stroke Balgus's arm and gets slapped away" → "Vex has better luck stroking his ego"
  REASON: "Keyleth's failed attempt leads to Vex trying a different approach"

KEEP — request→response:
  "Scanlan inquires about rooms for the night" → "Adra warns them not to cause trouble"
  REASON: "Asking for rooms leads to the innkeeper setting ground rules"

KEEP — speech act:
  "Vex offers a gold piece and asks for a better inn" → "The guard directs them to the Iron Hearth"
  REASON: "Vex's request prompts the guard to suggest a better option"

REJECT — topic change (different characters, no connection):
  "Keyleth's father recognized her talent and sent her on the Aramente" → "Percy's backstory is darker still"
  REASON: "Keyleth's story is followed by Percy's introduction"
  (Unrelated backstories — narrator just moved to the next character)

REJECT — parallel events (different agents, independent actions):
  "Percy and Keyleth spend the night making comment cards" → "Scanlan and Grog find lady companionship"
  REASON: "Percy and Keyleth's evening is followed by Scanlan and Grog's evening"
  (Simultaneous independent activities by different characters)

REJECT — thematic/existence link (entity co-occurrence, not causation):
  "Laura plays Vex, the ranger who has a bear named Trinket" → "Trinket is prodded into a fighting ring" (50 sentences later)
  REASON: "Trinket being Vex's pet bear is why he is the one being prodded"
  (Trinket existing doesn't cause the fight — dozens of independent events intervened)

REJECT — transitive chain:
  "The party enters Kraghammer" → "A naga attacks in the mine"
  REASON: "Entering the city eventually leads to the mine encounter"

## Your task

Read SOURCE, TARGET, and REASON. Ask: does SOURCE describe an event that is a direct reason
for the event in TARGET? Or are these just adjacent sentences about unrelated events?

Return JSON: {"keep": true} if genuine causation, {"keep": false} if topic change, transitive chain, or unrelated."""


def _filter_cache_key(user_prompt):
    return _cache_key(FILTER_MODEL + "_sg_filter_v5", FILTER_SYSTEM,
                      user_prompt, 64)


def _filter_cache_get(user_prompt):
    return _cache_get(_filter_cache_key(user_prompt))


def _filter_cache_set(user_prompt, result):
    _cache_set(_filter_cache_key(user_prompt), result)


def _build_user_prompt(src, tgt, reason, gap):
    return (f"SOURCE [sent_{src['idx']}]: {src['desc']}\n"
            f"TARGET [sent_{tgt['idx']}] (gap={gap} sentences): {tgt['desc']}\n"
            f"STATED REASON: {reason}\n\n"
            f"Does this reason describe genuine causation where SOURCE "
            f"specifically causes TARGET?")


def _load_sg(path):
    """Load summary graph with reasons."""
    sg = json.load(open(path))
    events = sg["events"]
    links = sg["causal_links"]
    reasons = sg.get("reasons", {})
    event_by_id = {e["id"]: e for e in events}

    # Add index for gap computation
    for i, e in enumerate(events):
        e["_idx"] = i

    return events, links, reasons, event_by_id


def cmd_prepare(args):
    """Prepare batch JSONL for summary link filtering."""
    events, links, reasons, event_by_id = _load_sg(args.sg)

    batch_lines = []
    cached_verdicts = {}

    for l in links:
        cid = f"{l['cause']}|{l['effect']}"
        reason = reasons.get(cid, "")
        if not reason:
            # Fail closed on missing reason. Mirrors the cmd_run path.
            cached_verdicts[cid] = False
            continue

        src = event_by_id.get(l["cause"], {})
        tgt = event_by_id.get(l["effect"], {})
        src_idx = src.get("_idx", 0)
        tgt_idx = tgt.get("_idx", 0)
        gap = tgt_idx - src_idx

        user_prompt = _build_user_prompt(
            {"idx": src_idx, "desc": src.get("description", "?")},
            {"idx": tgt_idx, "desc": tgt.get("description", "?")},
            reason, gap)

        # Check cache
        cached = _filter_cache_get(user_prompt)
        if cached is not None:
            cached_verdicts[cid] = cached.get("keep", False)
            continue

        request = {
            "custom_id": cid,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": FILTER_MODEL,
                "messages": [
                    {"role": "system", "content": FILTER_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                "max_completion_tokens": 64,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        }
        batch_lines.append(json.dumps(request))

    # Save cached verdicts
    cached_path = (args.out or "filter_sg_batch.jsonl").replace(
        ".jsonl", "_cached.json")
    with open(cached_path, "w") as f:
        json.dump(cached_verdicts, f)

    out_path = args.out or "filter_sg_batch.jsonl"
    with open(out_path, "w") as f:
        f.write("\n".join(batch_lines))

    print(f"Summary graph: {len(events)} sentences, {len(links)} links")
    print(f"  New requests: {len(batch_lines)}")
    print(f"  Already cached: {len(cached_verdicts)}")
    if batch_lines:
        print(f"  Estimated cost: ${len(batch_lines) * 0.00005:.3f}")
    else:
        print(f"  All cached — no batch needed!")


def cmd_submit(args):
    """Upload and submit batch."""
    print("Uploading...", flush=True)
    with open(args.batch_file, "rb") as f:
        resp = requests.post(
            "https://api.openai.com/v1/files",
            headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            data={"purpose": "batch"},
            files={"file": (os.path.basename(args.batch_file), f)})
    file_resp = resp.json()
    if "id" not in file_resp:
        print(f"Upload failed: {file_resp}")
        return

    print("Submitting...", flush=True)
    resp = requests.post(
        "https://api.openai.com/v1/batches",
        headers={"Authorization": f"Bearer {OPENAI_KEY}",
                 "Content-Type": "application/json"},
        json={"input_file_id": file_resp["id"],
              "endpoint": "/v1/chat/completions",
              "completion_window": "24h"})
    batch = resp.json()
    if "id" not in batch:
        print(f"Submit failed: {batch}")
        return
    print(f"Batch ID: {batch['id']}")
    print(f"Status: {batch['status']}")


def cmd_status(args):
    """Check status, download results, cache them."""
    batch_input_prompts = {}
    if args.batch_input:
        with open(args.batch_input) as f:
            for line in f:
                req = json.loads(line)
                batch_input_prompts[req["custom_id"]] = \
                    req["body"]["messages"][1]["content"]

    resp = requests.get(
        f"https://api.openai.com/v1/batches/{args.batch_id}",
        headers={"Authorization": f"Bearer {OPENAI_KEY}"})
    batch = resp.json()
    counts = batch.get("request_counts", {})
    print(f"Status: {batch['status']}")
    print(f"Progress: {counts.get('completed',0)}/{counts.get('total',0)} "
          f"failed={counts.get('failed',0)}")

    if batch["status"] == "completed":
        oid = batch.get("output_file_id")
        if oid:
            resp = requests.get(
                f"https://api.openai.com/v1/files/{oid}/content",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"})
            out_path = args.out or "filter_sg_output.jsonl"
            with open(out_path, "w") as f:
                f.write(resp.text)

            kept = rej = cached_count = 0
            for line in resp.text.strip().split("\n"):
                r = json.loads(line)
                try:
                    verdict = json.loads(
                        r["response"]["body"]["choices"][0]["message"]["content"])
                    if verdict.get("keep"):
                        kept += 1
                    else:
                        rej += 1
                    cid = r.get("custom_id", "")
                    if cid in batch_input_prompts:
                        _filter_cache_set(batch_input_prompts[cid], verdict)
                        cached_count += 1
                except:
                    rej += 1

            print(f"Results: {kept} kept, {rej} rejected "
                  f"({100*kept/max(kept+rej,1):.1f}%)")
            print(f"Cached: {cached_count}")
            print(f"Saved: {out_path}")


def cmd_run(args):
    """Run filtering with parallel workers (no batch API). Best for small
    summary graphs (<200 links)."""
    events, links, reasons, event_by_id = _load_sg(args.sg)

    def api_call_filter(user_prompt):
        cached = _filter_cache_get(user_prompt)
        if cached is not None:
            return cached
        _cache_stats["misses"] += 1
        last_err = "unknown"
        for a in range(4):
            try:
                r = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                    json={"model": FILTER_MODEL,
                          "messages": [
                              {"role": "system", "content": FILTER_SYSTEM},
                              {"role": "user", "content": user_prompt}],
                          "max_completion_tokens": 64,
                          "temperature": 0,
                          "response_format": {"type": "json_object"}},
                    timeout=60)
                res = r.json()
                if "choices" in res:
                    result = json.loads(
                        res["choices"][0]["message"]["content"].strip())
                    _filter_cache_set(user_prompt, result)
                    return result
                last_err = (res.get("error") or {}).get("message", "no choices in response")
                print(f"  WARN: filter API error (retry {a+1}/4): {last_err[:120]}", flush=True)
                if a < 3:
                    time.sleep(5 * (a + 1))
            except Exception as e:
                last_err = str(e)
                print(f"  WARN: filter connection error (retry {a+1}/4): {last_err[:120]}", flush=True)
                if a < 3:
                    time.sleep(5 * (a + 1))
        return None

    print(f"Filtering {len(links)} summary links with {args.workers} workers",
          flush=True)
    t0 = time.time()
    kept_links = []
    removed = 0

    def filter_one(l):
        cid = f"{l['cause']}|{l['effect']}"
        reason = reasons.get(cid, "")
        if not reason:
            # No reason attached → fail closed. Symmetric with step1c.
            # Under normal operation step4b always emits a reason, so this
            # only triggers on rare malformed model output.
            return l, False

        src = event_by_id.get(l["cause"], {})
        tgt = event_by_id.get(l["effect"], {})
        src_idx = src.get("_idx", 0)
        tgt_idx = tgt.get("_idx", 0)
        gap = tgt_idx - src_idx

        user_prompt = _build_user_prompt(
            {"idx": src_idx, "desc": src.get("description", "?")},
            {"idx": tgt_idx, "desc": tgt.get("description", "?")},
            reason, gap)

        result = api_call_filter(user_prompt)
        if result is None:
            raise RuntimeError(
                f"API call failed for {l['cause']}|{l['effect']}. "
                f"Check quota/billing. Cached results are safe.")
        keep = result.get("keep", False)
        return l, keep

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(filter_one, l) for l in links]
        for f in concurrent.futures.as_completed(futures):
            l, keep = f.result()
            if keep:
                kept_links.append(l)
            else:
                removed += 1

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s: {len(kept_links)} kept, "
          f"{removed} removed ({100*len(kept_links)/max(len(links),1):.1f}%)")

    # Save filtered graph (without reasons field)
    out_path = args.out or args.sg.replace(".json", "_filtered.json")
    sg = json.load(open(args.sg))
    sg["causal_links"] = [{"cause": l["cause"], "effect": l["effect"],
                           "strength": l.get("strength", "direct")}
                          for l in kept_links]
    sg["metadata"] = {
        "pre_filter_links": len(links),
        "post_filter_links": len(kept_links),
        "filter_model": FILTER_MODEL,
    }
    # Remove reasons from output (they're in the sidecar file)
    sg.pop("reasons", None)
    with open(out_path, "w") as f:
        json.dump(sg, f, indent=2)
    print(f"Saved: {out_path}")


def cmd_apply(args):
    """Apply batch results to filter summary graph."""
    sg = json.load(open(args.sg))
    links = sg["causal_links"]

    verdicts = {}
    with open(args.results) as f:
        for line in f:
            r = json.loads(line)
            cid = r.get("custom_id", "")
            try:
                v = json.loads(
                    r["response"]["body"]["choices"][0]["message"]["content"])
                verdicts[cid] = v.get("keep", False)
            except:
                verdicts[cid] = False

    # Merge cached verdicts
    cached_path = args.results.replace("_output.jsonl", "_cached.json")
    if os.path.exists(cached_path):
        cached = json.load(open(cached_path))
        verdicts.update(cached)

    kept = [l for l in links
            if verdicts.get(f"{l['cause']}|{l['effect']}", True)]
    removed = len(links) - len(kept)

    print(f"Links: {len(links)} -> {len(kept)} ({removed} removed)")

    out_path = args.out or args.sg.replace(".json", "_filtered.json")
    sg["causal_links"] = kept
    sg.pop("reasons", None)
    sg["metadata"] = {
        "pre_filter_links": len(links),
        "post_filter_links": len(kept),
        "filter_model": FILTER_MODEL,
    }
    with open(out_path, "w") as f:
        json.dump(sg, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 4c: Filter Summary Graph Links")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("prepare")
    p.add_argument("--sg", required=True, help="Structured summary graph JSON")
    p.add_argument("--out", default=None)

    p = sub.add_parser("submit")
    p.add_argument("--batch-file", required=True)

    p = sub.add_parser("status")
    p.add_argument("--batch-id", required=True)
    p.add_argument("--batch-input", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("apply")
    p.add_argument("--sg", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", default=None)

    p = sub.add_parser("run", help="Run with parallel workers (no batch API)")
    p.add_argument("--sg", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=16)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "apply":
        cmd_apply(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        parser.print_help()
