"""Pipeline V2 — Step 1c (v2): Batch-mode causal link filtering via OpenAI Batch API.

Improvements over v1:
  - Uses OpenAI Batch API (50% cheaper, no rate limit issues)
  - Looser definition: keeps question→answer, statement→reaction at any gap
  - Tighter check: verifies reason describes SOURCE→TARGET specifically,
    not some intermediate→TARGET (transitive leak detection)
  - Can run on a subset for analysis before full run

Usage:
  # Prepare batch (small test: first 200 events)
  python step1c_filter_batch.py prepare --graph graph.json --transcript C1E001.json \
    --max-events 200

  # Submit batch
  python step1c_filter_batch.py submit --batch-file filter_batch_input.jsonl

  # Check status
  python step1c_filter_batch.py status --batch-id batch_xxx

  # Apply results
  python step1c_filter_batch.py apply --graph graph.json --results filter_batch_output.jsonl \
    --out graph_filtered.json
"""
import json, os, re, sys, time, argparse
import requests
from collections import defaultdict, deque, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (CAUSATION_DEFINITION, EXTRACT_MODEL, OPENAI_KEY,
                    _cache_key, _cache_get, _cache_set, C1_SPEAKER_MAP)

FILTER_MODEL = "gpt-5.4-mini"


def _filter_cache_key(user_prompt):
    """Cache key for a filter verdict. Includes model+system so prompt changes invalidate."""
    return _cache_key(FILTER_MODEL + "_filter_v5", FILTER_SYSTEM, user_prompt, 64)


def _filter_cache_get(user_prompt):
    """Check if we already have a cached verdict for this filter request."""
    return _cache_get(_filter_cache_key(user_prompt))


def _filter_cache_set(user_prompt, result):
    """Cache a filter verdict."""
    _cache_set(_filter_cache_key(user_prompt), result)

# ── V3 Filter System Prompt ────────────────────────────────────────────
#
# Grounded in linguistic theory for paper methodology:
#
# SPEECH ACT THEORY (Austin 1962, Searle 1969):
#   In dialogue, causality is pragmatic — a speech act (question, request,
#   assertion) by one speaker acts as the causal trigger for the cognitive
#   or verbal event in the next turn. Categories 1 and 2 below.
#
# FORCE DYNAMICS (Talmy 1988):
#   Causation involves a force that changes trajectory. "Communicative force"
#   is our adaptation: SOURCE exerts communicative force on TARGET when SOURCE's
#   content compels, enables, or redirects TARGET's action. Categories 1-3.
#
# TOPOLOGICAL ORDERING BIAS (Yamin et al. 2024,
#   "Failure Modes of LLMs for Causal Reasoning on Narratives"):
#   LLMs assume event A causes event B simply because A was written first,
#   rather than identifying true causal mechanisms. This is the primary
#   failure mode we filter against. Rejection criteria below.
#
# POSITION BIAS IN LONG DIALOGUE (Fan et al. 2024,
#   "Position Debiasing Fine-Tuning for Causal Perception in Long-Term Dialogue"):
#   LLMs fail to capture causal relationships in extensive dialogues,
#   over-relying on positional cues. Supports our filtering approach.
#
# CENTERING THEORY (Grosz, Joshi & Weinstein 1995):
#   Events are tied to discourse entities (speakers, subjects). A causal
#   chain or continuation is valid only if the discourse center is
#   maintained. If focus shifts away for many turns, a same-speaker
#   "continuation" across that gap is not genuine — the center was dropped.
#
# EVENT CAUSALITY IDENTIFICATION (ECI):
#   Standard NLP task — find individual cause-effect pairs. Our extraction
#   (step1b) performs ECI; this filter validates the results against
#   linguistic criteria for genuine causation.

FILTER_SYSTEM = """You audit causal links between dialogue events using speech act theory.

## Formal definition: when does A cause B in dialogue?

A causes B if A exerts a COMMUNICATIVE FORCE that triggers B. Specifically:

1. SPEECH ACT TRIGGER (Austin 1962, Searle 1969): A is a speech act (question, request, command, assertion, joke, threat, offer) that directly elicits B as a response. Jokes, teasing, and provocations ARE speech acts that trigger reactions.
   Examples: question→answer, request→compliance, accusation→defense, joke→laughter, joke→follow-up joke, taunt→retort

2. INFORMATIONAL TRIGGER: A provides information that directly changes the course of action in B. The agent in B must act ON the content of A.
   Examples: "the mine is dangerous"→"party decides to prepare weapons", DM describes threat→player reacts to that specific threat

3. FORCE DYNAMICS (Talmy 1988): A exerts a force that changes B's trajectory, OR A removes a blocker that enables B. Both "causing" and "letting" count.
   Examples: attack→damage, spell cast→effect resolves, door opened→room described, "audio is fixed"→"show continues" (removing blocker enables action), obstacle cleared→party proceeds

4. SAME-SPEAKER CONTINUATION (constrained by Centering Theory): A speaker's utterance continues directly in B, but ONLY if the discourse center was maintained — meaning the same speaker/topic was not interrupted by a long stretch of unrelated turns. A gap of 1-3 turns with brief interjections is fine. A gap of 10+ turns where other speakers held the floor is NOT a continuation — the discourse center shifted away and returned.

## When A does NOT cause B (topological ordering bias)

LLMs systematically assume A causes B simply because A precedes B in the text. This is called TOPOLOGICAL ORDERING BIAS (Yamin et al. 2024). Reject links that exhibit this:

- CHAIN ATTRIBUTION: The reason traces a path A→C→D→...→B through intermediate events. The SOURCE did not directly trigger the TARGET — intervening agents made independent decisions. Key signal: the reason mentions events BETWEEN source and target.
- WRONG AGENT: The reason describes event X triggering TARGET, but X is a different event than SOURCE. Read the SOURCE description carefully — does the reason actually describe what SOURCE did?
- MERE SEQUENCE: The reason uses words like "after", "following", "the conversation continues/shifts/moves on" without identifying a specific communicative force from SOURCE to TARGET.
- TOPIC CO-OCCURRENCE: SOURCE and TARGET involve the same topic but SOURCE did not exert force on TARGET.
- SELF-CONTRADICTORY: The reason says "no causal link" or "unrelated."

## Examples

KEEP — question→answer:
  SOURCE: "Vex asks the bartender if she has seen a halfling"
  TARGET: "The bartender answers with information about the halfling"
  REASON: "Vex's question prompts the bartender to answer"

KEEP — request→compliance:
  SOURCE: "Matt announces player introductions and starts with Travis"
  TARGET: "Travis introduces himself and says he plays Grog"
  REASON: "Matt explicitly starts introductions with Travis, prompting Travis to introduce himself"

KEEP — statement→reaction:
  SOURCE: "Matt corrects Marisha by saying Keyleth is elven"
  TARGET: "Marisha insists that Keyleth is half-elf"
  REASON: "Matt's correction prompts Marisha to push back"

KEEP — same-speaker continuation:
  SOURCE: "Travis begins Grog's character introduction as a barbarian"
  TARGET: "Travis reveals Grog's exile from his herd and his rescue"
  REASON: "T2 is the start of Travis's character intro, which continues into the detailed backstory"

KEEP — joke→reaction (jokes ARE speech acts):
  SOURCE: "Matt jokes around while the audio issue continues"
  TARGET: "Sam jokes that the audience will watch something else"
  REASON: "Matt's joking prompts Sam's follow-up joke about the broken audio"

KEEP — enabling/letting (force dynamics):
  SOURCE: "Zac confirms the audio is fixed and everything is good"
  TARGET: "Matt continues with the show updates and announcements"
  REASON: "Zac confirming the fix lets Matt continue with the show"

KEEP — action→consequence:
  SOURCE: "Scanlan casts Lightning Bolt at the creature"
  TARGET: "Matt resolves the saving throw and calls for damage"
  REASON: "Scanlan's spell cast prompts Matt to resolve the save"

KEEP — information→decision:
  SOURCE: "The DM explains the area is heavily guarded"
  TARGET: "Liam decides not to provoke trouble and heads back"
  REASON: "The DM's explanation causes Liam to decide not to provoke trouble"

REJECT — false continuation (discourse center shifted):
  SOURCE: "Laura introduces Vex'ahlia as a hunter with her bear companion"
  TARGET: "Laura clarifies that her bear is named Trinket" (19 turns later)
  REASON: "Laura clarifies Trinket's name after introducing Vex and her bear"
  (Gap=19 with 5 other players introducing themselves — discourse center shifted away. Not a continuation.)

REJECT — transitive chain:
  SOURCE: "Taliesin suggests finding a place to rest"
  TARGET: "A dwarf recommends the Pig Pits"
  REASON: "The rest suggestion leads to asking dwarves for lodging which leads to the recommendation"

REJECT — wrong agent:
  SOURCE: "Orion introduces Tiberius Stormwind"
  TARGET: "Matt identifies Vex'ahlia as the ranger with the bear"
  REASON: "Laura's introduction of Vex prompts Matt to clarify she is the ranger"
  (The reason describes Laura causing the target, not the source Orion)

REJECT — mere sequence:
  SOURCE: "After Liam finishes introducing Vax'ildan"
  TARGET: "Taliesin follows with his own character introduction"
  REASON: "After Liam finishes, Taliesin follows with his introduction"
  (Just temporal ordering — Liam's intro did not cause Taliesin's)

REJECT — self-contradictory:
  SOURCE: "Laura names her bear Trinket"
  TARGET: "Taliesin introduces Percy"
  REASON: "No causal link; Taliesin's introduction is independent of Laura naming Trinket"

## Your task

Read SOURCE, TARGET, and REASON. Ask: did SOURCE exert a communicative force that directly triggered TARGET? Or is this just topological ordering — SOURCE happened first, so the model assumed causation?

Return JSON: {"keep": true} if genuine communicative force, {"keep": false} if topological ordering or any non-causal pattern."""


def _filter_cache_set_from_batch_result(batch_result, verdict):
    """Cache a batch result verdict. Requires the batch input file to exist
    alongside the output (same directory, _input.jsonl suffix) to reconstruct
    the user prompt for the cache key."""
    # We can't reconstruct the exact user prompt from the custom_id alone,
    # so we store by custom_id as a fallback cache.
    custom_id = batch_result.get("custom_id", "")
    if custom_id:
        fallback_key = _cache_key(FILTER_MODEL + "_filter_v5_cid",
                                  "batch", custom_id, 64)
        _cache_set(fallback_key, verdict)


# Global dict to hold batch input prompts for caching (populated by cmd_status)
_batch_input_prompts = {}


def _load_batch_input_prompts(batch_input_path):
    """Load user prompts from a batch input JSONL for cache key generation."""
    prompts = {}
    if os.path.exists(batch_input_path):
        with open(batch_input_path) as f:
            for line in f:
                req = json.loads(line)
                cid = req["custom_id"]
                user_msg = req["body"]["messages"][1]["content"]
                prompts[cid] = user_msg
    return prompts


def extract_reasons_from_cache(events, episode_data, max_turns):
    """Reconstruct link reasons from the step1b structured cache."""
    turns = episode_data["TURNS"][:max_turns]
    turn_lines = {}
    for i, t in enumerate(turns):
        speaker = t["NAMES"][0] if t["NAMES"] else "???"
        turn_lines[i] = f"[T{i}] {speaker}: {' '.join(t['UTTERANCES'])}"

    sorted_events = sorted(events, key=lambda e: e.get("turn", 0))
    FORWARD = 20

    LINK_SYS = f"""You identify CAUSAL links between dialogue events.

{CAUSATION_DEFINITION}

For the SOURCE event, examine each CANDIDATE and determine if the source
causally leads to it. You MUST return valid JSON with this structure:
{{"connections": [{{"target_id": "event_id", "reason": "brief reason"}}]}}

Only include candidates where there IS a causal link. Empty list is fine."""

    reasons = {}
    found = 0

    for idx in range(len(sorted_events)):
        src = sorted_events[idx]
        src_turn = src.get("turn", 0)
        cands = sorted_events[idx + 1:idx + 1 + FORWARD]
        if not cands:
            continue

        cand_max = max(c.get("turn", 0) for c in cands)
        t_min = max(0, src_turn - 2)
        t_max = min(max_turns - 1, cand_max + 2)
        local_dial = "\n".join(
            turn_lines[t] for t in range(t_min, t_max + 1) if t in turn_lines)

        cand_text = "\n".join(
            f"  - [{c['id']}] T{c.get('turn', 0)}: {c['description']}"
            for c in cands)

        user = (f"DIALOGUE CONTEXT (T{t_min}-T{t_max}):\n{local_dial}\n\n"
                f"SOURCE: [{src['id']}] T{src_turn}: {src['description']}\n\n"
                f"CANDIDATES:\n{cand_text}\n\n"
                f"Which candidates does the SOURCE causally lead to? "
                f"Return JSON with connections list.")

        key = _cache_key(EXTRACT_MODEL, LINK_SYS, user, 2048)
        cached = _cache_get(key)

        if cached and "connections" in cached:
            for conn in cached["connections"]:
                tid = conn.get("target_id", "")
                reason = conn.get("reason", "")
                if tid and reason:
                    reasons[(src["id"], tid)] = reason
                    found += 1

    print(f"  Extracted {found} reasons from cache", flush=True)
    return reasons


def cmd_prepare(args):
    """Prepare batch JSONL file for OpenAI Batch API."""
    graph = json.load(open(args.graph))
    episode_data = json.load(open(args.transcript))
    events = graph["events"]
    links = graph["causal_links"]
    max_turns = graph["metadata"].get("turns", len(episode_data["TURNS"]))
    event_by_id = {e["id"]: e for e in events}

    # Optional: limit to first N events
    if args.max_events:
        cutoff_turn = sorted(events, key=lambda e: e.get("turn", 0))[
            min(args.max_events - 1, len(events) - 1)].get("turn", 0)
        print(f"Limiting to first {args.max_events} events (up to T{cutoff_turn})",
              flush=True)
    else:
        cutoff_turn = max_turns

    print(f"Extracting reasons from cache...", flush=True)
    reasons = extract_reasons_from_cache(events, episode_data, max_turns)

    # Build batch requests, checking disk cache first
    batch_lines = []
    cached_verdicts = {}  # custom_id -> keep (bool)
    skipped_other = 0

    for l in links:
        src = event_by_id.get(l["cause"], {})
        tgt = event_by_id.get(l["effect"], {})
        src_turn = src.get("turn", 0)
        tgt_turn = tgt.get("turn", 0)

        # Skip if outside our event range
        if args.max_events and (src_turn > cutoff_turn or tgt_turn > cutoff_turn):
            continue

        # Skip P4/P3 links (no reason to filter)
        key = (l["cause"], l["effect"])
        if key not in reasons:
            skipped_other += 1
            continue

        reason = reasons[key]
        gap = tgt_turn - src_turn
        custom_id = f"{l['cause']}|{l['effect']}"

        user_prompt = (
            f"SOURCE (T{src_turn}): {src.get('description', '?')}\n"
            f"TARGET (T{tgt_turn}, gap={gap}): {tgt.get('description', '?')}\n"
            f"STATED REASON: {reason}\n\n"
            f"Does this reason describe genuine causation where SOURCE specifically causes TARGET?")

        # Check disk cache
        cached = _filter_cache_get(user_prompt)
        if cached is not None:
            cached_verdicts[custom_id] = cached.get("keep", False)
            continue

        request = {
            "custom_id": custom_id,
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

    # Save cached verdicts for later merging
    cached_path = (args.out or "filter_batch_input.jsonl").replace(
        ".jsonl", "_cached.json")
    with open(cached_path, "w") as f:
        json.dump(cached_verdicts, f)

    out_path = args.out or "filter_batch_input.jsonl"
    with open(out_path, "w") as f:
        f.write("\n".join(batch_lines))

    print(f"\nBatch file: {out_path}")
    print(f"  New requests (not cached): {len(batch_lines)}")
    print(f"  Already cached: {len(cached_verdicts)} "
          f"({sum(1 for v in cached_verdicts.values() if v)} kept, "
          f"{sum(1 for v in cached_verdicts.values() if not v)} rejected)")
    print(f"  Skipped (P4/P3, no reason): {skipped_other}")
    if batch_lines:
        print(f"  Estimated cost: ${len(batch_lines) * 0.00005:.2f} "
              f"(with 50% batch discount)")
    else:
        print(f"  All cached — no batch needed!")


def cmd_submit(args):
    """Upload batch file and submit to OpenAI Batch API."""
    # Upload file
    print("Uploading batch file...", flush=True)
    with open(args.batch_file, "rb") as f:
        resp = requests.post(
            "https://api.openai.com/v1/files",
            headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            data={"purpose": "batch"},
            files={"file": (os.path.basename(args.batch_file), f)},
        )
    file_resp = resp.json()
    if "id" not in file_resp:
        print(f"Upload failed: {file_resp}")
        return
    file_id = file_resp["id"]
    print(f"  File ID: {file_id}", flush=True)

    # Create batch
    print("Submitting batch...", flush=True)
    resp = requests.post(
        "https://api.openai.com/v1/batches",
        headers={
            "Authorization": f"Bearer {OPENAI_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "input_file_id": file_id,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
    )
    batch_resp = resp.json()
    if "id" not in batch_resp:
        print(f"Submit failed: {batch_resp}")
        return

    batch_id = batch_resp["id"]
    print(f"  Batch ID: {batch_id}")
    print(f"  Status: {batch_resp.get('status', '?')}")
    print(f"\nTo check status:")
    print(f"  python step1c_filter_batch.py status --batch-id {batch_id}")


def cmd_status(args):
    """Check batch status and optionally download results."""
    # Load batch input prompts for caching results to disk
    batch_input_prompts = {}
    if args.batch_input:
        batch_input_prompts = _load_batch_input_prompts(args.batch_input)
    # Also try common patterns in pipeline_v2 dir
    for pattern in ["filter_v5_batch.jsonl", "filter_v5_mid_batch.jsonl",
                    "filter_full_batch.jsonl"]:
        p = os.path.join(os.path.dirname(__file__), pattern)
        if os.path.exists(p):
            batch_input_prompts.update(_load_batch_input_prompts(p))
    if batch_input_prompts:
        print(f"Loaded {len(batch_input_prompts)} prompts for caching",
              flush=True)

    resp = requests.get(
        f"https://api.openai.com/v1/batches/{args.batch_id}",
        headers={"Authorization": f"Bearer {OPENAI_KEY}"},
    )
    batch = resp.json()

    status = batch.get("status", "?")
    counts = batch.get("request_counts", {})
    total = counts.get("total", 0)
    completed = counts.get("completed", 0)
    failed = counts.get("failed", 0)

    print(f"Batch: {args.batch_id}")
    print(f"Status: {status}")
    print(f"Progress: {completed}/{total} completed, {failed} failed")

    if status == "completed":
        output_file_id = batch.get("output_file_id")
        if output_file_id:
            print(f"\nDownloading results...", flush=True)
            resp = requests.get(
                f"https://api.openai.com/v1/files/{output_file_id}/content",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            )
            out_path = args.out or "filter_batch_output.jsonl"
            with open(out_path, "w") as f:
                f.write(resp.text)
            print(f"Saved: {out_path}")

            # Cache each result + quick stats
            kept = 0
            rejected = 0
            cached_count = 0
            for line in resp.text.strip().split("\n"):
                r = json.loads(line)
                body = r.get("response", {}).get("body", {})
                choices = body.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content", "{}")
                    try:
                        verdict = json.loads(content)
                        if verdict.get("keep"):
                            kept += 1
                        else:
                            rejected += 1
                        # Cache the verdict
                        custom_id = r.get("custom_id", "")
                        if custom_id in batch_input_prompts:
                            # Cache with proper key (user prompt based)
                            _filter_cache_set(batch_input_prompts[custom_id],
                                              verdict)
                        else:
                            # Fallback: cache by custom_id
                            _filter_cache_set_from_batch_result(r, verdict)
                        cached_count += 1
                    except:
                        rejected += 1
            print(f"Results: {kept} kept, {rejected} rejected "
                  f"({100*kept/max(kept+rejected,1):.1f}% kept)")
            print(f"Cached: {cached_count} verdicts saved to disk")
    elif status == "failed":
        errors = batch.get("errors", {}).get("data", [])
        for e in errors[:5]:
            print(f"  Error: {e.get('message', '?')}")


def cmd_apply(args):
    """Apply batch results to filter the graph. Merges batch + cached verdicts."""
    graph = json.load(open(args.graph))
    events = graph["events"]
    links = graph["causal_links"]
    event_by_id = {e["id"]: e for e in events}

    # Parse batch results
    verdicts = {}
    with open(args.results) as f:
        for line in f:
            r = json.loads(line)
            custom_id = r.get("custom_id", "")
            body = r.get("response", {}).get("body", {})
            choices = body.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "{}")
                try:
                    verdict = json.loads(content)
                    verdicts[custom_id] = verdict.get("keep", False)
                except:
                    verdicts[custom_id] = False

    # Merge cached verdicts from prepare step
    cached_path = args.results.replace("_output.jsonl", "_cached.json")
    if not os.path.exists(cached_path):
        # Try alongside the batch input
        cached_path = args.results.replace("_output.jsonl", "_batch_cached.json")
    if os.path.exists(cached_path):
        cached_verdicts = json.load(open(cached_path))
        print(f"  Merging {len(cached_verdicts)} cached verdicts", flush=True)
        verdicts.update(cached_verdicts)

    # Filter links
    kept = []
    removed = []
    other = []
    for l in links:
        cid = f"{l['cause']}|{l['effect']}"
        if cid in verdicts:
            if verdicts[cid]:
                kept.append(l)
            else:
                removed.append(l)
        else:
            # P4/P3 or not in batch — keep as-is
            other.append(l)

    final_links = kept + other

    # Stats
    adj = defaultdict(set)
    rev = defaultdict(set)
    for l in final_links:
        adj[l["cause"]].add(l["effect"])
        rev[l["effect"]].add(l["cause"])

    orphans = sum(1 for e in events
                  if e["id"] not in adj and e["id"] not in rev)

    undirected = defaultdict(set)
    for l in final_links:
        undirected[l["cause"]].add(l["effect"])
        undirected[l["effect"]].add(l["cause"])
    ids = {e["id"] for e in events}
    visited = set()
    components = 0
    for eid in ids:
        if eid not in visited:
            components += 1
            q = deque([eid])
            while q:
                n = q.popleft()
                if n in visited:
                    continue
                visited.add(n)
                for nb in undirected.get(n, ()):
                    if nb not in visited:
                        q.append(nb)

    print(f"Links: {len(links)} -> {len(final_links)} "
          f"({len(removed)} removed)")
    print(f"  Batch filtered: {len(kept)} kept, {len(removed)} rejected")
    print(f"  Other (P4/P3): {len(other)}")
    print(f"Links/event: {len(final_links)/max(len(events),1):.1f}")
    print(f"Components: {components}")
    print(f"Orphans: {orphans}")

    out_path = args.out or args.graph.replace(".json", "_filtered_v2.json")
    output = {
        "metadata": {
            **graph["metadata"],
            "method": graph["metadata"].get("method", "") + "_filtered_v2",
            "pre_filter_links": len(links),
            "post_filter_links": len(final_links),
        },
        "events": events,
        "causal_links": final_links,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {out_path}")


def cmd_analyze(args):
    """Analyze batch results: show kept/rejected samples with reasons."""
    graph = json.load(open(args.graph))
    episode_data = json.load(open(args.transcript))
    events = graph["events"]
    event_by_id = {e["id"]: e for e in events}
    max_turns = graph["metadata"].get("turns", len(episode_data["TURNS"]))

    reasons = extract_reasons_from_cache(events, episode_data, max_turns)

    # Parse results
    kept_links = []
    rejected_links = []
    with open(args.results) as f:
        for line in f:
            r = json.loads(line)
            custom_id = r.get("custom_id", "")
            cause_id, effect_id = custom_id.split("|", 1)
            body = r.get("response", {}).get("body", {})
            choices = body.get("choices", [])
            keep = False
            if choices:
                content = choices[0].get("message", {}).get("content", "{}")
                try:
                    keep = json.loads(content).get("keep", False)
                except:
                    pass

            src = event_by_id.get(cause_id, {})
            tgt = event_by_id.get(effect_id, {})
            reason = reasons.get((cause_id, effect_id), "?")
            gap = tgt.get("turn", 0) - src.get("turn", 0)

            entry = {
                "cause": cause_id, "effect": effect_id,
                "src_turn": src.get("turn", "?"),
                "tgt_turn": tgt.get("turn", "?"),
                "gap": gap,
                "src_desc": src.get("description", "?"),
                "tgt_desc": tgt.get("description", "?"),
                "reason": reason,
            }
            if keep:
                kept_links.append(entry)
            else:
                rejected_links.append(entry)

    print(f"Total: {len(kept_links) + len(rejected_links)}")
    print(f"Kept: {len(kept_links)} ({100*len(kept_links)/max(len(kept_links)+len(rejected_links),1):.1f}%)")
    print(f"Rejected: {len(rejected_links)}")

    # Gap distribution
    kept_gaps = Counter(e["gap"] for e in kept_links)
    rej_gaps = Counter(e["gap"] for e in rejected_links)
    print(f"\nKeep rate by gap:")
    for g in sorted(set(list(kept_gaps.keys()) + list(rej_gaps.keys()))):
        k = kept_gaps.get(g, 0)
        r = rej_gaps.get(g, 0)
        total = k + r
        print(f"  gap={g:>2}: {k:>4} kept / {total:>4} total ({100*k/max(total,1):>5.1f}%)")

    # Show samples
    print(f"\n--- KEPT (gap=1, sample) ---")
    gap1_kept = [e for e in kept_links if e["gap"] == 1]
    for e in gap1_kept[:5]:
        print(f"  T{e['src_turn']}->T{e['tgt_turn']}: {e['reason'][:80]}")
        print(f"    src: {e['src_desc'][:60]}")
        print(f"    tgt: {e['tgt_desc'][:60]}")
        print()

    print(f"--- REJECTED (gap=1, sample) ---")
    gap1_rej = [e for e in rejected_links if e["gap"] == 1]
    for e in gap1_rej[:5]:
        print(f"  T{e['src_turn']}->T{e['tgt_turn']}: {e['reason'][:80]}")
        print(f"    src: {e['src_desc'][:60]}")
        print(f"    tgt: {e['tgt_desc'][:60]}")
        print()

    print(f"--- KEPT (gap>5, sample) ---")
    far_kept = [e for e in kept_links if e["gap"] > 5]
    for e in far_kept[:5]:
        print(f"  T{e['src_turn']}->T{e['tgt_turn']} (gap={e['gap']}): {e['reason'][:80]}")
        print(f"    src: {e['src_desc'][:60]}")
        print(f"    tgt: {e['tgt_desc'][:60]}")
        print()

    print(f"--- REJECTED (gap≤3, sample — potential false rejections) ---")
    close_rej = [e for e in rejected_links if e["gap"] <= 3]
    for e in close_rej[:5]:
        print(f"  T{e['src_turn']}->T{e['tgt_turn']} (gap={e['gap']}): {e['reason'][:80]}")
        print(f"    src: {e['src_desc'][:60]}")
        print(f"    tgt: {e['tgt_desc'][:60]}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 1c: Batch-mode causal link filtering")
    sub = parser.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare", help="Prepare batch JSONL")
    p_prep.add_argument("--graph", required=True)
    p_prep.add_argument("--transcript", required=True)
    p_prep.add_argument("--max-events", type=int, default=None,
                        help="Limit to first N events (for testing)")
    p_prep.add_argument("--out", default=None)

    p_sub = sub.add_parser("submit", help="Submit batch to OpenAI")
    p_sub.add_argument("--batch-file", required=True)

    p_stat = sub.add_parser("status", help="Check batch status")
    p_stat.add_argument("--batch-id", required=True)
    p_stat.add_argument("--out", default=None)
    p_stat.add_argument("--batch-input", default=None,
                        help="Path to batch input JSONL (for caching results)")

    p_apply = sub.add_parser("apply", help="Apply results to graph")
    p_apply.add_argument("--graph", required=True)
    p_apply.add_argument("--results", required=True)
    p_apply.add_argument("--out", default=None)

    p_analyze = sub.add_parser("analyze", help="Analyze kept/rejected")
    p_analyze.add_argument("--graph", required=True)
    p_analyze.add_argument("--transcript", required=True)
    p_analyze.add_argument("--results", required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "apply":
        cmd_apply(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
    else:
        parser.print_help()
