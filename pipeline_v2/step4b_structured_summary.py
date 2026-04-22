"""Pipeline V2 — Step 4b: Structured Summary Graph Extraction.

Mirrors step1b for dialogue: uses structured JSON output with per-link reasons.
Each sentence is an event. For each sentence, check all other sentences for
causal links with explicit reasoning.

Reasons are cached to disk and can be post-filtered by step4c.

Usage:
  python step4b_structured_summary.py --summary oneshot_n250.txt \
    --out sg_structured_n250.json
"""
import json, os, re, sys, time, argparse
import concurrent.futures
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (CAUSATION_DEFINITION, SENT_SPLIT, EXTRACT_MODEL,
                    OPENAI_KEY, _cache_key, _cache_get, _cache_set,
                    _cache_stats)

import requests


def api_call_structured(system, user, max_tokens=4096):
    """Call GPT with response_format: json_object. Disk-cached."""
    key = _cache_key(EXTRACT_MODEL + "_sg_structured", system, user, max_tokens)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    _cache_stats["misses"] += 1
    payload = {
        "model": EXTRACT_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_completion_tokens": max_tokens,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    for a in range(4):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json=payload, timeout=300)
            res = r.json()
            if "choices" not in res:
                if a < 3:
                    time.sleep(5 * (a + 1))
                    continue
                return None
            c = res["choices"][0]["message"]["content"].strip()
            result = json.loads(c)
            _cache_set(key, result)
            return result
        except json.JSONDecodeError:
            if a < 3:
                time.sleep(3)
                continue
        except Exception:
            if a < 3:
                time.sleep(5)
                continue
    return None


# ── Extraction prompt (mirrors step1b for dialogue) ────────────────────

LINK_SYS = f"""{CAUSATION_DEFINITION}

You identify causal links between summary sentences. For each SOURCE sentence,
examine the CANDIDATES and determine which ones the source causally leads to.

Return valid JSON:
{{"connections": [{{"target_id": "sent_X", "reason": "brief reason why source causes this target"}}]}}

Only include candidates where there IS a genuine causal link. Empty list is fine.
Include links to ANY sentence, not just adjacent — also downstream consequences."""


def extract_summary_graph_structured(summary_text, workers=4):
    """Extract events (= sentences) and causal links with reasons."""
    sents = [s.strip() for s in SENT_SPLIT.split(summary_text)
             if len(s.strip()) > 20]
    events = [{"id": f"sent_{i}", "description": s}
              for i, s in enumerate(sents)]
    valid_ids = {e["id"] for e in events}

    s_list = "\n".join(f"  [{e['id']}] {e['description']}" for e in events)

    def process_sentence(src):
        """For each sentence, check all OTHER sentences as candidates."""
        candidates = [e for e in events if e["id"] != src["id"]]
        cand_text = "\n".join(
            f"  - [{c['id']}] {c['description']}" for c in candidates)

        user = (f"FULL SUMMARY:\n{s_list}\n\n"
                f"SOURCE: [{src['id']}] {src['description']}\n\n"
                f"CANDIDATES:\n{cand_text}\n\n"
                f"Which candidates does the SOURCE causally lead to? "
                f"Return JSON with connections list.")

        r = api_call_structured(LINK_SYS, user, max_tokens=4096)
        links = []
        if r and "connections" in r:
            for conn in r["connections"]:
                tid = conn.get("target_id", "")
                reason = conn.get("reason", "")
                if tid in valid_ids and tid != src["id"]:
                    links.append({
                        "cause": src["id"],
                        "effect": tid,
                        "strength": "direct",
                        "reason": reason,
                    })
        return links

    all_links = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_sentence, e) for e in events]
        for f in concurrent.futures.as_completed(futures):
            all_links.extend(f.result())

    # Deduplicate (keep first occurrence with reason)
    seen = {}
    for l in all_links:
        key = (l["cause"], l["effect"])
        if key not in seen:
            seen[key] = l
    deduped = list(seen.values())

    # Separate reasons for the graph file (store clean links + reasons sidecar)
    clean_links = [{"cause": l["cause"], "effect": l["effect"],
                    "strength": l["strength"]} for l in deduped]
    reasons = {f"{l['cause']}|{l['effect']}": l.get("reason", "")
               for l in deduped}

    print(f"  Summary (structured): {len(events)} sentences, "
          f"{len(clean_links)} links", flush=True)

    return {
        "events": events,
        "causal_links": clean_links,
        "reasons": reasons,  # stored for filtering
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 4b: Structured Summary Graph (with reasons)")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    summary_text = open(args.summary).read()
    sg = extract_summary_graph_structured(summary_text, workers=args.workers)

    out_path = args.out or args.summary.replace(".txt", "_sg_structured.json")
    with open(out_path, "w") as f:
        json.dump(sg, f, indent=2)
    print(f"Saved: {out_path}")

    # Also save reasons sidecar
    reasons_path = out_path.replace(".json", "_reasons.json")
    with open(reasons_path, "w") as f:
        json.dump(sg["reasons"], f, indent=2)
    print(f"Saved reasons: {reasons_path}")
