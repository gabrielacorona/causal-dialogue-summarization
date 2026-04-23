"""Pipeline V2 — Step 1b: Structured Forward-20 Linking Experiment.

Replaces Phase B (forward-10 batch verdicts) with structured JSON output
where the model reasons per-event and returns explicit connection lists.
Still uses Phase A events from step1 and runs Phase C+D after.

Hypothesis: structured JSON output with per-event reasoning produces
better connectivity (fewer disconnected components) than batch verdicts.

Usage:
  python step1b_structured_fwd20.py --transcript C1E001.json --episode C1E001 \
    --speaker-map "MATT=DM, TRAVIS=Grog, ..." [--max-turns 2160] \
    [--events-from graph_1ept_fwd10_p4p3_2160.json]
"""
import json, os, re, sys, time, argparse
import concurrent.futures
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(__file__))
from shared import (CAUSATION_DEFINITION, cache_stats, EXTRACT_MODEL,
                    OPENAI_KEY, CACHE_DIR, _cache_key, _cache_get,
                    _cache_set, _cache_stats, C1_SPEAKER_MAP)
from step1_dialogue_graph import (extract_events, adjacent_recovery,
                                  agent_recovery)

import requests


def api_call_structured(system, user, max_tokens=4096):
    """Call GPT with response_format: json_object for structured output."""
    key = _cache_key(EXTRACT_MODEL, system, user, max_tokens)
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
                print(f"  WARN: no choices: {res.get('error', res)}", flush=True)
                return None
            c = res["choices"][0]["message"]["content"].strip()
            result = json.loads(c)
            _cache_set(key, result)
            return result
        except json.JSONDecodeError as e:
            print(f"  WARN: JSON decode error: {e}", flush=True)
            if a < 3:
                time.sleep(3)
                continue
        except Exception as e:
            print(f"  WARN: {e}", flush=True)
            if a < 3:
                time.sleep(5)
                continue
    return None


# ── Phase B': Structured Forward-20 linking ─────────────────────────────

def structured_forward_link(events, episode_data, max_turns, workers=8):
    """For each event, check next 20 candidates with structured JSON output."""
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

    def process_event(idx):
        src = sorted_events[idx]
        src_turn = src.get("turn", 0)
        cands = sorted_events[idx + 1:idx + 1 + FORWARD]
        if not cands:
            return [], {}

        cand_max = max(c.get("turn", 0) for c in cands)
        t_min = max(0, src_turn - 2)
        t_max = min(max_turns - 1, cand_max + 2)
        local_dial = "\n".join(
            turn_lines[t] for t in range(t_min, t_max + 1) if t in turn_lines)

        cand_text = "\n".join(
            f"  - [{c['id']}] T{c.get('turn',0)}: {c['description']}"
            for c in cands)

        user = (f"DIALOGUE CONTEXT (T{t_min}-T{t_max}):\n{local_dial}\n\n"
                f"SOURCE: [{src['id']}] T{src_turn}: {src['description']}\n\n"
                f"CANDIDATES:\n{cand_text}\n\n"
                f"Which candidates does the SOURCE causally lead to? "
                f"Return JSON with connections list.")

        r = api_call_structured(LINK_SYS, user, max_tokens=2048)
        links = []
        reasons = {}
        if r and "connections" in r:
            cand_ids = {c["id"] for c in cands}
            for conn in r["connections"]:
                tid = conn.get("target_id", "")
                if tid in cand_ids:
                    links.append({"cause": src["id"], "effect": tid,
                                  "strength": "direct"})
                    reasons[(src["id"], tid)] = conn.get("reason", "")
        return links, reasons

    all_links = []
    all_reasons = {}
    total = len(sorted_events)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_event, i): i for i in range(total)}
        done = 0
        for f in concurrent.futures.as_completed(futures):
            result, reasons = f.result()
            all_links.extend(result)
            all_reasons.update(reasons)
            done += 1
            if done % 100 == 0:
                print(f"  B': {done}/{total} events, "
                      f"{len(all_links)} links so far", flush=True)

    all_links = list({(l["cause"], l["effect"]): l for l in all_links}.values())
    print(f"  Phase B' (structured fwd20): {len(all_links)} links", flush=True)
    return all_links, all_reasons


# ── Main orchestrator ────────────────────────────────────────────────────

def run(transcript_path, episode_id, speaker_map="", max_turns=None,
        workers=8, output_path=None, events_from=None):
    episode_data = json.load(open(transcript_path))
    total_turns = len(episode_data["TURNS"])
    if max_turns is None:
        max_turns = total_turns
    max_turns = min(max_turns, total_turns)

    print(f"Episode: {episode_id}, Turns: {max_turns}/{total_turns}", flush=True)
    print(f"Model: {EXTRACT_MODEL}", flush=True)
    t0 = time.time()

    # Phase A: reuse events from existing graph or extract fresh
    if events_from:
        print(f"\nReusing events from: {events_from}", flush=True)
        existing = json.load(open(events_from))
        events = existing["events"]
        events = [e for e in events if e.get("turn", 0) < max_turns]
        print(f"  Loaded {len(events)} events", flush=True)
    else:
        print(f"\n{'='*50}\nPhase A: 1-event-per-turn extraction\n{'='*50}",
              flush=True)
        events = extract_events(episode_data, max_turns, speaker_map, workers)

    # Phase B': Structured forward-20
    print(f"\n{'='*50}\nPhase B': Structured forward-20 linking\n{'='*50}",
          flush=True)
    links, reasons = structured_forward_link(events, episode_data, max_turns,
                                             workers)

    # Phase C: Adjacent recovery
    print(f"\n{'='*50}\nPhase C: Adjacent-turn recovery (±3)\n{'='*50}",
          flush=True)
    p4_links, p4_reasons = adjacent_recovery(events, links, episode_data,
                                             max_turns, workers)
    links.extend(p4_links)
    reasons.update(p4_reasons)

    # Phase D: Agent recovery
    print(f"\n{'='*50}\nPhase D: Agent-scoped recovery\n{'='*50}",
          flush=True)
    p3_links, p3_reasons = agent_recovery(events, links, speaker_map, workers)
    links.extend(p3_links)
    reasons.update(p3_reasons)

    # Deduplicate
    links = list({(l["cause"], l["effect"]): l for l in links}.values())

    # Stats
    elapsed = time.time() - t0
    adj = defaultdict(set)
    rev = defaultdict(set)
    for l in links:
        adj[l["cause"]].add(l["effect"])
        rev[l["effect"]].add(l["cause"])

    sorted_events = sorted(events, key=lambda e: e.get("turn", 0))
    adjacent_linked = 0
    adjacent_total = 0
    for i in range(len(sorted_events) - 1):
        t1 = sorted_events[i].get("turn", 0)
        t2 = sorted_events[i + 1].get("turn", 0)
        if t2 - t1 <= 3:
            adjacent_total += 1
            if sorted_events[i + 1]["id"] in adj.get(sorted_events[i]["id"], set()):
                adjacent_linked += 1

    orphans = sum(1 for e in events
                  if e["id"] not in adj and e["id"] not in rev)

    # Connected components
    undirected = defaultdict(set)
    for l in links:
        undirected[l["cause"]].add(l["effect"])
        undirected[l["effect"]].add(l["cause"])
    ids = {e["id"] for e in events}
    visited = set()
    components = 0
    from collections import deque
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

    print(f"\n{'='*50}")
    print(f"DONE in {elapsed:.0f}s")
    print(f"Events: {len(events)}, Links: {len(links)} "
          f"({len(links)/max(len(events),1):.1f} l/e)")
    print(f"Adjacent coverage: {adjacent_linked}/{adjacent_total} "
          f"({100*adjacent_linked/max(adjacent_total,1):.0f}%)")
    print(f"Orphans: {orphans} ({100*orphans/max(len(events),1):.0f}%)")
    print(f"Connected components: {components}")
    print(f"{'='*50}")
    print(cache_stats())

    if output_path is None:
        output_path = f"graph_v2_structured_fwd20_{episode_id}.json"

    output = {
        "metadata": {
            "episode": episode_id, "turns": max_turns,
            "model": EXTRACT_MODEL,
            "method": "v2_1ept_structured_fwd20_p4_p3",
            "time": round(elapsed, 1),
            "events": len(events), "links": len(links),
            "fwd20_links": len(links) - len(p4_links) - len(p3_links),
            "p4_links": len(p4_links), "p3_links": len(p3_links),
            "adjacent_coverage": round(100 * adjacent_linked / max(adjacent_total, 1), 1),
            "components": components,
            "orphans": orphans,
        },
        "events": events,
        "causal_links": links,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {output_path}")

    # Save per-link reasons alongside the graph (same pattern as summary graph)
    reasons_path = output_path.replace(".json", "_reasons.json")
    reasons_serializable = {f"{c}|{e}": r for (c, e), r in reasons.items()}
    with open(reasons_path, "w") as f:
        json.dump(reasons_serializable, f, indent=2)
    print(f"Saved: {reasons_path} ({len(reasons_serializable)} reasons)")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 1b: Structured Forward-20 Linking Experiment")
    parser.add_argument("--transcript", required=True,
                        help="Path to episode transcript JSON")
    parser.add_argument("--episode", required=True,
                        help="Episode ID (e.g., C1E001)")
    parser.add_argument("--speaker-map", default=C1_SPEAKER_MAP,
                        help="Speaker map string")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None,
                        help="Output path for the graph JSON")
    parser.add_argument("--events-from", default=None,
                        help="Reuse events from existing graph file "
                             "(skip Phase A extraction)")
    args = parser.parse_args()

    run(args.transcript, args.episode,
        speaker_map=args.speaker_map,
        max_turns=args.max_turns,
        workers=args.workers,
        output_path=args.out,
        events_from=args.events_from)
