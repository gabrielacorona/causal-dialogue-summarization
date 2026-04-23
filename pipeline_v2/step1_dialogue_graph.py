"""Pipeline V2 — Step 1: Dialogue Event Graph Extraction (1 event per turn).

Extracts a causal event graph from a dialogue transcript:
  Phase A: 1-event-per-turn extraction (20-turn windows)
  Phase B: Forward-10 causal linking (per-event, local dialogue context)
  Phase C: Pass 4 — Adjacent-turn recovery (±3 turns, simple true/false)
  Phase D: Pass 3 — Agent-scoped cross-section recovery

Usage:
  python step1_dialogue_graph.py --transcript C1E001.json --episode C1E001 \
    --speaker-map "MATT=DM, TRAVIS=Grog, ..." [--max-turns 2160]
"""
import json, os, re, sys, time, argparse
import concurrent.futures
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(__file__))
from shared import api_call_openai as api_call, CAUSATION_DEFINITION, cache_stats, EXTRACT_MODEL


def get_turn(eid):
    m = re.match(r't?(\d+)', eid)
    return int(m.group(1)) if m else 0


# ── Phase A: 1-event-per-turn extraction ─────────────────────────────────

def extract_events(episode_data, max_turns, speaker_map, workers=10):
    turns = episode_data["TURNS"][:max_turns]

    P1 = f"""Extract exactly ONE event per dialogue turn. Each event should capture
the MOST IMPORTANT thing that happens in that turn — the action, statement,
or decision that would matter most for understanding the story.

If a turn contains multiple actions by different characters (e.g., DM voicing
several NPCs), pick the one with the most narrative consequence.

CHARACTER KEY:
{speaker_map}

Output JSON only:
{{"events": [{{"turn": turn_number, "id": "t{{turn}}_{{short_snake_case}}", "description": "one line", "agents": ["name"]}}]}}"""

    WINDOW = 20
    windows = list(range(0, len(turns), WINDOW))

    def extract_window(start):
        end = min(start + WINDOW - 1, len(turns) - 1)
        text = "\n".join(
            f"[Turn {i}] {turns[i]['NAMES'][0]}: {' '.join(turns[i]['UTTERANCES'])}"
            for i in range(start, end + 1))
        user = (f"Extract exactly ONE event per turn:\n\n{text}\n\n"
                f"Return ONLY valid JSON with exactly {end - start + 1} events.")
        result = api_call(P1, user)
        if result:
            return result.get("events", [])
        return []

    all_events = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(extract_window, s) for s in windows]
        done = 0
        for f in concurrent.futures.as_completed(futures):
            all_events.extend(f.result())
            done += 1
            if done % 20 == 0:
                print(f"  A: {done}/{len(windows)} windows, "
                      f"{len(all_events)} events", flush=True)

    all_events.sort(key=lambda e: e.get("turn", 0))
    print(f"  Phase A: {len(all_events)} events from {len(turns)} turns", flush=True)
    return all_events


# ── Phase B: Forward-10 causal linking ───────────────────────────────────

def forward_link(events, episode_data, max_turns, workers=10):
    turns = episode_data["TURNS"][:max_turns]
    turn_lines = {}
    for i, t in enumerate(turns):
        speaker = t["NAMES"][0] if t["NAMES"] else "???"
        turn_lines[i] = f"[T{i}] {speaker}: {' '.join(t['UTTERANCES'])}"

    sorted_events = sorted(events, key=lambda e: e.get("turn", 0))
    FORWARD = 10

    LINK_SYS = """You identify CAUSAL links between dialogue events.
B is caused by A if A enables, triggers, or directly leads to B in the narrative.
Return JSON: {"verdicts": [true, false, ...]}"""

    BATCH_SIZE = 5

    def process_batch(batch_pairs):
        results = []
        for src, candidates in batch_pairs:
            src_turn = src.get("turn", 0)
            cand_max = max(c.get("turn", 0) for c in candidates)
            t_min = max(0, src_turn - 2)
            t_max = min(max_turns - 1, cand_max + 2)
            local_dial = "\n".join(
                turn_lines[t] for t in range(t_min, t_max + 1) if t in turn_lines)
            cand_text = "\n".join(
                f"  {j+1}. [{c['id']}] T{c.get('turn',0)}: {c['description']}"
                for j, c in enumerate(candidates))
            user = (f"DIALOGUE (T{t_min}-T{t_max}):\n{local_dial}\n\n"
                    f"Does this event causally lead to any candidates?\n\n"
                    f"SOURCE: [{src['id']}] T{src_turn}: {src['description']}\n\n"
                    f"CANDIDATES:\n{cand_text}\n\n"
                    f"Return {{\"verdicts\": [...]}} — exactly {len(candidates)} booleans.")
            r = api_call(LINK_SYS, user, max_tokens=1024)
            if r and "verdicts" in r and len(r["verdicts"]) == len(candidates):
                for c, v in zip(candidates, r["verdicts"]):
                    if v:
                        results.append({"cause": src["id"], "effect": c["id"],
                                        "strength": "direct"})
        return results

    batches = []
    for i in range(0, len(sorted_events), BATCH_SIZE):
        pairs = []
        for src in sorted_events[i:i + BATCH_SIZE]:
            idx = sorted_events.index(src)
            cands = sorted_events[idx + 1:idx + 1 + FORWARD]
            if cands:
                pairs.append((src, cands))
        if pairs:
            batches.append(pairs)

    all_links = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_batch, b) for b in batches]
        done = 0
        for f in concurrent.futures.as_completed(futures):
            all_links.extend(f.result())
            done += 1
            if done % 50 == 0:
                print(f"  B: {done}/{len(batches)} batches, "
                      f"{len(all_links)} links", flush=True)

    all_links = list({(l["cause"], l["effect"]): l for l in all_links}.values())
    print(f"  Phase B: {len(all_links)} forward links", flush=True)
    return all_links


# ── Phase C: Pass 4 — Adjacent-turn recovery ────────────────────────────

def adjacent_recovery(events, existing_links, episode_data, max_turns,
                      workers=10, window=3):
    turns = episode_data["TURNS"][:max_turns]
    turn_lines = {}
    for i, t in enumerate(turns):
        turn_lines[i] = f"[T{i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"

    sorted_events = sorted(events, key=lambda e: e.get("turn", 0))
    existing = {(l["cause"], l["effect"]) for l in existing_links}

    candidates = []
    for i, e1 in enumerate(sorted_events):
        t1 = e1.get("turn", 0)
        for j in range(i + 1, len(sorted_events)):
            e2 = sorted_events[j]
            t2 = e2.get("turn", 0)
            if t2 - t1 > window:
                break
            if (e1["id"], e2["id"]) in existing:
                continue
            if (e2["id"], e1["id"]) in existing:
                continue
            candidates.append((e1, e2))

    print(f"  C: {len(candidates)} adjacent candidates (±{window} turns)", flush=True)
    if not candidates:
        return []

    P4_SYS = f"""You identify causal links between adjacent dialogue events.

{CAUSATION_DEFINITION}

For each numbered pair, decide whether it is a genuine causal link and
give a brief reason. Return one entry per pair, in order.
Return JSON: {{"verdicts": [{{"keep": true, "reason": "brief reason"}}, ...]}}
Set keep=false (reason may be empty) for pairs that are unrelated or just
happen near each other."""

    BATCH = 40
    batches = [candidates[i:i + BATCH] for i in range(0, len(candidates), BATCH)]

    def process_batch(batch):
        all_turns = set()
        for e1, e2 in batch:
            all_turns.add(e1.get("turn", 0))
            all_turns.add(e2.get("turn", 0))
        t_min = max(0, min(all_turns) - 2)
        t_max = min(max_turns - 1, max(all_turns) + 2)
        local = "\n".join(
            turn_lines[t] for t in range(t_min, t_max + 1) if t in turn_lines)
        pairs = "\n".join(
            f"  {j+1}. T{e1.get('turn',0)}: {e1['description'][:50]} -> "
            f"T{e2.get('turn',0)}: {e2['description'][:50]}"
            for j, (e1, e2) in enumerate(batch))
        user = (f"DIALOGUE:\n{local}\n\n{pairs}\n\n"
                f"Return {{\"verdicts\": [...]}} with {len(batch)} entries, "
                f"one per pair in order.")
        r = api_call(P4_SYS, user)
        links = []
        reasons = {}
        if r and "verdicts" in r and len(r["verdicts"]) == len(batch):
            for (e1, e2), v in zip(batch, r["verdicts"]):
                # v may be a dict {keep, reason} or (legacy cache) a bool
                keep = v.get("keep") if isinstance(v, dict) else bool(v)
                if keep:
                    links.append({"cause": e1["id"], "effect": e2["id"],
                                  "strength": "direct"})
                    reason = v.get("reason", "") if isinstance(v, dict) else ""
                    reasons[(e1["id"], e2["id"])] = reason
        return links, reasons

    new_links = []
    new_reasons = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_batch, b) for b in batches]
        done = 0
        for f in concurrent.futures.as_completed(futures):
            ls, rs = f.result()
            new_links.extend(ls)
            new_reasons.update(rs)
            done += 1
            if done % 20 == 0:
                print(f"  C: {done}/{len(batches)}, +{len(new_links)}", flush=True)

    print(f"  Phase C: +{len(new_links)} adjacent links", flush=True)
    return new_links, new_reasons


# ── Phase D: Pass 3 — Agent-scoped recovery ──────────────────────────────

def parse_speaker_map(speaker_map_str):
    norm = {}
    if not speaker_map_str:
        return norm
    for entry in speaker_map_str.split(","):
        entry = entry.strip()
        if "=" not in entry:
            continue
        player, character = entry.split("=", 1)
        player = player.strip()
        character = character.strip()
        canonical = character if character != "DM" else player
        norm[player.lower()] = canonical
        norm[character.lower()] = canonical
        first = character.split()[0] if " " in character else character
        norm[first.lower()] = canonical
    return norm


def agent_recovery(events, existing_links, speaker_map, workers=10):
    # Normalize agents
    norm = parse_speaker_map(speaker_map)
    for e in events:
        e["agents"] = [norm.get(a.lower(), a) for a in e.get("agents", [])]

    existing = {(l["cause"], l["effect"]) for l in existing_links}

    events_by_agent = defaultdict(list)
    for e in events:
        for a in e.get("agents", []):
            events_by_agent[a].append(e)
    for a in events_by_agent:
        events_by_agent[a].sort(key=lambda e: e.get("turn", 0))

    agents = [(a, evts) for a, evts in events_by_agent.items()
              if len(evts) >= 3 and a != "MATT"]

    P3_SYS = (f"You find missing causal links between events involving the "
              f"same character.\n\n{CAUSATION_DEFINITION}\n\n"
              "Additional constraint for same-character continuation: do NOT "
              "link two events by the same character if they are separated "
              "by 10+ turns where other speakers held the floor — the "
              "discourse center shifted away and returned, so this is not a "
              "genuine continuation. Only link if A exerts force on B "
              "(speech act, information that changes B's trajectory, or "
              "direct continuation within the same tight scene).\n\n"
              "Return JSON: "
              "{\"new_links\": [{\"cause\": \"id\", \"effect\": \"id\", "
              "\"reason\": \"brief reason\"}]}")

    def process_agent(agent, evts):
        if len(evts) > 30:
            evts = evts[:15] + evts[-15:]
        agent_ids = {e["id"] for e in evts}
        # Sort so the prompt (and cache key) is stable across runs —
        # `existing` is a set and its iteration order would otherwise vary.
        known = sorted(
            (c, e) for c, e in existing if c in agent_ids and e in agent_ids)
        known_text = ""
        if known:
            known_text = ("\nKNOWN (do NOT repeat):\n" +
                          "\n".join(f"  {c} -> {e}" for c, e in known))
        event_list = "\n".join(
            f"  [{e['id']}] T{e.get('turn',0)}: {e['description'][:60]}"
            for e in evts)
        user = (f'Events involving "{agent}":\n\n{event_list}{known_text}\n\n'
                f"Any ADDITIONAL causal links? Return JSON.")
        r = api_call(P3_SYS, user)
        links = []
        reasons = {}
        if r:
            for l in r.get("new_links", []):
                c, e = l.get("cause"), l.get("effect")
                if not c or not e:
                    continue
                if (c, e) in existing or c not in agent_ids or e not in agent_ids:
                    continue
                links.append({"cause": c, "effect": e, "strength": "indirect"})
                reasons[(c, e)] = l.get("reason", "")
        return links, reasons

    new_links = []
    new_reasons = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_agent, a, e): a for a, e in agents}
        done = 0
        for f in concurrent.futures.as_completed(futures):
            links, reasons = f.result()
            for l in links:
                existing.add((l["cause"], l["effect"]))
            new_links.extend(links)
            new_reasons.update(reasons)
            done += 1
            if done % 10 == 0 and new_links:
                print(f"  D: {done}/{len(agents)}, +{len(new_links)}", flush=True)

    print(f"  Phase D: +{len(new_links)} agent recovery links", flush=True)
    return new_links, new_reasons


# ── Main orchestrator ────────────────────────────────────────────────────

def run(transcript_path, episode_id, speaker_map="", max_turns=None,
        workers=10, output_path=None):
    episode_data = json.load(open(transcript_path))
    total_turns = len(episode_data["TURNS"])
    if max_turns is None:
        max_turns = total_turns
    max_turns = min(max_turns, total_turns)

    print(f"Episode: {episode_id}, Turns: {max_turns}/{total_turns}", flush=True)
    print(f"Model: {EXTRACT_MODEL}", flush=True)
    t0 = time.time()

    # Phase A
    print(f"\n{'='*50}\nPhase A: 1-event-per-turn extraction\n{'='*50}",
          flush=True)
    events = extract_events(episode_data, max_turns, speaker_map, workers)

    # Phase B
    print(f"\n{'='*50}\nPhase B: Forward-10 causal linking\n{'='*50}",
          flush=True)
    links = forward_link(events, episode_data, max_turns, workers)

    # Phase C
    print(f"\n{'='*50}\nPhase C: Adjacent-turn recovery (±3)\n{'='*50}",
          flush=True)
    p4_links = adjacent_recovery(events, links, episode_data, max_turns, workers)
    links.extend(p4_links)

    # Phase D
    print(f"\n{'='*50}\nPhase D: Agent-scoped recovery\n{'='*50}",
          flush=True)
    p3_links = agent_recovery(events, links, speaker_map, workers)
    links.extend(p3_links)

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

    print(f"\n{'='*50}")
    print(f"DONE in {elapsed:.0f}s")
    print(f"Events: {len(events)}, Links: {len(links)} "
          f"({len(links)/max(len(events),1):.1f} l/e)")
    print(f"Adjacent coverage: {adjacent_linked}/{adjacent_total} "
          f"({100*adjacent_linked/max(adjacent_total,1):.0f}%)")
    print(f"Orphans: {orphans} ({100*orphans/max(len(events),1):.0f}%)")
    print(f"{'='*50}")

    if output_path is None:
        output_path = f"graph_v2_{episode_id}_{max_turns}.json"

    output = {
        "metadata": {
            "episode": episode_id, "turns": max_turns,
            "model": EXTRACT_MODEL, "method": "v2_1ept_fwd10_p4_p3",
            "time": round(elapsed, 1),
            "events": len(events), "links": len(links),
            "fwd_links": len(links) - len(p4_links) - len(p3_links),
            "p4_links": len(p4_links), "p3_links": len(p3_links),
            "adjacent_coverage": round(100 * adjacent_linked / max(adjacent_total, 1), 1),
        },
        "events": events,
        "causal_links": links,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2 Step 1: Dialogue Event Graph (1 event per turn)")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--speaker-map", default="")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run(args.transcript, args.episode,
        speaker_map=args.speaker_map,
        max_turns=args.max_turns,
        workers=args.workers,
        output_path=args.out)
