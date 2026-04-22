"""Pipeline V2 — Run A5: Chunked vs One-shot Precision Comparison.

Tests whether reducing search space (chunked summarization) recovers
the precision lost at full episode length (the precision cliff).

Experiment:
  1. Generate chunked summary (10 chunks × ~200 turns, neutral labels, GPT-5.4-mini)
  2. Extract + filter summary graph for chunked summary
  3. Compute metrics using same filtered dialogue graph + embedding alignment
  4. Compare against one-shot full-episode metrics

Usage:
  python run_a5_chunked.py --transcript C1E001.json --episode C1E001 \
    --dialogue-graph graph_v2_filtered_C1E001.json \
    --oneshot-summary pipeline_v2/a1_v2/summary_C1E001_n2160.txt \
    --oneshot-sg pipeline_v2/sg_filtered_v4_C1E001_n2160.json \
    --out-dir pipeline_v2/a5_e001
"""
import json, os, sys, time, argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import api_call_text, cache_stats, C1_SPEAKER_MAP
from step4b_structured_summary import extract_summary_graph_structured
from step4c_filter_summary import cmd_run as filter_summary_run
from step5c_align_match import align_and_match


def default_chunks(total_turns, n_chunks=10):
    """Generate roughly equal-sized chunks."""
    size = total_turns // n_chunks
    chunks = []
    for i in range(n_chunks):
        ts = i * size
        te = min((i + 1) * size, total_turns) if i < n_chunks - 1 else total_turns
        chunks.append({"ts": ts, "te": te, "index": i})
    return chunks


def generate_chunked_summary(transcript_path, episode_id, chunks, out_dir,
                             model="gpt-5.4-mini"):
    """Generate summary for each chunk, concatenate."""
    episode_data = json.load(open(transcript_path))
    os.makedirs(out_dir, exist_ok=True)

    all_parts = []
    for chunk in chunks:
        label = f"Scene {chunk['index']+1} (Turns {chunk['ts']}-{chunk['te']-1})"
        turns = episode_data["TURNS"][chunk["ts"]:chunk["te"]]
        turns_text = "\n".join(
            f"[Turn {chunk['ts']+i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"
            for i, t in enumerate(turns))

        system = "You write detailed narrative summaries of D&D session segments."
        user = (f"Write a detailed narrative summary of this portion of a "
                f"D&D transcript.\n\n"
                f"Section: {label}\n\n"
                f"Transcript:\n{turns_text}")

        summary = api_call_text(system, user, max_tokens=8192, model=model)
        if summary:
            all_parts.append(summary)
            print(f"  Chunk {chunk['index']}: T{chunk['ts']}-T{chunk['te']-1} "
                  f"→ {len(summary)} chars", flush=True)
        else:
            print(f"  Chunk {chunk['index']}: FAILED", flush=True)

    full_summary = "\n\n".join(all_parts)
    sum_path = os.path.join(out_dir, f"summary_{episode_id}_chunked.txt")
    with open(sum_path, "w") as f:
        f.write(full_summary)
    print(f"  Total: {len(full_summary)} chars, {len(all_parts)} chunks",
          flush=True)
    return sum_path, full_summary


def run_a5(transcript_path, episode_id, dialogue_graph_path,
           oneshot_summary_path, oneshot_sg_path,
           out_dir="pipeline_v2/a5", n_chunks=10):
    """Run the full A5 experiment."""
    transcript = json.load(open(transcript_path))
    dg = json.load(open(dialogue_graph_path))
    total_turns = len(transcript["TURNS"])
    os.makedirs(out_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"A5: Chunked vs One-shot — {episode_id}")
    print(f"{'='*60}")

    # ── Step 1: Generate chunked summary ────────────────────────────────
    chunks = default_chunks(total_turns, n_chunks)
    print(f"\nStep 1: Generating chunked summary ({n_chunks} chunks)...",
          flush=True)

    sum_path = os.path.join(out_dir, f"summary_{episode_id}_chunked.txt")
    if not os.path.exists(sum_path):
        # Fallback: look for an existing chunked summary in any prior run
        import glob
        import shutil
        base_dir = os.path.realpath(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        if base_dir.startswith("/private/tmp/"):
            base_dir = base_dir.replace("/private/tmp/", "/tmp/", 1)
        prior_pattern = os.path.join(
            base_dir, "outputs", f"run_{episode_id}_*", "a5",
            f"summary_{episode_id}_chunked.txt")
        prior = sorted(p for p in glob.glob(prior_pattern)
                       if os.path.realpath(p) != os.path.realpath(sum_path))
        if prior:
            shutil.copy(prior[-1], sum_path)
            print(f"  Reused chunked summary from {prior[-1]}", flush=True)

    if os.path.exists(sum_path):
        chunked_summary = open(sum_path).read()
        print(f"  Loaded: {len(chunked_summary)} chars", flush=True)
    else:
        sum_path, chunked_summary = generate_chunked_summary(
            transcript_path, episode_id, chunks, out_dir)

    # ── Step 2: Extract + filter chunked summary graph ──────────────────
    print(f"\nStep 2: Extracting chunked summary graph...", flush=True)
    sg_path = os.path.join(out_dir, f"sg_structured_{episode_id}_chunked.json")
    sg_filt_path = os.path.join(out_dir,
                                f"sg_filtered_{episode_id}_chunked.json")

    if os.path.exists(sg_filt_path):
        print(f"  Loaded cached filtered graph", flush=True)
    else:
        if os.path.exists(sg_path):
            print(f"  Loaded cached structured graph", flush=True)
        else:
            sg = extract_summary_graph_structured(chunked_summary, workers=8)
            with open(sg_path, "w") as f:
                json.dump(sg, f, indent=2)
            reasons_path = sg_path.replace(".json", "_reasons.json")
            with open(reasons_path, "w") as f:
                json.dump(sg.get("reasons", {}), f, indent=2)

        print(f"  Filtering summary graph...", flush=True)
        # Use step4c's run command via subprocess-style args
        class Args:
            pass
        args = Args()
        args.sg = sg_path
        args.out = sg_filt_path
        args.workers = 16
        from step4c_filter_summary import cmd_run
        cmd_run(args)

    # ── Step 3: Compute metrics ─────────────────────────────────────────
    print(f"\nStep 3: Computing metrics...", flush=True)
    sg_chunked = json.load(open(sg_filt_path))
    chunked_summary = open(sum_path).read()

    print(f"\n--- Chunked ---")
    r_chunked = align_and_match(
        chunked_summary, sg_chunked, dg, transcript,
        total_turns, bfs_depth=3, workers=8)

    # ── Step 4: One-shot comparison ─────────────────────────────────────
    print(f"\n--- One-shot (for comparison) ---")
    sg_oneshot = json.load(open(oneshot_sg_path))
    oneshot_summary = open(oneshot_summary_path).read()

    r_oneshot = align_and_match(
        oneshot_summary, sg_oneshot, dg, transcript,
        total_turns, bfs_depth=3, workers=8)

    # ── Step 4: Per-N comparison (chunked vs one-shot at A1 boundaries) ──
    # Reuses the s2d/d2s mappings from the concatenated run — no new API calls.
    # For each N, filter to sentences aligned within T0-N and evaluate against
    # the dialogue subgraph for that range.
    print(f"\nStep 4: Per-N chunked vs one-shot comparison...", flush=True)

    # Reconstruct s2d/d2s from the concatenated run (all cached)
    from step5c_align_match import (get_embeddings, cosine_sim,
                                     needleman_wunsch, get_aligned_turn_ranges,
                                     api_call_structured, bfs_path, MARGIN)
    import numpy as np
    import concurrent.futures

    d_events_all = [e for e in dg["events"]
                    if e.get("turn", 0) < total_turns]
    turn_to_id = {e.get("turn", 0): e["id"] for e in d_events_all}
    turn_text = {}
    for i, t in enumerate(transcript["TURNS"][:total_turns]):
        speaker = t["NAMES"][0] if t["NAMES"] else "???"
        turn_text[i] = f"[T{i}] {speaker}: {' '.join(t['UTTERANCES'])}"

    s_events_c = sg_chunked["events"]
    s_embeds = get_embeddings([e["description"] for e in s_events_c])
    d_embeds = get_embeddings([e["description"] for e in d_events_all])

    score_matrix = np.zeros((len(s_events_c), len(d_events_all)))
    for i in range(len(s_events_c)):
        for j in range(len(d_events_all)):
            if s_embeds[i] and d_embeds[j]:
                score_matrix[i, j] = cosine_sim(s_embeds[i], d_embeds[j])

    alignment = needleman_wunsch(
        [e["id"] for e in s_events_c],
        [e["id"] for e in d_events_all],
        score_matrix, gap_penalty=-0.15)
    primary_turns = get_aligned_turn_ranges(alignment, d_events_all)

    # Pass 2 matching (all cached)
    s2d = defaultdict(list)
    d2s = defaultdict(set)

    def _pass2(idx):
        se = s_events_c[idx]
        primary = primary_turns.get(idx)
        if primary is None:
            return se["id"], []
        t_min = max(0, primary - MARGIN)
        t_max = min(total_turns - 1, primary + MARGIN)
        dialogue_window = "\n".join(
            turn_text[t] for t in range(t_min, t_max + 1) if t in turn_text)
        events_window = "\n".join(
            f"T{e.get('turn', 0)}: {e['description']}"
            for e in d_events_all if t_min <= e.get("turn", 0) <= t_max)
        PASS2_SYS = (
            f"Match a summary sentence to specific dialogue turns. "
            f"You are given the actual dialogue text and event descriptions "
            f"for turns T{t_min}-T{t_max}.\n\n"
            f"ACTUAL DIALOGUE:\n{dialogue_window}\n\n"
            f"EVENT DESCRIPTIONS:\n{events_window}")
        r = api_call_structured(
            PASS2_SYS,
            f"Which specific turn(s) does this sentence describe? "
            f"Only include turns where the described event ACTUALLY occurs. "
            f"Maximum 10 turns.\n"
            f"SENTENCE: {se['description']}\n"
            f"Return JSON: {{\"turns\": [N, M, ...]}}",
            max_tokens=128)
        if r and r.get("turns"):
            return se["id"], [t for t in r["turns"] if t_min <= t <= t_max]
        return se["id"], [primary]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(_pass2, i) for i in range(len(s_events_c))]
        for f in concurrent.futures.as_completed(futures):
            sid, turns = f.result()
            for t in turns:
                did = turn_to_id.get(t)
                if did:
                    s2d[sid].append(did)
                    d2s[did].add(sid)

    s_adj_c = defaultdict(set)
    for l in sg_chunked["causal_links"]:
        s_adj_c[l["cause"]].add(l["effect"])

    # Per-N evaluation
    n_values = [250, 500, 700, 1000, total_turns]
    per_n_results = []

    print(f"\n{'N':>5} {'Type':>8} {'Sents':>5} {'Links':>5} "
          f"{'P':>7} {'R':>7} {'F1':>7}")

    for N in n_values:
        # Chunked: filter to sentences aligned within T0-N
        chunk_sents = {s_events_c[i]["id"] for i in range(len(s_events_c))
                       if primary_turns.get(i, 0) < N}
        chunk_s_links = [l for l in sg_chunked["causal_links"]
                         if l["cause"] in chunk_sents
                         and l["effect"] in chunk_sents]

        # Dialogue subgraph T0-N
        d_events_n = {e["id"]: e for e in dg["events"]
                      if e.get("turn", 0) < N}
        d_links_n = [l for l in dg["causal_links"]
                     if l["cause"] in d_events_n
                     and l["effect"] in d_events_n]
        d_adj_n = defaultdict(set)
        for l in d_links_n:
            d_adj_n[l["cause"]].add(l["effect"])

        # Precision
        tp_p = 0
        for l in chunk_s_links:
            cs = [c for c in s2d.get(l["cause"], []) if c in d_events_n]
            es = [e for e in s2d.get(l["effect"], []) if e in d_events_n]
            if cs and es and any(bfs_path(d_adj_n, ci, ei, 3)
                                 for ci in cs for ei in es):
                tp_p += 1

        # Recall
        d2s_n = {did: sids & chunk_sents
                 for did, sids in d2s.items() if did in d_events_n}
        tp_r = 0
        for dl in d_links_n:
            sas = d2s_n.get(dl["cause"], set())
            sbs = d2s_n.get(dl["effect"], set())
            if sas and sbs and any(bfs_path(s_adj_c, sa, sb, 3)
                                    for sa in sas for sb in sbs):
                tp_r += 1

        cp = 100 * tp_p / max(len(chunk_s_links), 1)
        cr = 100 * tp_r / max(len(d_links_n), 1)
        cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) else 0

        per_n_results.append({
            "N": N, "chunked_sents": len(chunk_sents),
            "chunked_links": len(chunk_s_links),
            "chunked_P": round(cp, 1), "chunked_R": round(cr, 1),
            "chunked_F1": round(cf1, 1),
        })

        print(f"{N:>5} {'chunked':>8} {len(chunk_sents):>5} "
              f"{len(chunk_s_links):>5} {cp:>6.1f}% {cr:>6.1f}% "
              f"{cf1:>6.1f}%")

    # ── Final results ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"A5 RESULTS — {episode_id}")
    print(f"{'='*60}")
    print(f"{'':>12} {'Sents':>6} {'Links':>6} {'Chars':>7} "
          f"{'T/S':>5} {'P':>7} {'R':>7} {'F1':>7}")
    for label, r in [("One-shot", r_oneshot), ("Chunked", r_chunked)]:
        print(f"{label:>12} {r['s_sents']:>6} {r['s_links']:>6} "
              f"{r['summary_chars']:>7} {r['avg_turns_per_sent']:>5.1f} "
              f"{r['precision']:>6.1f}% {r['recall']:>6.1f}% "
              f"{r['f1']:>6.1f}%")

    delta_p = r_chunked["precision"] - r_oneshot["precision"]
    print(f"\nPrecision delta: {'+' if delta_p >= 0 else ''}{delta_p:.1f}pp")
    if delta_p > 5:
        print(f"→ Chunking RECOVERS precision. Search space reduction helps.")
    elif delta_p < -5:
        print(f"→ Chunking HURTS precision. Unexpected.")
    else:
        print(f"→ No significant difference.")

    # Save results
    results = {
        "episode": episode_id,
        "n_chunks": n_chunks,
        "total_turns": total_turns,
        "oneshot": {k: v for k, v in r_oneshot.items()
                    if k != "precision_details"},
        "chunked": {k: v for k, v in r_chunked.items()
                    if k != "precision_details"},
        "precision_delta": round(delta_p, 1),
        "per_n": per_n_results,
    }
    results_path = os.path.join(out_dir, f"a5_results_{episode_id}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {results_path}")
    print(cache_stats())

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2: Run A5 — Chunked vs One-shot Precision")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--dialogue-graph", required=True)
    parser.add_argument("--oneshot-summary", required=True,
                        help="One-shot full-episode summary text file")
    parser.add_argument("--oneshot-sg", required=True,
                        help="Filtered one-shot summary graph")
    parser.add_argument("--n-chunks", type=int, default=10)
    parser.add_argument("--out-dir", default="pipeline_v2/a5")
    args = parser.parse_args()

    run_a5(args.transcript, args.episode, args.dialogue_graph,
           args.oneshot_summary, args.oneshot_sg,
           out_dir=args.out_dir, n_chunks=args.n_chunks)
