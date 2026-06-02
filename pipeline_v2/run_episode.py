"""Pipeline V2 — Full episode orchestrator.

Runs the complete pipeline for one episode. All outputs go to:
  outputs/run_{episode}_{timestamp}/
    graph_v2_structured_fwd20_{ep}.json
    graph_v2_filtered_{ep}.json
    a1/
      summary_{ep}_n{N}.txt
      sg_structured_{ep}_n{N}.json
      sg_filtered_{ep}_n{N}.json
      sg_filtered_{ep}_human.json  (if human wiki exists)
    a2/
      sg_filtered_{ep}_{position}_{N}.json
      a2_results_{ep}.json
    a5/
      summary_{ep}_chunked.txt
      sg_filtered_{ep}_chunked.json
      a5_results_{ep}.json

Inputs are read from canonical locations:
  {BASE_DIR}/{episode}.json                         — transcript
  {BASE_DIR}/pipeline_v2/human_summary_{ep}.txt     — wiki summary
  {BASE_DIR}/pipeline_v2/a2_v2_{ep_short}/          — position summaries

All API calls are disk-cached, so re-runs are free.

Usage:
  python run_episode.py --episode C1E002 [--skip-a5]
"""
import json, os, sys, time, argparse
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (api_call_text, cache_stats, C1_SPEAKER_MAP,
                    EXTRACT_MODEL, OPENAI_KEY, _cache_key, _cache_get,
                    _cache_set, _cache_stats)

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def find_file(pattern, directory=BASE_DIR):
    import glob
    matches = glob.glob(os.path.join(directory, pattern))
    return matches[0] if matches else None


def ensure_transcript(episode_id):
    """Ensure data/transcripts/{ep}.json exists. Download if missing."""
    import urllib.request
    data_dir = os.path.join(BASE_DIR, "data", "transcripts")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{episode_id}.json")
    if not os.path.exists(path):
        print(f"  Downloading transcript for {episode_id}...", flush=True)
        url = (f"https://raw.githubusercontent.com/RevanthRameshkumar/CRD3/"
               f"master/data/cleaned%20data/{episode_id}.json")
        urllib.request.urlretrieve(url, path)
    return path


def ensure_wiki_summary(episode_id):
    """Ensure data/wiki_summaries/human_summary_{ep}.txt exists.
    Extracts from CRD3 aligned data if missing."""
    import urllib.request
    wiki_dir = os.path.join(BASE_DIR, "data", "wiki_summaries")
    aligned_dir = os.path.join(BASE_DIR, "data", "aligned")
    os.makedirs(wiki_dir, exist_ok=True)
    os.makedirs(aligned_dir, exist_ok=True)

    wiki_path = os.path.join(wiki_dir, f"human_summary_{episode_id}.txt")
    if os.path.exists(wiki_path):
        return wiki_path

    # Need to extract from aligned data
    aligned_path = os.path.join(aligned_dir, f"aligned_c2_{episode_id}.json")
    if not os.path.exists(aligned_path):
        print(f"  Downloading aligned data for {episode_id}...", flush=True)
        url = (f"https://raw.githubusercontent.com/RevanthRameshkumar/CRD3/"
               f"master/data/aligned%20data/c%3D2/{episode_id}_2_0.json")
        try:
            urllib.request.urlretrieve(url, aligned_path)
        except Exception as e:
            print(f"  Failed to download aligned data: {e}")
            return None

    # Extract wiki from aligned data
    d = json.load(open(aligned_path))
    wiki_chunks = []
    seen = set()
    for entry in d:
        chunk = entry.get("CHUNK", "")
        if chunk and chunk not in seen:
            wiki_chunks.append(chunk)
            seen.add(chunk)

    if not wiki_chunks:
        return None

    with open(wiki_path, "w") as f:
        f.write("\n".join(wiki_chunks))
    print(f"  Extracted wiki summary: {len(wiki_chunks)} chunks, "
          f"{sum(len(c) for c in wiki_chunks)} chars", flush=True)
    return wiki_path


def run_episode(episode_id, skip_a5=False, run_causal_aware=False):
    t0_total = time.time()

    # Ensure inputs exist
    print(f"Checking inputs for {episode_id}...", flush=True)
    transcript_path = ensure_transcript(episode_id)
    if not transcript_path or not os.path.exists(transcript_path):
        print(f"ERROR: Could not obtain transcript for {episode_id}")
        return

    transcript = json.load(open(transcript_path))
    total_turns = len(transcript["TURNS"])

    # Output directory for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(BASE_DIR, "outputs",
                           f"run_{episode_id}_{timestamp}")
    a1_dir = os.path.join(run_dir, "a1")
    a2_dir = os.path.join(run_dir, "a2")
    a5_dir = os.path.join(run_dir, "a5")
    ca_dir = os.path.join(run_dir, "causal_aware")
    os.makedirs(a1_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"EPISODE: {episode_id} ({total_turns} turns)")
    print(f"OUTPUT: {run_dir}")
    print(f"{'='*60}\n")

    # ── Step 1b: Structured fwd20 ──────────────────────────────────────
    structured_graph_path = os.path.join(
        run_dir, f"graph_v2_structured_fwd20_{episode_id}.json")
    filtered_graph_path = os.path.join(
        run_dir, f"graph_v2_filtered_{episode_id}.json")

    # Check if we can reuse dialogue graphs from a prior run
    import glob, shutil
    prior_struct_pattern = os.path.join(
        BASE_DIR, "outputs", f"run_{episode_id}_*",
        f"graph_v2_structured_fwd20_{episode_id}.json")
    prior_filt_pattern = os.path.join(
        BASE_DIR, "outputs", f"run_{episode_id}_*",
        f"graph_v2_filtered_{episode_id}.json")

    prior_struct_files = sorted(p for p in glob.glob(prior_struct_pattern)
                                if os.path.realpath(p) != os.path.realpath(structured_graph_path))
    prior_filt_files = sorted(p for p in glob.glob(prior_filt_pattern)
                              if os.path.realpath(p) != os.path.realpath(filtered_graph_path))

    reused_dialogue_graph = False
    if prior_struct_files and prior_filt_files:
        struct_dirs = {os.path.dirname(f) for f in prior_struct_files}
        filt_dirs = {os.path.dirname(f) for f in prior_filt_files}
        common_dirs = sorted(list(struct_dirs.intersection(filt_dirs)))
        if common_dirs:
            best_dir = common_dirs[-1]
            src_struct = os.path.join(best_dir, f"graph_v2_structured_fwd20_{episode_id}.json")
            src_filt = os.path.join(best_dir, f"graph_v2_filtered_{episode_id}.json")
            src_reasons = os.path.join(best_dir, f"graph_v2_structured_fwd20_{episode_id}_reasons.json")

            shutil.copy(src_struct, structured_graph_path)
            shutil.copy(src_filt, filtered_graph_path)
            if os.path.exists(src_reasons):
                shutil.copy(src_reasons, os.path.join(run_dir, f"graph_v2_structured_fwd20_{episode_id}_reasons.json"))

            print(f"Reused dialogue event graphs from prior run: {best_dir}", flush=True)
            reused_dialogue_graph = True

    if not reused_dialogue_graph:
        print(f"Step 1b: Structured fwd20 extraction...", flush=True)
        # Look for pre-extracted events in data/events/ (avoid Phase A rerun
        # and preserve cache hits for downstream steps)
        events_path = os.path.join(BASE_DIR, "data", "events",
                                    f"events_{episode_id}.json")
        if not os.path.exists(events_path):
            events_path = None
            print(f"  No cached events at {events_path}, will run Phase A",
                  flush=True)

        from step1b_structured_fwd20 import run as run_step1b
        run_step1b(transcript_path, episode_id,
                   speaker_map=C1_SPEAKER_MAP,
                   events_from=events_path,
                   output_path=structured_graph_path,
                   workers=8)

        # ── Step 1c: Filter dialogue graph ─────────────────────────────────
        print(f"\nStep 1c: Filtering dialogue graph...", flush=True)
        from step1c_filter_batch import FILTER_SYSTEM, FILTER_MODEL
        from step1c_filter_batch import extract_reasons_from_cache
        import concurrent.futures

        graph = json.load(open(structured_graph_path))
        events = graph["events"]
        links = graph["causal_links"]
        event_by_id = {e["id"]: e for e in events}

        # Prefer the reasons file written by step1b (covers Phase B', C, D).
        # Fall back to cache extraction (Phase B' only) for older runs.
        reasons_path = structured_graph_path.replace(".json", "_reasons.json")
        if os.path.exists(reasons_path):
            raw = json.load(open(reasons_path))
            reasons = {tuple(k.split("|", 1)): v for k, v in raw.items()}
            print(f"  Loaded {len(reasons)} reasons from {reasons_path}",
                  flush=True)
        else:
            reasons = extract_reasons_from_cache(events, transcript, total_turns)

        def _filter_cache_key(user_prompt):
            return _cache_key(FILTER_MODEL + "_filter_v5",
                              FILTER_SYSTEM, user_prompt, 64)

        def api_call_filter(user_prompt):
            key = _filter_cache_key(user_prompt)
            cached = _cache_get(key)
            if cached is not None:
                return cached
            _cache_stats["misses"] += 1
            for a in range(3):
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
                        _cache_set(key, result)
                        return result
                    if a < 2:
                        time.sleep(2 * (a + 1))
                except:
                    if a < 2:
                        time.sleep(2)
            return None

        kept_links = []
        removed = 0
        missing_reason = 0
        items_to_filter = []

        for l in links:
            rkey = (l["cause"], l["effect"])
            # After the unified filter refactor, every link (B', C, D) has a
            # reason. If one is missing, the link was generated by legacy code
            # that has since been replaced — treat it as a quality miss rather
            # than silently keeping.
            reason = reasons.get(rkey, "")
            if not reason:
                missing_reason += 1
                removed += 1
                continue
            src = event_by_id.get(l["cause"], {})
            tgt = event_by_id.get(l["effect"], {})
            gap = tgt.get("turn", 0) - src.get("turn", 0)
            user_prompt = (
                f"SOURCE (T{src.get('turn','?')}): {src.get('description','?')}\n"
                f"TARGET (T{tgt.get('turn','?')}, gap={gap}): {tgt.get('description','?')}\n"
                f"STATED REASON: {reason}\n\n"
                f"Does this reason describe genuine causation where SOURCE "
                f"specifically causes TARGET?")

            cached = _cache_get(_filter_cache_key(user_prompt))
            if cached is not None:
                if cached.get("keep", False):
                    kept_links.append(l)
                else:
                    removed += 1
                continue
            items_to_filter.append((l, user_prompt))

        print(f"  Cached: {len(links) - len(items_to_filter) - missing_reason}, "
              f"To filter: {len(items_to_filter)}, "
              f"No-reason dropped: {missing_reason}", flush=True)

        if items_to_filter:
            done = 0

            def process(item):
                l, prompt = item
                result = api_call_filter(prompt)
                if result is None:
                    raise RuntimeError("API call failed, check quota")
                return l, result.get("keep", False)

            with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
                futures = [ex.submit(process, item) for item in items_to_filter]
                for f in concurrent.futures.as_completed(futures):
                    l, keep = f.result()
                    if keep:
                        kept_links.append(l)
                    else:
                        removed += 1
                    done += 1
                    if done % 500 == 0:
                        print(f"  {done}/{len(items_to_filter)} filtered",
                              flush=True)

        final_links = kept_links

        # Components
        from collections import deque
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

        output = {
            "metadata": {
                **graph["metadata"],
                "method": "v2_1ept_structured_fwd20_filtered_v5",
                "pre_filter_links": len(links),
                "post_filter_links": len(final_links),
                "components": components,
            },
            "events": events,
            "causal_links": final_links,
        }
        with open(filtered_graph_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"  Saved: {filtered_graph_path} "
              f"({len(final_links)} links, {components} components)",
              flush=True)

    # ── Steps 3-5: Summaries + metrics per N ──────────────────────────
    dg = json.load(open(filtered_graph_path))
    n_values = [250, 500, 700, 1000, total_turns]

    from step4b_structured_summary import extract_summary_graph_structured
    from step5c_align_match import align_and_match

    print(f"\nSteps 3-5: Summaries + metrics at each N...", flush=True)
    print(f"{'N':>5} {'Sents':>5} {'Links':>5} {'T/S':>5} "
          f"{'P':>7} {'R':>7} {'F1':>7}")

    for N in n_values:
        sum_path = os.path.join(a1_dir, f"summary_{episode_id}_n{N}.txt")

        if not os.path.exists(sum_path):
            turns = transcript["TURNS"][:N]
            turns_text = "\n".join(
                f"[Turn {i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"
                for i, t in enumerate(turns))
            system = "You write detailed narrative summaries of D&D sessions."
            user = (f"Write a detailed narrative summary of this transcript "
                    f"(turns 0-{N-1}):\n\n{turns_text}")
            summary = api_call_text(system, user, max_tokens=8192)
            with open(sum_path, "w") as f:
                f.write(summary)

        summary = open(sum_path).read()

        # Extract + filter summary graph
        sg_path = os.path.join(a1_dir, f"sg_structured_{episode_id}_n{N}.json")
        sg_filt_path = os.path.join(a1_dir, f"sg_filtered_{episode_id}_n{N}.json")

        if not os.path.exists(sg_path):
            sg = extract_summary_graph_structured(summary, workers=8)
            with open(sg_path, "w") as f:
                json.dump(sg, f, indent=2)
            with open(sg_path.replace(".json", "_reasons.json"), "w") as f:
                json.dump(sg.get("reasons", {}), f, indent=2)

        class FilterArgs:
            pass
        fargs = FilterArgs()
        fargs.sg = sg_path
        fargs.out = sg_filt_path
        fargs.workers = 16
        from step4c_filter_summary import cmd_run
        cmd_run(fargs)

        sg_filtered = json.load(open(sg_filt_path))
        r = align_and_match(summary, sg_filtered, dg, transcript,
                            N, bfs_depth=3, workers=8)
        print(f"{N:>5} {r['s_sents']:>5} {r['s_links']:>5} "
              f"{r['avg_turns_per_sent']:>5.1f} "
              f"{r['precision']:>6.1f}% {r['recall']:>6.1f}% "
              f"{r['f1']:>6.1f}%")

    # ── Human baseline (A1-style per-N using CRD3 aligned wiki chunks) ─
    # Builds partial human summary from wiki chunks covering turns 0-N,
    # then runs step4b + step4c + step5c at each N. Full N included.
    human_sum_path = ensure_wiki_summary(episode_id)
    aligned_path = os.path.join(BASE_DIR, "data", "aligned",
                                f"aligned_c2_{episode_id}.json")
    if os.path.exists(aligned_path):
        print(f"\nHuman baseline (per-N)...", flush=True)
        from run_human_per_n import run_human_per_n
        run_human_per_n(episode_id, run_dir=run_dir)
    else:
        print(f"\nHuman baseline: no aligned data at {aligned_path}",
              flush=True)

    # ── A1b: Output saturation (no API calls, just file lengths) ──────
    print(f"\nA1b: Output saturation...", flush=True)
    a1b_results = []
    print(f"{'N':>5} {'Chars':>6} {'Words':>6} {'Ch/turn':>7}")
    for N in n_values:
        sp = os.path.join(a1_dir, f"summary_{episode_id}_n{N}.txt")
        if os.path.exists(sp):
            text = open(sp).read()
            chars = len(text)
            words = len(text.split())
            ct = chars / N if N else 0
            print(f"{N:>5} {chars:>6} {words:>6} {ct:>6.1f}")
            a1b_results.append({"N": N, "chars": chars, "words": words,
                                "chars_per_turn": round(ct, 1)})
    a1b_path = os.path.join(a1_dir, f"a1b_results_{episode_id}.json")
    with open(a1b_path, "w") as f:
        json.dump(a1b_results, f, indent=2)

    # ── A2: Position invariance ───────────────────────────────────────
    print(f"\nA2: Position invariance...", flush=True)
    from run_a2_new import run_a2
    run_a2(episode_id, filtered_graph_path=filtered_graph_path,
           out_dir=a2_dir)

    # ── A5: Chunked comparison ────────────────────────────────────────
    if not skip_a5:
        print(f"\nA5: Chunked comparison...", flush=True)
        oneshot_sum = os.path.join(a1_dir,
                                   f"summary_{episode_id}_n{total_turns}.txt")
        oneshot_sg = os.path.join(a1_dir,
                                  f"sg_filtered_{episode_id}_n{total_turns}.json")

        from run_a5_chunked import run_a5
        run_a5(transcript_path, episode_id, filtered_graph_path,
               oneshot_sum, oneshot_sg,
               out_dir=a5_dir, n_chunks=10)

    # ── Causal-Aware Dialogue Summarization (New Logic) ───────────────
    if run_causal_aware:
        print(f"\nCausal-Aware dialogue summarization experiment...", flush=True)
        from run_causal_aware import run_causal_aware_experiment
        run_causal_aware_experiment(episode_id, filtered_graph_path, ca_dir)

    elapsed = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"DONE: {episode_id} in {elapsed:.0f}s")
    print(f"Output: {run_dir}")
    print(f"{'='*60}")
    print(cache_stats())

    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2: Full episode pipeline orchestrator")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--skip-a5", action="store_true")
    parser.add_argument("--run-causal-aware", action="store_true",
                        help="Run the Causal-Aware Summarization experiment")
    args = parser.parse_args()

    run_episode(args.episode, skip_a5=args.skip_a5,
                run_causal_aware=args.run_causal_aware)
