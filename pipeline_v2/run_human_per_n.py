"""Pipeline V2 — A1-style per-N evaluation of human wiki summary.

For each N in [250, 500, 700, 1000, full], build a partial human summary from
the CRD3 aligned wiki chunks whose TURN_END < N, then run step4b + step4c +
step5c on it (just like A1 does for LLM summaries). This tells us how humans
score when they only have to summarize turns 0-N, not the whole episode.

Contrast with the full-episode human baseline: that one scores a single
whole-episode summary across N. This one gives each N its own summary.

Outputs land in the latest run directory:
  outputs/run_{ep}_*/a1/human_summary_{ep}_n{N}.txt
  outputs/run_{ep}_*/a1/sg_structured_{ep}_human_n{N}.json
  outputs/run_{ep}_*/a1/sg_filtered_{ep}_human_n{N}.json
  outputs/run_{ep}_*/a1/human_per_n_{ep}.json

Usage:
  python run_human_per_n.py --episode C1E001
  python run_human_per_n.py --episode C1E001 --run-dir outputs/run_C1E001_20260422_105703
"""
import json, os, sys, argparse, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import cache_stats
from step4b_structured_summary import extract_summary_graph_structured
from step4c_filter_summary import cmd_run as filter_cmd_run
from step5c_align_match import align_and_match

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def find_latest_run(episode_id):
    pattern = os.path.join(BASE_DIR, "outputs", f"run_{episode_id}_*")
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def build_partial_wiki(aligned_data, max_turn):
    """Concatenate unique wiki chunks whose TURN_END < max_turn."""
    seen = set()
    parts = []
    for entry in aligned_data:
        te = entry["ALIGNMENT"]["TURN END"]
        chunk = entry["CHUNK"]
        if te < max_turn and chunk not in seen:
            parts.append(chunk)
            seen.add(chunk)
    return "\n".join(parts)


def run_human_per_n(episode_id, run_dir=None):
    if run_dir is None:
        run_dir = find_latest_run(episode_id)
        if run_dir is None:
            print(f"ERROR: no run directory found for {episode_id}")
            return

    transcript_path = os.path.join(BASE_DIR, "data", "transcripts",
                                   f"{episode_id}.json")
    aligned_path = os.path.join(BASE_DIR, "data", "aligned",
                                f"aligned_c2_{episode_id}.json")
    dg_path = os.path.join(run_dir, f"graph_v2_filtered_{episode_id}.json")

    for p in [transcript_path, aligned_path, dg_path]:
        if not os.path.exists(p):
            print(f"ERROR: missing {p}")
            return

    transcript = json.load(open(transcript_path))
    aligned = json.load(open(aligned_path))
    dg = json.load(open(dg_path))
    total_turns = len(transcript["TURNS"])
    a1_dir = os.path.join(run_dir, "a1")
    os.makedirs(a1_dir, exist_ok=True)

    n_values = [250, 500, 700, 1000, total_turns]

    print(f"{'='*60}")
    print(f"Human per-N (A1-style) — {episode_id} ({total_turns} turns)")
    print(f"Run dir: {run_dir}")
    print(f"{'='*60}\n")
    print(f"{'N':>5} {'Chunks':>6} {'Chars':>6} {'Sents':>5} {'Links':>5} "
          f"{'T/S':>5} {'P':>7} {'R':>7} {'F1':>7}")

    results = []
    for N in n_values:
        partial = build_partial_wiki(aligned, N)
        n_chunks = partial.count("\n") + 1 if partial else 0
        sum_path = os.path.join(a1_dir,
                                f"human_summary_{episode_id}_n{N}.txt")
        with open(sum_path, "w") as f:
            f.write(partial)

        sg_path = os.path.join(a1_dir,
                               f"sg_structured_{episode_id}_human_n{N}.json")
        sg_filt_path = os.path.join(a1_dir,
                                    f"sg_filtered_{episode_id}_human_n{N}.json")

        if not os.path.exists(sg_path):
            sg = extract_summary_graph_structured(partial, workers=8)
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
        filter_cmd_run(fargs)

        sg_filtered = json.load(open(sg_filt_path))
        r = align_and_match(partial, sg_filtered, dg, transcript,
                            N, bfs_depth=3, workers=8)

        print(f"{N:>5} {n_chunks:>6} {len(partial):>6} {r['s_sents']:>5} "
              f"{r['s_links']:>5} {r['avg_turns_per_sent']:>5.1f} "
              f"{r['precision']:>6.1f}% {r['recall']:>6.1f}% "
              f"{r['f1']:>6.1f}%")

        results.append({
            "N": N, "wiki_chunks": n_chunks, "summary_chars": len(partial),
            **{k: v for k, v in r.items() if k != "precision_details"},
        })

    out_path = os.path.join(a1_dir, f"human_per_n_{episode_id}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(cache_stats())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2: Human wiki A1-style per-N P/R/F1")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    run_human_per_n(args.episode, run_dir=args.run_dir)
