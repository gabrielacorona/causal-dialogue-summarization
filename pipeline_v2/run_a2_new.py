"""Pipeline V2 — Run A2: Position Invariance (new pipeline).

Runs position-specific summaries (prefix/mid/end at N=200 and N=500) through
step4b+4c+5c to get precision at different dialogue positions.

Also computes A4 (content region baseline) from the same data.

Usage:
  python run_a2_new.py --episode C1E001
"""
import json, os, sys, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import api_call_text, cache_stats, C1_SPEAKER_MAP
from step4b_structured_summary import extract_summary_graph_structured
from step5c_align_match import align_and_match


def generate_window_summary(transcript, t_start, t_end):
    """Summarize a specific turn window. Uses the same prompt format as
    run_a1's prefix summaries, which means windows starting at t=0 will
    share a cache key with the matching A1 run."""
    turns = transcript["TURNS"][t_start:t_end]
    turns_text = "\n".join(
        f"[Turn {t_start + i}] {t['NAMES'][0]}: {' '.join(t['UTTERANCES'])}"
        for i, t in enumerate(turns))
    system = "You write detailed narrative summaries of D&D sessions."
    if t_start == 0:
        user = (f"Write a detailed narrative summary of this transcript "
                f"(turns 0-{t_end-1}):\n\n{turns_text}")
    else:
        user = (f"Write a detailed narrative summary of this transcript "
                f"(turns {t_start}-{t_end-1}):\n\n{turns_text}")
    return api_call_text(system, user, max_tokens=8192)

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def run_a2(episode_id, filtered_graph_path=None, out_dir=None):
    # Find transcript in data/transcripts/ first, then fall back to BASE_DIR
    transcript_path = os.path.join(BASE_DIR, "data", "transcripts",
                                   f"{episode_id}.json")
    if not os.path.exists(transcript_path):
        transcript_path = os.path.join(BASE_DIR, f"{episode_id}.json")
    transcript = json.load(open(transcript_path))
    total_turns = len(transcript["TURNS"])

    # Find filtered dialogue graph (use param if given, else default location)
    if filtered_graph_path is None:
        filtered_graph_path = os.path.join(
            BASE_DIR, f"graph_v2_filtered_{episode_id}.json")
    if not os.path.exists(filtered_graph_path):
        print(f"ERROR: Filtered graph not found: {filtered_graph_path}")
        return
    dg = json.load(open(filtered_graph_path))

    # Output directory (position summaries live here, generated on demand)
    if out_dir is None:
        out_dir = os.path.join(BASE_DIR, "pipeline_v2", f"a2_new_{episode_id}")
    os.makedirs(out_dir, exist_ok=True)

    # Define position windows
    if episode_id == "C1E001":
        positions = {
            "prefix_200": (0, 200),
            "prefix_500": (0, 500),
            "mid_200": (720, 920),
            "mid_500": (720, 1220),
            "end_200": (1960, 2160),
            "end_500": (1660, 2160),
        }
    elif episode_id == "C1E002":
        positions = {
            "prefix_200": (0, 200),
            "prefix_500": (0, 500),
            "mid_200": (960, 1160),
            "mid_500": (960, 1460),
            "end_200": (2682, 2882),
            "end_500": (2382, 2882),
        }
    else:
        # Generic: prefix from 0, mid from middle, end from last
        mid_start = total_turns // 2 - 100
        positions = {
            "prefix_200": (0, 200),
            "prefix_500": (0, 500),
            "mid_200": (mid_start, mid_start + 200),
            "mid_500": (mid_start, mid_start + 500),
            "end_200": (total_turns - 200, total_turns),
            "end_500": (total_turns - 500, total_turns),
        }

    print(f"{'='*60}")
    print(f"A2: Position Invariance — {episode_id}")
    print(f"{'='*60}\n")

    results = []
    print(f"{'Label':>12} {'Window':>14} {'N':>4} {'Sents':>5} {'Links':>5} "
          f"{'T/S':>5} {'P':>7} {'R':>7} {'F1':>7}")

    for label, (t_start, t_end) in positions.items():
        N = t_end - t_start

        # Resolve position summary. Precedence:
        #   1. out_dir (this run)
        #   2. any prior outputs/run_{ep}_*/a2/ (re-runs reuse the original)
        #   3. fresh generation via api_call_text (hits shared disk cache)
        sum_path = os.path.join(out_dir, f"summary_{episode_id}_{label}.txt")
        if not os.path.exists(sum_path):
            import glob
            prior_pattern = os.path.join(
                BASE_DIR, "outputs", f"run_{episode_id}_*", "a2",
                f"summary_{episode_id}_{label}.txt")
            prior = sorted(p for p in glob.glob(prior_pattern)
                           if os.path.realpath(p) !=
                              os.path.realpath(sum_path))
            if prior:
                import shutil
                shutil.copy(prior[-1], sum_path)
                print(f"  {label}: reused summary from {prior[-1]}")
            else:
                summary = generate_window_summary(transcript, t_start, t_end)
                if not summary:
                    print(f"  {label}: generation failed, skipping")
                    continue
                with open(sum_path, "w") as f:
                    f.write(summary)
        summary = open(sum_path).read()

        # Extract + filter summary graph
        sg_path = os.path.join(out_dir, f"sg_structured_{episode_id}_{label}.json")
        sg_filt_path = os.path.join(out_dir, f"sg_filtered_{episode_id}_{label}.json")

        if not os.path.exists(sg_filt_path):
            if not os.path.exists(sg_path):
                sg = extract_summary_graph_structured(summary, workers=8)
                with open(sg_path, "w") as f:
                    json.dump(sg, f, indent=2)
                reasons_path = sg_path.replace(".json", "_reasons.json")
                with open(reasons_path, "w") as f:
                    json.dump(sg.get("reasons", {}), f, indent=2)

            # Filter
            class FilterArgs:
                pass
            fargs = FilterArgs()
            fargs.sg = sg_path
            fargs.out = sg_filt_path
            fargs.workers = 16
            from step4c_filter_summary import cmd_run
            cmd_run(fargs)

        sg_filtered = json.load(open(sg_filt_path))

        # Compute metrics — evaluate against t_end (the window covers t_start to t_end)
        r = align_and_match(summary, sg_filtered, dg, transcript,
                            t_end, bfs_depth=3, workers=8)

        window_str = f"T{t_start}-T{t_end-1}"
        print(f"{label:>12} {window_str:>14} {N:>4} {r['s_sents']:>5} "
              f"{r['s_links']:>5} {r['avg_turns_per_sent']:>5.1f} "
              f"{r['precision']:>6.1f}% {r['recall']:>6.1f}% {r['f1']:>6.1f}%")

        results.append({
            "label": label, "window": window_str, "N": N,
            "t_start": t_start, "t_end": t_end,
            **{k: v for k, v in r.items() if k != "precision_details"},
        })

    # Summary table: precision drop 200→500 by position
    print(f"\nPrecision drop (200→500 turns) by position:")
    for pos in ["prefix", "mid", "end"]:
        r200 = next((r for r in results if r["label"] == f"{pos}_200"), None)
        r500 = next((r for r in results if r["label"] == f"{pos}_500"), None)
        if r200 and r500:
            drop = r500["precision"] - r200["precision"]
            print(f"  {pos:>8}: {r200['precision']:.1f}% → {r500['precision']:.1f}% "
                  f"({'+' if drop >= 0 else ''}{drop:.1f}pp)")

    # Save
    results_path = os.path.join(out_dir, f"a2_results_{episode_id}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {results_path}")
    print(cache_stats())

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V2: Run A2 — Position Invariance (new pipeline)")
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    run_a2(args.episode)
