"""Pipeline V2 — Phase 1: BFS Depth (K) Sensitivity Analysis.

Runs a parameter sweep across BFS validation depth K in {1, 2, 3, 5, 7, 0 (unbounded)}
for all episodes and N values to isolate whether the observed precision cliff is a
metric artifact (imposed by bounded BFS K=3) or a true reasoning collapse in the LLM.

Usage:
  python3 pipeline_v2/analyze_bfs_sweep.py --episodes C1E001,C1E002,C1E003 \
    --k-values 1,2,3,5,7,0 --out-dir outputs/bfs_sweep
"""
import json
import os
import glob
import sys
import argparse
import csv
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step5c_align_match import align_and_match

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)


def find_latest_run_dir(episode_id):
    pattern = os.path.join(BASE_DIR, "outputs", f"run_{episode_id}_*")
    runs = sorted(glob.glob(pattern))
    return runs[-1] if runs else None


def run_bfs_sweep(episodes, k_values, out_dir, workers=8):
    os.makedirs(out_dir, exist_ok=True)
    all_results = []

    print(f"{'='*80}")
    print(f"BFS DEPTH (K) SENSITIVITY SWEEP — Episodes: {', '.join(episodes)}")
    print(f"K Values: {[('∞' if k <= 0 else k) for k in k_values]}")
    print(f"{'='*80}\n")

    for ep in episodes:
        run_dir = find_latest_run_dir(ep)
        if not run_dir:
            print(f"[WARN] No run directory found for {ep} in outputs/run_{ep}_* — skipping.")
            continue

        dg_path = os.path.join(run_dir, f"graph_v2_filtered_{ep}.json")
        transcript_path = os.path.join(BASE_DIR, "data", "transcripts", f"{ep}.json")
        if not os.path.exists(dg_path) or not os.path.exists(transcript_path):
            print(f"[WARN] Missing dialogue graph or transcript for {ep} — skipping.")
            continue

        dg = json.load(open(dg_path))
        transcript = json.load(open(transcript_path))
        total_turns = len(transcript["TURNS"])

        a1_dir = os.path.join(run_dir, "a1")
        if not os.path.exists(a1_dir):
            print(f"[WARN] No a1/ directory found in {run_dir} — skipping.")
            continue

        # Discover N values from existing oneshot summaries in a1/
        sum_files = glob.glob(os.path.join(a1_dir, f"summary_{ep}_n*.txt"))
        n_values = set()
        for sf in sum_files:
            base = os.path.basename(sf)
            # Match n<int> or n<int>_...
            parts = base.replace(f"summary_{ep}_n", "").split(".")
            try:
                val = int(parts[0])
                n_values.add(val)
            except ValueError:
                pass

        if not n_values:
            n_values = {250, 500, 700, 1000, total_turns}

        n_sorted = sorted(n_values)
        print(f"\n── Episode {ep} (Total turns: {total_turns}, N values: {n_sorted}) ──")

        for N in n_sorted:
            sum_path = os.path.join(a1_dir, f"summary_{ep}_n{N}.txt")
            sg_path = os.path.join(a1_dir, f"sg_filtered_{ep}_n{N}.json")

            if not os.path.exists(sum_path) or not os.path.exists(sg_path):
                print(f"  [SKIP] N={N}: Missing summary or filtered summary graph in {a1_dir}")
                continue

            summary_text = open(sum_path).read()
            sg = json.load(open(sg_path))

            print(f"\n  Evaluating N={N} ({len(sg['events'])} sents, {len(sg['causal_links'])} links):")
            for k in k_values:
                k_label = "∞" if k <= 0 else str(k)
                res = align_and_match(
                    summary_text, sg, dg, transcript, max_turn=N,
                    bfs_depth=k, workers=workers
                )
                res["episode"] = ep
                all_results.append(res)

    # ── Save aggregated results ──────────────────────────────────────────
    json_path = os.path.join(out_dir, "bfs_sweep_results.json")
    if os.path.exists(json_path):
        existing = json.load(open(json_path))
        existing = [r for r in existing if r['episode'] not in episodes]
        all_results = existing + all_results

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    csv_path = os.path.join(out_dir, "bfs_sweep_table.csv")
    if all_results:
        fieldnames = ["episode", "N", "bfs_depth", "precision", "recall", "f1",
                      "s_sents", "s_links", "d_events", "d_links", "matched", "d_covered"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in all_results:
                writer.writerow(r)

    # ── Print summary markdown table ─────────────────────────────────────
    print(f"\n\n{'='*80}")
    print("BFS DEPTH SENSITIVITY SWEEP — SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Episode':<8} {'N':>6} {'BFS (K)':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 52)
    for r in all_results:
        print(f"{r['episode']:<8} {r['N']:>6} {str(r['bfs_depth']):>8} {r['precision']:>9.1f}% {r['recall']:>7.1f}% {r['f1']:>7.1f}%")
    print(f"{'='*80}")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV:  {csv_path}\n")

    # ── Generate Graphs ──────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        # Group by K, then by N, collect precisions across episodes
        k_n_precisions = defaultdict(lambda: defaultdict(list))
        for r in all_results:
            k = r['bfs_depth']
            n = r['N']
            k_n_precisions[k][n].append(r['precision'])

        plt.figure(figsize=(10, 6))
        
        # Sort K values for consistent coloring (put 'unbounded' last)
        k_keys = sorted(list(k_n_precisions.keys()), key=lambda x: 9999 if str(x) in ['∞', 'unbounded'] else int(x))
        
        for k in k_keys:
            n_vals = sorted(list(k_n_precisions[k].keys()))
            mean_prec = []
            std_prec = []
            for n in n_vals:
                vals = k_n_precisions[k][n]
                mean_prec.append(np.mean(vals))
                std_prec.append(np.std(vals) if len(vals) > 1 else 0)
            
            mean_prec = np.array(mean_prec)
            std_prec = np.array(std_prec)
            
            line, = plt.plot(n_vals, mean_prec, marker='o', label=f"K={k}")
            plt.fill_between(n_vals, 
                             mean_prec - std_prec, 
                             mean_prec + std_prec, 
                             alpha=0.2, color=line.get_color())
            
        plt.title("Precision vs Dialogue Length (N) across BFS Depths (K)")
        plt.xlabel("Dialogue Length N (Turns)")
        plt.ylabel("Precision (%)")
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(title="BFS Depth (K)")
        plt.tight_layout()
        
        plot_path = os.path.join(out_dir, "precision_vs_n_sweep.png")
        plt.savefig(plot_path, dpi=300)
        print(f"Saved Plot: {plot_path}\n")
    except ImportError:
        print("[WARN] matplotlib or numpy not installed. Skipping graph generation.")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run BFS Depth (K) sensitivity sweep across episodes and N values.")
    parser.add_argument("--episodes", default="C1E001,C1E002,C1E003", help="Comma-separated episode IDs")
    parser.add_argument("--k-values", default="1,2,3,5,7,0", help="Comma-separated BFS depths (0 for unbounded)")
    parser.add_argument("--out-dir", default=os.path.join(BASE_DIR, "outputs", "bfs_sweep"), help="Output directory")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker threads")
    args = parser.parse_args()

    eps = [e.strip() for e in args.episodes.split(",") if e.strip()]
    ks = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    run_bfs_sweep(eps, ks, args.out_dir, workers=args.workers)
