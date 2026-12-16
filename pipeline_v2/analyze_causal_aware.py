import json
import os
import sys
import glob
import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)

def analyze_causal_aware(episodes=["C1E001", "C1E002", "C1E003", "C1E004"]):
    print(f"\nAnalyzing Causal-Aware Context Injection vs Baseline for {episodes}...")
    
    # 1. Load Baseline Data
    baseline_path = os.path.join(BASE_DIR, "outputs", "bfs_sweep", "bfs_sweep_results.json")
    baseline_data = defaultdict(dict)
    
    if os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            sweep = json.load(f)
            for r in sweep:
                # Use K=3 as baseline
                if r.get("bfs_depth") == 3 or r.get("bfs_depth") == "3":
                    baseline_data[r["episode"]][r["N"]] = {
                        "precision": r["precision"],
                        "recall": r["recall"],
                        "f1": r["f1"]
                    }
    else:
        print(f"[WARN] Baseline sweep data not found at {baseline_path}")

    # 2. Load Causal-Aware Data
    ca_data = defaultdict(dict)
    for ep in episodes:
        ca_pattern = os.path.join(BASE_DIR, "outputs", f"run_{ep}_*", "causal_aware", f"results_{ep}.json")
        ca_files = sorted(glob.glob(ca_pattern))
        if ca_files:
            with open(ca_files[-1], "r") as f:
                res = json.load(f)
                for r in res:
                    ca_data[ep][r["N"]] = {
                        "precision": r["precision"],
                        "recall": r["recall"],
                        "f1": r["f1"]
                    }
        else:
            print(f"[WARN] Causal-aware data not found for {ep}")

    # 3. Aggregate Data
    n_values = sorted(list(set(n for ep in baseline_data for n in baseline_data[ep].keys())))
    
    baseline_avg = defaultdict(lambda: {"p": [], "r": [], "f1": []})
    ca_avg = defaultdict(lambda: {"p": [], "r": [], "f1": []})

    comparison_results = []
    
    for ep in episodes:
        for n in n_values:
            b_metrics = baseline_data.get(ep, {}).get(n)
            c_metrics = ca_data.get(ep, {}).get(n)
            
            if b_metrics and c_metrics:
                baseline_avg[n]["p"].append(b_metrics["precision"])
                baseline_avg[n]["r"].append(b_metrics["recall"])
                baseline_avg[n]["f1"].append(b_metrics["f1"])
                
                ca_avg[n]["p"].append(c_metrics["precision"])
                ca_avg[n]["r"].append(c_metrics["recall"])
                ca_avg[n]["f1"].append(c_metrics["f1"])
                
                comparison_results.append({
                    "Episode": ep,
                    "N": n,
                    "Base_P": b_metrics["precision"],
                    "CA_P": c_metrics["precision"],
                    "Delta_P": round(c_metrics["precision"] - b_metrics["precision"], 1),
                    "Base_R": b_metrics["recall"],
                    "CA_R": c_metrics["recall"],
                    "Delta_R": round(c_metrics["recall"] - b_metrics["recall"], 1),
                })
                
    # Print quantitative summary
    print("\n--- Summary Comparison (Averaged across episodes) ---")
    print(f"{'N':>6} | {'Base_P':>8} {'CA_P':>8} {'(+/-)':>6} | {'Base_R':>8} {'CA_R':>8} {'(+/-)':>6}")
    print("-" * 65)
    for n in n_values:
        if len(baseline_avg[n]["p"]) == 0: continue
        
        bp = np.mean(baseline_avg[n]["p"])
        cp = np.mean(ca_avg[n]["p"])
        dp = cp - bp
        
        br = np.mean(baseline_avg[n]["r"])
        cr = np.mean(ca_avg[n]["r"])
        dr = cr - br
        
        print(f"{n:>6} | {bp:>8.1f} {cp:>8.1f} {dp:>6.1f} | {br:>8.1f} {cr:>8.1f} {dr:>6.1f}")

    # 4. Generate Plot
    out_dir = os.path.join(BASE_DIR, "outputs", "causal_aware")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    
    valid_ns = [n for n in n_values if len(baseline_avg[n]["p"]) > 0]
    
    # Plot Baseline Precision
    bp_means = [np.mean(baseline_avg[n]["p"]) for n in valid_ns]
    bp_stds = [np.std(baseline_avg[n]["p"]) for n in valid_ns]
    plt.plot(valid_ns, bp_means, marker='o', linestyle='--', color='red', label="Baseline (No Injection)")
    plt.fill_between(valid_ns, np.array(bp_means)-np.array(bp_stds), np.array(bp_means)+np.array(bp_stds), alpha=0.1, color='red')
    
    # Plot Causal-Aware Precision
    cp_means = [np.mean(ca_avg[n]["p"]) for n in valid_ns]
    cp_stds = [np.std(ca_avg[n]["p"]) for n in valid_ns]
    plt.plot(valid_ns, cp_means, marker='o', linestyle='-', color='blue', label="Causal-Aware (Injected Skeleton)")
    plt.fill_between(valid_ns, np.array(cp_means)-np.array(cp_stds), np.array(cp_means)+np.array(cp_stds), alpha=0.1, color='blue')
    
    plt.title("Precision Cliff: Baseline vs. Causal-Aware Context Injection")
    plt.xlabel("Dialogue Length N (Turns)")
    plt.ylabel("Precision (%) [K=3 Bounded BFS]")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    
    plot_path = os.path.join(out_dir, "precision_comparison_plot.png")
    plt.savefig(plot_path, dpi=300)
    print(f"\nSaved Comparison Plot: {plot_path}")
    
    csv_path = os.path.join(out_dir, "causal_aware_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Episode", "N", "Base_P", "CA_P", "Delta_P", "Base_R", "CA_R", "Delta_R"])
        writer.writeheader()
        writer.writerows(comparison_results)
    print(f"Saved CSV Data: {csv_path}")

if __name__ == "__main__":
    analyze_causal_aware()
