import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR.startswith("/private/tmp/"):
    BASE_DIR = BASE_DIR.replace("/private/tmp/", "/tmp/", 1)

CATEGORIES = ["Physical", "Verbal", "Psychological", "Mechanical Status", "Social Status"]

def normalize_distribution(dist_dict):
    total = sum(dist_dict.values())
    if total == 0:
        return [0.0] * len(CATEGORIES)
    return [dist_dict.get(c, 0) / total for c in CATEGORIES]

def analyze_taxonomy():
    print("Analyzing Taxonomy Distributions and Calculating JSD...\n")
    
    out_dir = os.path.join(BASE_DIR, "outputs", "taxonomy")
    dist_files = glob.glob(os.path.join(out_dir, "distributions_*.json"))
    
    if not dist_files:
        print("No distribution files found. Run run_batch_taxonomy.py first.")
        return
        
    all_data = {}
    for f in dist_files:
        ep = os.path.basename(f).replace("distributions_", "").replace(".json", "")
        with open(f, "r") as fh:
            all_data[ep] = json.load(fh)
            
    # Calculate JSD for each method compared to the ground-truth dialogue graph
    jsd_results = []
    
    for ep, data in all_data.items():
        if "dialogue_graph" not in data or "full" not in data["dialogue_graph"]:
            continue
            
        gt_dist_raw = data["dialogue_graph"]["full"]
        if not gt_dist_raw:
            continue
            
        gt_dist = normalize_distribution(gt_dist_raw)
        
        for method, n_dict in data.items():
            if method == "dialogue_graph": continue
            
            for n_val, dist_raw in n_dict.items():
                if not dist_raw: continue
                method_dist = normalize_distribution(dist_raw)
                
                # SciPy's jensenshannon returns the distance. JSD is distance^2, but distance is fine to report.
                js_dist = jensenshannon(gt_dist, method_dist)
                
                jsd_results.append({
                    "Episode": ep,
                    "Method": method,
                    "N": n_val,
                    "JSD": round(float(js_dist), 4),
                    "GT_Dist": [round(x, 3) for x in gt_dist],
                    "Method_Dist": [round(x, 3) for x in method_dist]
                })
                
    # Sort and print some JSD results
    print(f"{'Episode':<8} | {'Method':<15} | {'N':<7} | {'JS Dist':<7}")
    print("-" * 45)
    for res in sorted(jsd_results, key=lambda x: (x["Episode"], x["Method"], str(x["N"]))):
        print(f"{res['Episode']:<8} | {res['Method']:<15} | {res['N']:<7} | {res['JSD']:<7.4f}")
        
    # Plotting: Let's create an aggregated stacked bar chart across all episodes for N=1000
    # Average the distributions across episodes for Ground Truth, Baseline N=1000, Causal-Aware N=1000
    
    gt_avg = np.zeros(len(CATEGORIES))
    base_avg = np.zeros(len(CATEGORIES))
    ca_avg = np.zeros(len(CATEGORIES))
    chunk_avg = np.zeros(len(CATEGORIES))
    hum_avg = np.zeros(len(CATEGORIES))
    
    counts = {"gt": 0, "base": 0, "ca": 0, "chunk": 0, "hum": 0}
    
    target_n = "1000"
    
    for ep, data in all_data.items():
        if "dialogue_graph" in data and "full" in data["dialogue_graph"]:
            gt_avg += normalize_distribution(data["dialogue_graph"]["full"])
            counts["gt"] += 1
            
        if "baseline" in data and target_n in data["baseline"]:
            base_avg += normalize_distribution(data["baseline"][target_n])
            counts["base"] += 1
            
        if "causal_aware" in data and target_n in data["causal_aware"]:
            ca_avg += normalize_distribution(data["causal_aware"][target_n])
            counts["ca"] += 1
            
        if "chunked" in data and "chunked" in data["chunked"]:
            chunk_avg += normalize_distribution(data["chunked"]["chunked"])
            counts["chunk"] += 1
            
        if "human" in data and target_n in data["human"]:
            hum_avg += normalize_distribution(data["human"][target_n])
            counts["hum"] += 1
            
    if counts["gt"]: gt_avg /= counts["gt"]
    if counts["base"]: base_avg /= counts["base"]
    if counts["ca"]: ca_avg /= counts["ca"]
    if counts["chunk"]: chunk_avg /= counts["chunk"]
    if counts["hum"]: hum_avg /= counts["hum"]
    
    labels = [
        "Ground Truth",
        f"Baseline\n(N={target_n})",
        f"Causal-Aware\n(N={target_n})",
        "Chunked\nBaseline",
        f"Human\n(N={target_n})"
    ]
    distributions = [gt_avg, base_avg, ca_avg, chunk_avg, hum_avg]
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    bottoms = np.zeros(5)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, category in enumerate(CATEGORIES):
        values = [dist[i] for dist in distributions]
        ax.bar(labels, values, width=0.6, label=category, bottom=bottoms, color=colors[i])
        bottoms += values
        
    ax.set_ylabel('Proportion of Causal Links', fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_title(f'Causal Taxonomy Distribution Comparison (Averaged across episodes at N={target_n})', fontsize=13, pad=12)
    ax.tick_params(axis='x', labelsize=10.5, pad=6)
    ax.legend(title="Categories", bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    
    plot_path = os.path.join(out_dir, "distribution_comparison_Average.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved average distribution plot to {plot_path}")

    for ep, data in all_data.items():
        ep_gt = np.zeros(len(CATEGORIES))
        ep_base = np.zeros(len(CATEGORIES))
        ep_ca = np.zeros(len(CATEGORIES))
        ep_chunk = np.zeros(len(CATEGORIES))
        ep_hum = np.zeros(len(CATEGORIES))
        
        if "dialogue_graph" in data and "full" in data["dialogue_graph"]:
            ep_gt = np.array(normalize_distribution(data["dialogue_graph"]["full"]))
        if "baseline" in data and target_n in data["baseline"]:
            ep_base = np.array(normalize_distribution(data["baseline"][target_n]))
        if "causal_aware" in data and target_n in data["causal_aware"]:
            ep_ca = np.array(normalize_distribution(data["causal_aware"][target_n]))
        if "chunked" in data and "chunked" in data["chunked"]:
            ep_chunk = np.array(normalize_distribution(data["chunked"]["chunked"]))
        if "human" in data and target_n in data["human"]:
            ep_hum = np.array(normalize_distribution(data["human"][target_n]))
            
        ep_distributions = [ep_gt, ep_base, ep_ca, ep_chunk, ep_hum]
        
        fig, ax = plt.subplots(figsize=(11, 6))
        bottoms = np.zeros(5)
        for i, category in enumerate(CATEGORIES):
            values = [dist[i] for dist in ep_distributions]
            ax.bar(labels, values, width=0.6, label=category, bottom=bottoms, color=colors[i])
            bottoms += values
            
        ax.set_ylabel('Proportion of Causal Links', fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_title(f'{ep}: Causal Taxonomy Distribution (N={target_n})', fontsize=13, pad=12)
        ax.tick_params(axis='x', labelsize=10.5, pad=6)
        ax.legend(title="Categories", bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        
        ep_plot_path = os.path.join(out_dir, f"distribution_comparison_{ep}.png")
        plt.savefig(ep_plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved distribution plot to {ep_plot_path}")

    # Cross-Episode Category Distributions separated by N=250, 500, 700, 1000, and Full Episode
    # Comparing only: One-Shot Baseline, Causal-Aware Injection, Human Reference
    horizons = [
        ("250", "N = 250 Turns", {"C1E001": "250", "C1E002": "250", "C1E003": "250", "C1E004": "250"}),
        ("500", "N = 500 Turns", {"C1E001": "500", "C1E002": "500", "C1E003": "500", "C1E004": "500"}),
        ("700", "N = 700 Turns", {"C1E001": "700", "C1E002": "700", "C1E003": "700", "C1E004": "700"}),
        ("1000", "N = 1000 Turns", {"C1E001": "1000", "C1E002": "1000", "C1E003": "1000", "C1E004": "1000"}),
        ("full", "Full Episode (N = 2160–3417 Turns)", {"C1E001": "2160", "C1E002": "2882", "C1E003": "2858", "C1E004": "3417"}),
    ]

    three_labels = ["One-Shot\nBaseline", "Causal-Aware\nInjection", "Human\nReference"]

    for h_key, h_title, ep_n_map in horizons:
        b_avg = np.zeros(len(CATEGORIES))
        c_avg = np.zeros(len(CATEGORIES))
        h_avg = np.zeros(len(CATEGORIES))
        h_counts = {"base": 0, "ca": 0, "hum": 0}

        for ep, data in all_data.items():
            n_k = ep_n_map.get(ep)
            if not n_k:
                continue
            if "baseline" in data and n_k in data["baseline"]:
                b_avg += normalize_distribution(data["baseline"][n_k])
                h_counts["base"] += 1
            if "causal_aware" in data and n_k in data["causal_aware"]:
                c_avg += normalize_distribution(data["causal_aware"][n_k])
                h_counts["ca"] += 1
            if "human" in data and n_k in data["human"]:
                h_avg += normalize_distribution(data["human"][n_k])
                h_counts["hum"] += 1

        if h_counts["base"]: b_avg /= h_counts["base"]
        if h_counts["ca"]: c_avg /= h_counts["ca"]
        if h_counts["hum"]: h_avg /= h_counts["hum"]

        h_distributions = [b_avg, c_avg, h_avg]

        fig, ax = plt.subplots(figsize=(9, 6))
        bottoms = np.zeros(3)
        for i, category in enumerate(CATEGORIES):
            values = [dist[i] for dist in h_distributions]
            ax.bar(three_labels, values, width=0.5, label=category, bottom=bottoms, color=colors[i])
            bottoms += values

        ax.set_ylabel('Proportion of Causal Links', fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_title(f'Cross-Episode Category Distribution ({h_title})', fontsize=13, pad=12)
        ax.tick_params(axis='x', labelsize=11, pad=6)
        ax.legend(title="Categories", bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()

        h_plot_path = os.path.join(out_dir, f"cross_episode_distribution_n{h_key}.png" if h_key != "full" else os.path.join(out_dir, "cross_episode_distribution_full.png"))
        plt.savefig(h_plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved cross-episode horizon plot to {h_plot_path}")

    # Save JSD results
    import csv
    csv_path = os.path.join(out_dir, "jsd_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Episode", "Method", "N", "JSD", "GT_Dist", "Method_Dist"])
        writer.writeheader()
        writer.writerows(jsd_results)
    print(f"Saved JSD results to {csv_path}")


if __name__ == "__main__":
    analyze_taxonomy()
