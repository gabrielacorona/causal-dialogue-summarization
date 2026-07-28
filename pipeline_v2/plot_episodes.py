import json
import os
import matplotlib.pyplot as plt
from collections import defaultdict

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
results_path = os.path.join(BASE_DIR, "outputs", "bfs_sweep", "bfs_sweep_results.json")
out_dir = os.path.join(BASE_DIR, "outputs", "bfs_sweep")

with open(results_path, "r") as f:
    all_results = json.load(f)

# Group by episode -> k -> n -> precision
ep_k_n_precisions = defaultdict(lambda: defaultdict(dict))

for r in all_results:
    ep = r['episode']
    k = r['bfs_depth']
    n = r['N']
    ep_k_n_precisions[ep][k][n] = r['precision']

# Plot for each episode
for ep, k_n_precisions in ep_k_n_precisions.items():
    plt.figure(figsize=(10, 6))
    
    k_keys = sorted(list(k_n_precisions.keys()), key=lambda x: 9999 if str(x) in ['∞', 'unbounded'] else int(x))
    
    for k in k_keys:
        n_vals = sorted(list(k_n_precisions[k].keys()))
        precisions = [k_n_precisions[k][n] for n in n_vals]
        
        plt.plot(n_vals, precisions, marker='o', label=f"K={k}")
        
    plt.title(f"Precision vs Dialogue Length (N) across BFS Depths (K) - {ep}")
    plt.xlabel("Dialogue Length N (Turns)")
    plt.ylabel("Precision (%)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title="BFS Depth (K)")
    plt.tight_layout()
    
    plot_path = os.path.join(out_dir, f"precision_vs_n_{ep}.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Saved Plot: {plot_path}")
    plt.close()
