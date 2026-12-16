import os
import matplotlib.pyplot as plt
import numpy as np
import json
from collections import defaultdict

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_dir = os.path.join(BASE_DIR, "outputs", "causal_aware")
os.makedirs(out_dir, exist_ok=True)

# Data from outputs/bfs_sweep/bfs_sweep_results.json
results_path = os.path.join(BASE_DIR, "outputs", "bfs_sweep", "bfs_sweep_results.json")
with open(results_path, 'r') as f:
    data = json.load(f)

depth_labels = ["K=1", "K=2", "K=3\n(Standard)", "K=5", "K=7", "K=∞\n(Unbounded)"]
x_indices = np.arange(len(depth_labels))
depth_map = {1: 0, 2: 1, 3: 2, 5: 3, 7: 4, "unbounded": 5}

episode_data = defaultdict(lambda: defaultdict(lambda: [0]*6))
for row in data:
    ep = row['episode']
    n = row['N']
    d = row['bfs_depth']
    if d in depth_map:
        idx = depth_map[d]
        episode_data[ep][n][idx] = row['precision']

# Calculate average across episodes
avg_data = defaultdict(lambda: [0]*6)
ep_counts = defaultdict(int)
for ep, n_data in episode_data.items():
    for n, p_list in n_data.items():
        for i, val in enumerate(p_list):
            avg_data[n][i] += val
        ep_counts[n] += 1

for n in avg_data:
    for i in range(6):
        avg_data[n][i] /= max(1, ep_counts[n])
        
episode_data["Average"] = avg_data

for ep, n_data in episode_data.items():
    p_n250 = n_data.get(250, [0]*6)
    p_n700 = n_data.get(700, [0]*6)
    
    # Get the max N for "Full Episode"
    max_n = max(n_data.keys())
    p_full = n_data[max_n]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    
    # ----------------- PANEL 1: Precision vs. BFS Depth Boundary (K) -----------------
    ax1.plot(x_indices, p_n250, marker='o', linewidth=2.5, color='#2e7d32', label='Short Context (N=250 turns)')
    ax1.plot(x_indices, p_n700, marker='^', linewidth=2.0, color='#0275d8', linestyle='--', label='Mid Context (N=700 turns)')
    ax1.plot(x_indices, p_full, marker='s', linewidth=2.8, color='#d9534f', linestyle='-', label=f'Full Episode (N={max_n} turns)')
    
    # Annotate points
    for idx, val in zip(x_indices, p_n250):
        if val > 0:
            ax1.annotate(f"{val:.1f}%", (idx, val), textcoords="offset points", xytext=(0, 8), fontsize=8.5, ha='center', color='#1b5e20', fontweight='bold')
    for idx, val in zip(x_indices, p_full):
        if val > 0:
            ax1.annotate(f"{val:.1f}%", (idx, val), textcoords="offset points", xytext=(0, -14), fontsize=8.5, ha='center', color='#c62828', fontweight='bold')
    
    # Shaded gap showing negligible recovery
    if p_full[2] > 0 and p_full[-1] > 0:
        ax1.fill_between(x_indices[2:], [p_full[2]]*4, p_full[2:], color='#ffcdd2', alpha=0.6, label=f'Recovery Gap: K=3 to K=∞ (+{(p_full[-1] - p_full[2]):.1f}%)')
        ax1.annotate(f"Negligible Recovery:\nOnly +{(p_full[-1] - p_full[2]):.1f}% Gain at K=∞", xy=(x_indices[-1], p_full[-1]), xytext=(x_indices[-2], max(22, p_full[-1]+5)),
                     arrowprops=dict(arrowstyle="->", color='#c62828', lw=1.5),
                     fontsize=9.5, fontweight='bold', color='#c62828', bbox=dict(boxstyle="round,pad=0.3", fc="#ffebee", ec="#ef9a9a", lw=1))
    
    ax1.set_title(f"{ep}: Structural Precision vs. BFS Search Depth Boundary (K)", fontsize=12.5, fontweight='bold', pad=12)
    ax1.set_xlabel("Validation Search Depth (K)", fontsize=11, fontweight='semibold')
    ax1.set_ylabel("Structural Precision (%)", fontsize=11, fontweight='semibold')
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(depth_labels)
    ax1.set_ylim(0, max(max(p_n250), max(p_n700), max(p_full)) + 10)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=9, framealpha=0.95)
    
    # ----------------- PANEL 2: Metric Artifact vs. True Collapse Decomposition -----------------
    ns_sorted = sorted(n_data.keys())
    categories = [f"N={n}" for n in ns_sorted]
    if max_n in ns_sorted:
        categories[-1] = f"Full Episode\n(N={max_n})"
        
    k3_vals = [n_data[n][2] for n in ns_sorted]
    kinf_vals = [n_data[n][5] for n in ns_sorted]
    gains = [inf - k3 for inf, k3 in zip(kinf_vals, k3_vals)]
    
    x_cats = np.arange(len(categories))
    width = 0.35
    
    rects1 = ax2.bar(x_cats - width/2, k3_vals, width, label='Standard Metric (Bounded K=3)', color='#42a5f5', edgecolor='#1565c0', lw=1.2)
    rects2 = ax2.bar(x_cats + width/2, kinf_vals, width, label='Unbounded Metric (K=∞)', color='#ab47bc', edgecolor='#6a1b9a', lw=1.2)
    
    for r in rects1:
        h = r.get_height()
        if h > 0:
            ax2.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h / 2),
                         ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
    for r in rects2:
        h = r.get_height()
        if h > 0:
            ax2.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h / 2),
                         ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
    
    for i, g in enumerate(gains):
        max_h = max(k3_vals[i], kinf_vals[i])
        if max_h > 0:
            ax2.annotate(f"Δ +{g:.1f}%", xy=(x_cats[i], max_h + 1.2),
                         ha='center', va='bottom', fontsize=9, fontweight='bold', color='#4a148c')
    
    ax2.set_title(f"{ep}: Precision Recovery from Bounded (K=3) to Unbounded (K=∞)", fontsize=12.5, fontweight='bold', pad=12)
    ax2.set_xlabel("Dialogue Length N (Turns)", fontsize=11, fontweight='semibold')
    ax2.set_ylabel("Structural Precision (%)", fontsize=11, fontweight='semibold')
    ax2.set_xticks(x_cats)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0, max(kinf_vals) + 10)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.95)
    
    plt.suptitle(f"{ep} - Proof of Reasoning Collapse: Negligible Precision Recovery Under Unbounded BFS (K=∞)", fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plot_path = os.path.join(out_dir, f"bfs_depth_recovery_plot_{ep}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Successfully generated BFS depth recovery plot for {ep}: {plot_path}")

