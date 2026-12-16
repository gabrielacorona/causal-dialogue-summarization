import os
import matplotlib.pyplot as plt
import numpy as np
import csv
from collections import defaultdict

BASE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_dir = os.path.join(BASE_DIR, "outputs", "causal_aware")
os.makedirs(out_dir, exist_ok=True)

csv_path = os.path.join(out_dir, "causal_aware_comparison.csv")
episode_data = defaultdict(lambda: {'turns': [], 'base_p': [], 'ca_p': []})

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        ep = row['Episode']
        episode_data[ep]['turns'].append(int(row['N']))
        episode_data[ep]['base_p'].append(float(row['Base_P']))
        episode_data[ep]['ca_p'].append(float(row['CA_P']))

# Calculate average
avg_turns = set()
for ep_data in episode_data.values():
    avg_turns.update(ep_data['turns'])
avg_turns = sorted(list(avg_turns))

avg_base_p = []
avg_ca_p = []
for n in avg_turns:
    bp_list = [ep_data['base_p'][ep_data['turns'].index(n)] for ep_data in episode_data.values() if n in ep_data['turns']]
    ca_list = [ep_data['ca_p'][ep_data['turns'].index(n)] for ep_data in episode_data.values() if n in ep_data['turns']]
    avg_base_p.append(np.mean(bp_list))
    avg_ca_p.append(np.mean(ca_list))

episode_data["Average"] = {'turns': avg_turns, 'base_p': avg_base_p, 'ca_p': avg_ca_p}

for ep, data in episode_data.items():
    turns = data['turns']
    base_p = data['base_p']
    ca_p = data['ca_p']
    
    turn_labels = [str(t) if t < 2000 else f"Full Ep\n({t})" for t in turns]
    deltas = [ca - bp for ca, bp in zip(ca_p, base_p)]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    
    # ----------------- PANEL 1: Line Trend (Precision vs. Turns) -----------------
    ax1.plot(turns, base_p, marker='o', markersize=8, linewidth=2.5, color='#d9534f', linestyle='--', label='Before: Baseline (Phase 1)')
    ax1.plot(turns, ca_p, marker='s', markersize=8, linewidth=2.5, color='#0275d8', linestyle='-', label='After: Causal-Aware Skeleton (Phase 2)')
    
    for x, y in zip(turns, base_p):
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(-15, -15), fontsize=9, color='#a94442', fontweight='bold')
    for x, y in zip(turns, ca_p):
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(-10, 10), fontsize=9, color='#025aa5', fontweight='bold')
    
    if len(turns) >= 3:
        ax1.fill_between(turns[:3], base_p[:3], ca_p[:3], color='#5cb85c', alpha=0.18, label='Precision Gain (Anchor Benefit)')
        if len(turns) > 3:
            ax1.fill_between(turns[2:], base_p[2:], ca_p[2:], color='#f0ad4e', alpha=0.18, label='Constraint Overload Decay')
    
    ax1.axvspan(200, 850, color='#e8f5e9', alpha=0.4, zorder=0)
    ax1.text(max(turns[0], 450), max(base_p+ca_p)*0.9, "Anchor Benefit Zone\n(N ≤ 700)", fontsize=10, ha='center', color='#2e7d32', fontweight='semibold', bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#81c784", lw=1))
    
    if len(turns) > 3:
        ax1.axvspan(850, max(turns)*1.05, color='#fff3e0', alpha=0.4, zorder=0)
        ax1.text(min(1800, turns[-1]), min(base_p+ca_p)*1.5, "Constraint Overload Zone\n(N ≥ 1,000)", fontsize=10, ha='center', color='#e65100', fontweight='semibold', bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec="#ffb74d", lw=1))
    
    ax1.set_title(f"{ep}: Precision vs. Turns Trajectory", fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel("Dialogue Length N (Turns)", fontsize=11, fontweight='semibold')
    ax1.set_ylabel("Structural Precision (%) [Bounded BFS K=3]", fontsize=11, fontweight='semibold')
    ax1.set_xticks(turns)
    ax1.set_xticklabels(turn_labels)
    ax1.set_ylim(0, max(base_p + ca_p) + 10)
    ax1.legend(loc='lower left', fontsize=9, framealpha=0.95)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # ----------------- PANEL 2: Grouped Bar Chart (Direct Comparison & Delta) -----------------
    x_pos = np.arange(len(turns))
    width = 0.35
    
    rects1 = ax2.bar(x_pos - width/2, base_p, width, label='Before: Baseline (Phase 1)', color='#e57373', edgecolor='#c62828', linewidth=1.2)
    rects2 = ax2.bar(x_pos + width/2, ca_p, width, label='After: Causal-Aware Skeleton (Phase 2)', color='#64b5f6', edgecolor='#1565c0', linewidth=1.2)
    
    for rect in rects1:
        h = rect.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                     ha='center', va='center', color='white', fontweight='bold', fontsize=9)
    for rect in rects2:
        h = rect.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h / 2),
                     ha='center', va='center', color='white', fontweight='bold', fontsize=9)
    
    for i, delta in enumerate(deltas):
        max_h = max(base_p[i], ca_p[i])
        delta_color = '#2e7d32' if delta > 0 else ('#c62828' if delta < -1 else '#555555')
        sign = "+" if delta > 0 else ""
        ax2.annotate(f"Δ {sign}{delta:.1f}%",
                     xy=(x_pos[i], max_h + 1.5),
                     ha='center', va='bottom',
                     fontsize=10, fontweight='bold', color=delta_color)
    
    ax2.set_title(f"{ep}: Direct Precision Delta by Turn Count", fontsize=13, fontweight='bold', pad=12)
    ax2.set_xlabel("Dialogue Length N (Turns)", fontsize=11, fontweight='semibold')
    ax2.set_ylabel("Structural Precision (%)", fontsize=11, fontweight='semibold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(turn_labels)
    ax2.set_ylim(0, max(base_p + ca_p) + 10)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.95)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    
    plt.suptitle(f"{ep} - Impact of Causal-Aware Context Injection: Before vs. After Implementation", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plot_path = os.path.join(out_dir, f"precision_vs_turns_comparison_{ep}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Successfully generated comparison plot for {ep}: {plot_path}")
