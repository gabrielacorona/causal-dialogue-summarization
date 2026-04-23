"""Render the pass-1 / pass-2 filter illustration figure for the paper.

Picks an E001 source event with a balanced mix of kept and rejected
candidates, and shows each candidate's pass-1 reason alongside the filter
verdict. The figure illustrates how the speech-act filter separates
genuine communicative force from topological ordering in dialogue graph
construction.

Usage:
  python docs/figures/make_filter_figure.py

Output:
  docs/figures/filter_illustration.png
  docs/figures/filter_illustration.pdf
"""
import glob
import json
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ID = "t12_zac_reports_audio_bottleneck"


def latest_run(ep):
    matches = sorted(glob.glob(os.path.join(REPO, "outputs", f"run_{ep}_*")))
    return matches[-1]


def load_case():
    RUN = latest_run("C1E001")
    reasons = json.load(
        open(os.path.join(RUN, "graph_v2_structured_fwd20_C1E001_reasons.json")))
    graph = json.load(
        open(os.path.join(RUN, "graph_v2_filtered_C1E001.json")))
    events = {e["id"]: e for e in graph["events"]}
    kept = {(l["cause"], l["effect"]) for l in graph["causal_links"]}

    src = events[SRC_ID]
    cands = []
    for k, reason in reasons.items():
        c, t = k.split("|")
        if c == SRC_ID:
            tev = events.get(t, {})
            cands.append({
                "id": t,
                "turn": tev.get("turn", -1),
                "desc": tev.get("description", ""),
                "reason": reason,
                "keep": (c, t) in kept,
            })
    cands.sort(key=lambda c: c["turn"])
    return src, cands


def wrap(text, width):
    """Simple word wrap to N chars per line."""
    out, line = [], []
    n = 0
    for w in text.split():
        if n + len(w) + 1 > width and line:
            out.append(" ".join(line))
            line, n = [w], len(w)
        else:
            line.append(w)
            n += len(w) + 1
    if line:
        out.append(" ".join(line))
    return "\n".join(out)


def draw():
    src, cands = load_case()
    # Partition and keep turn order within each group: KEEPs top, REJECTs below
    keeps = [c for c in cands if c["keep"]]
    rejects = [c for c in cands if not c["keep"]]
    ordered = keeps + rejects

    fig, ax = plt.subplots(figsize=(11, 10))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    keep_face = "#e3f5e0"
    keep_edge = "#2a7a20"
    rej_face = "#fbe4e4"
    rej_edge = "#a52525"
    src_face = "#dae8f7"
    src_edge = "#1f4e8c"

    # Source box on left
    src_box = FancyBboxPatch(
        (0.25, 4.7), 2.9, 1.6,
        boxstyle="round,pad=0.12",
        linewidth=1.8, edgecolor=src_edge, facecolor=src_face)
    ax.add_patch(src_box)
    ax.text(1.7, 6.55, "SOURCE", ha="center", va="center",
            fontsize=10, style="italic", color=src_edge)
    ax.text(1.7, 5.9, f"T{src['turn']}", ha="center", va="center",
            fontsize=11, fontweight="bold", color=src_edge)
    ax.text(1.7, 5.2, wrap(src["description"], 26),
            ha="center", va="center", fontsize=9, color="#222")

    # Candidate boxes on right, grouped and stacked
    x_cand = 4.8
    cand_w = 5.9
    cand_h = 1.12
    gap = 0.12
    top, bottom = 9.7, 0.3
    n = len(ordered)
    total_h = n * cand_h + (n - 1) * gap
    start_y = (top + bottom) / 2 + total_h / 2 - cand_h / 2
    ys = [start_y - i * (cand_h + gap) for i in range(n)]

    src_right = (3.15, 5.5)

    for y, c in zip(ys, ordered):
        face = keep_face if c["keep"] else rej_face
        edge = keep_edge if c["keep"] else rej_edge
        label = "KEEP" if c["keep"] else "REJECT"

        # Target box with reason inside
        box = FancyBboxPatch(
            (x_cand, y - cand_h / 2), cand_w, cand_h,
            boxstyle="round,pad=0.08",
            linewidth=1.3, edgecolor=edge, facecolor=face)
        ax.add_patch(box)

        # Header: T-number + description
        ax.text(x_cand + 0.18, y + cand_h / 2 - 0.22,
                f"T{c['turn']}", ha="left", va="center",
                fontsize=10, fontweight="bold", color=edge)
        ax.text(x_cand + 0.75, y + cand_h / 2 - 0.22,
                wrap(c["desc"], 58), ha="left", va="center",
                fontsize=9, color="#222")

        # Reason inside the box, italic
        ax.text(x_cand + 0.18, y - 0.18,
                f'reason: "{wrap(c["reason"], 78)}"',
                ha="left", va="top", fontsize=8.2, style="italic",
                color="#555")

        # Verdict badge on the right
        ax.text(x_cand + cand_w - 0.18, y + cand_h / 2 - 0.22,
                label, ha="right", va="center",
                fontsize=8.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.22",
                          facecolor=edge, edgecolor="none"))

        # Arrow from source
        arr = FancyArrowPatch(
            src_right, (x_cand - 0.02, y),
            arrowstyle="-|>", linestyle="-" if c["keep"] else "--",
            color=edge, linewidth=1.2,
            mutation_scale=11, alpha=0.6,
            connectionstyle=f"arc3,rad={0.05 if y > 5 else -0.05}")
        ax.add_patch(arr)

    # Group dividers: horizontal separator between keeps and rejects
    if keeps and rejects:
        y_div = (ys[len(keeps) - 1] - cand_h / 2 +
                 ys[len(keeps)] + cand_h / 2) / 2
        ax.plot([x_cand - 0.1, x_cand + cand_w + 0.1], [y_div, y_div],
                color="#aaa", linewidth=0.7, linestyle=":")

    # Titles
    ax.text(5.5, 10.2,
            "Pass 1 candidate generation → Pass 2 speech-act filter",
            ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(5.5, 9.85,
            f"E001 source T{src['turn']}: Zac warns the cast of an audio "
            "bottleneck. Pass 1 proposes 7 candidates with reasons; pass 2 "
            "keeps 3.",
            ha="center", va="center", fontsize=9.5, color="#555")

    # Legend
    kept_patch = mpatches.Patch(facecolor=keep_face, edgecolor=keep_edge,
                                label="Kept: genuine communicative force "
                                      "(speech act triggers response)")
    rej_patch = mpatches.Patch(facecolor=rej_face, edgecolor=rej_edge,
                               label="Rejected: mere sequence, transitive "
                                     "chain, or topical co-occurrence")
    ax.legend(handles=[kept_patch, rej_patch],
              loc="lower center", bbox_to_anchor=(0.5, -0.02),
              fontsize=9, ncol=2, frameon=False)

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"filter_illustration.{ext}")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved: {path}")


if __name__ == "__main__":
    draw()
