"""Arc-diagram visualization of the E001 dialogue causal graph.

Each event is a dot along a horizontal timeline (x = turn number). Each
causal link is a semicircular arc from cause turn to effect turn above
the line. Short arcs cluster into a dense fringe near the axis (most
links span 1-3 turns, the speech-act kind). Long arcs stand out as
narrative bridges across scenes. Color encodes arc span bucket.

Two panels:
  - Top: full episode (2160 turns), all 4223 filtered causal links
  - Bottom: zoom on turns 700-900 to show the local speech-act texture

Usage:
  python visualizations/figures/make_arc_diagram.py [--episode C1E001]

Output:
  visualizations/figures/arc_diagram_{ep}.png / .pdf
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.patches import FancyArrowPatch


REPO = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def pick_run(episode):
    matches = sorted(glob.glob(os.path.join(REPO, "outputs", f"run_{episode}_*")))
    if not matches:
        raise SystemExit(f"No run found for {episode}")
    return matches[-1]


def load_graph(episode):
    run = pick_run(episode)
    path = os.path.join(run, f"graph_v2_filtered_{episode}.json")
    g = json.load(open(path))
    by_id = {e["id"]: e.get("turn", 0) for e in g["events"]}
    links = []
    for l in g["causal_links"]:
        c, e = by_id.get(l["cause"]), by_id.get(l["effect"])
        if c is not None and e is not None:
            lo, hi = min(c, e), max(c, e)
            links.append((lo, hi, hi - lo))
    links.sort(key=lambda x: x[2])  # short arcs drawn first (behind)
    turns = sorted(by_id.values())
    return g, turns, links


def span_color(span):
    # Green → yellow → red as arc span grows
    if span <= 3:
        return "#2a7a20"
    if span <= 10:
        return "#c6a21a"
    if span <= 50:
        return "#d06620"
    return "#a52525"


def draw_arcs(ax, turns, links, x_range, title, show_ylabel=True):
    lo_x, hi_x = x_range
    # Filter to links within the visible range
    visible = [(c, e, s) for (c, e, s) in links if c >= lo_x and e <= hi_x]
    max_span = max((s for _, _, s in visible), default=1)

    # Plot event dots
    visible_turns = [t for t in turns if lo_x <= t <= hi_x]
    ax.scatter(visible_turns, [0] * len(visible_turns),
               s=2, color="#222", alpha=0.55, zorder=3)

    # Arc height is log-scaled and independent of arc width. A span-1 link
    # gets a small perceptible lift; the long outliers stretch near the top.
    log_max = np.log1p(max(max_span, 2))
    for c, e, span in visible:
        h = np.log1p(span) / log_max
        col = span_color(span)
        lw = 0.5 if span <= 3 else (0.7 if span <= 50 else 1.1)
        alpha = 0.35 if span <= 3 else (0.6 if span <= 50 else 0.9)
        theta = np.linspace(0, np.pi, 48)
        cx = (c + e) / 2
        rx = max((e - c) / 2, 0.5)
        ry = 0.9 * h  # axis y-range is [0, 1]
        xs = cx + rx * np.cos(theta)
        ys = ry * np.sin(theta)
        ax.plot(xs, ys, color=col, linewidth=lw, alpha=alpha, zorder=2)

    # Axis cosmetics
    ax.set_xlim(lo_x - 10, hi_x + 10)
    ax.set_ylim(-0.05, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title(title, fontsize=11, loc="left")
    if show_ylabel:
        ax.text(lo_x - (hi_x - lo_x) * 0.015, 0.5, "causal\nlinks",
                ha="right", va="center", fontsize=8, color="#555",
                rotation=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="C1E001")
    ap.add_argument("--zoom-start", type=int, default=700,
                    help="Start turn for zoom panel")
    ap.add_argument("--zoom-end", type=int, default=900,
                    help="End turn for zoom panel")
    args = ap.parse_args()

    g, turns, links = load_graph(args.episode)
    total_turns = max(turns) + 1

    fig, (ax_full, ax_zoom) = plt.subplots(
        2, 1, figsize=(15, 7),
        gridspec_kw={"height_ratios": [2, 1], "hspace": 0.55})

    # Full episode
    draw_arcs(ax_full, turns, links, (0, total_turns),
              f"{args.episode} dialogue causal graph  "
              f"({len(turns)} events, {len(links)} filtered links, "
              f"{g['metadata'].get('components', '?')} components)")

    # Zoom region with annotation box on top panel
    zx, zy = args.zoom_start, args.zoom_end
    ax_full.add_patch(plt.Rectangle(
        (zx, -0.04), zy - zx, 1.08,
        facecolor="#fff7d0", edgecolor="#b88400", linewidth=1.0,
        alpha=0.35, zorder=1))
    ax_full.annotate(
        f"zoom → T{zx}-T{zy}", xy=((zx + zy) / 2, 1.03),
        ha="center", va="bottom", fontsize=8, color="#846100")

    # Zoom panel
    draw_arcs(ax_zoom, turns, links, (zx, zy),
              f"Zoom: turns {zx}-{zy}  "
              f"(most arcs span 1-3 turns, the speech-act kind)")

    # Legend
    handles = [
        mpatches.Patch(facecolor="#2a7a20", edgecolor="#2a7a20",
                       label="1-3 turns (local speech act)"),
        mpatches.Patch(facecolor="#c6a21a", edgecolor="#c6a21a",
                       label="4-10 turns (short scene)"),
        mpatches.Patch(facecolor="#d06620", edgecolor="#d06620",
                       label="11-50 turns (cross-exchange)"),
        mpatches.Patch(facecolor="#a52525", edgecolor="#a52525",
                       label=">50 turns (long-range bridge)"),
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.015), ncol=4,
               fontsize=9, frameon=False)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"arc_diagram_{args.episode}.{ext}")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
