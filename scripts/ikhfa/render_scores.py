"""Scores of the frozen system M on the sealed speakers, one dot per reading, with the limits.

    python render_scores.py RESULTS_DIR [OUT.png]     reads sealed_scores.csv and frozen.json (next to this file)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def main(results, out=None):
    results = Path(results)
    rows = list(csv.DictReader(open(results / "sealed_scores.csv")))
    fj = json.loads((HERE / "frozen.json").read_text())
    m = fj["systems"][fj["config"]["t2_system"]]
    groups = [("Certified readings", lambda r: r["kind"] == "certified", BLUE),
              ("Learners, hidden noon", lambda r: r["kind"] == "hidden", BLUE),
              ("Learners, held clear noon", lambda r: r["kind"] == "held_clear", ORANGE),
              ("Learners, short clear noon", lambda r: r["kind"] == "short_clear", ORANGE)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.86, bottom=0.25)
    rng = np.random.default_rng(0)
    for i, (name, pick, col) in enumerate(groups):
        v = np.array([float(r["score_M"]) for r in rows if pick(r)])
        ax.scatter(v, i + rng.uniform(-0.16, 0.16, len(v)), s=42, color=col, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g[0]} ({sum(g[1](r) for r in rows)})" for g in groups])
    ax.set_ylim(len(groups) - 0.45, -1.05)
    lines = [(m["limit"], "flag limit\nset beforehand"), (m["highest_safe_development"], "highest correct reading,\ndevelopment speakers")]
    for x, label in lines:
        ax.axvline(x, color=INK2, lw=1, zorder=2)
        ax.text(x - 0.04, -0.52, label, ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.set_xlim(-2.1, 2.8)
    ax.set_xlabel("score of the frozen classifier on layer 4 of the muaalem encoder (higher: more like a held clear noon)")
    ax.grid(True, axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=BLUE, mec="white", label="hidden noon (certified, or heard as hidden)"),
               plt.Line2D([], [], marker="o", ls="", ms=7, color=ORANGE, mec="white", label="heard as a clear noon")]
    fig.legend(handles=handles, loc="lower left", frameon=False, fontsize=9, ncol=2, bbox_to_anchor=(0.26, 0.0))
    fig.text(0.02, 0.94, "Sealed speakers: the difference is there, but no held clear noon passes the limit", fontsize=11, color=INK)
    out = Path(out) if out else results / "scores.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
