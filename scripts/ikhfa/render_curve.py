"""The whole curve on the sealed speakers: held clear noons found against correct readings flagged.

    python render_curve.py OUT_DIR [TITLE]      reads OUT_DIR/curve_held_clear.csv and sealed.json, writes OUT_DIR/curve.png

One axis, two lines: the share of certified readings above each limit, and the share of learner clips with
a hidden noon above it.  The point reached by the limit that was set beforehand is marked.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"          # the first two slots of the default palette (validated as a pair)


def main(out, title="Held clear noons found against correct readings flagged (sealed speakers)"):
    out = Path(out)
    rows = list(csv.DictReader(open(out / "curve_held_clear.csv")))
    res = json.loads((out / "sealed.json").read_text())
    n = res["clips"]
    y = [100 * float(r["found_share"]) for r in rows]
    xc = [100 * int(r["certified"]) / n["certified"] for r in rows]
    xh = [100 * int(r["hidden"]) / n["hidden"] for r in rows]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(xc, y, color=BLUE, lw=2, drawstyle="steps-post", solid_joinstyle="round", solid_capstyle="round",
            label=f"certified readings ({n['certified']})")
    ax.plot(xh, y, color=ORANGE, lw=2, drawstyle="steps-post", solid_joinstyle="round", solid_capstyle="round",
            label=f"learner clips heard as a hidden noon ({n['hidden']})")
    t2 = res["T2"]
    px, py = 100 * t2["certified_flagged"]["share"], 100 * t2["held_found"]["share"]
    ax.plot([px], [py], "o", ms=9, color=INK, mec="white", mew=2, zorder=5, clip_on=False)
    ax.annotate(f"limit set beforehand:\n{t2['held_found']['n']} of {t2['held_found']['of']} found, "
                f"{t2['certified_flagged']['n']} certified and {t2['hidden_flagged']['n']} hidden flagged",
                (px, py), xytext=(12, 14), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(-1.5, 100); ax.set_ylim(-2, 102)
    ax.set_xlabel("correct readings above the limit, %")
    ax.set_ylabel(f"held clear noons above the limit, % of {n['held_clear']}")
    ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9, title="Each limit, read against", title_fontsize=9, alignment="left")
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=200)
    print(out / "curve.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
