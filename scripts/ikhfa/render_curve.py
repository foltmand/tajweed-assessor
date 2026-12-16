"""The whole curve on the sealed speakers: errors found against correct readings flagged, for every limit
of the frozen score M.

    python render_curve.py RESULTS_DIR [OUT.png]     reads curve_missed_errors.csv and sealed.json

"Errors" are the QDAT ikhfa errors the module says nothing about (every clip of the sealed speakers).
One axis, two lines: the same errors read against the certified readings above each limit, and against
the clips QDAT calls correct of the speakers heard as hidden.  The limit set beforehand and the two
note levels are marked.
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


def main(results, out=None):
    results = Path(results)
    rows = list(csv.DictReader(open(results / "curve_missed_errors.csv")))
    res = json.loads((results / "sealed.json").read_text())
    c = res["curve_missed_errors"]
    n_err, n_cert, n_ok = c["missed_errors"], c["certified"], c["correct_clips_of_hidden_speakers"]
    y = [100 * int(r["missed_errors_found"]) / n_err for r in rows]
    xc = [100 * int(r["certified_flagged"]) / n_cert for r in rows]
    xh = [100 * int(r["correct_clips_of_hidden_speakers_flagged"]) / n_ok for r in rows]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    kw = dict(lw=2, drawstyle="steps-post", solid_joinstyle="round", solid_capstyle="round")
    ax.plot(xc, y, color=BLUE, label=f"certified readings ({n_cert})", **kw)
    ax.plot(xh, y, color=ORANGE, label=f"learners' clips that QDAT calls correct,\nspeakers heard as hidden ({n_ok})", **kw)
    marks = [("limit set beforehand", c["at_the_limit"], (14, 16))]
    marks += [(f"note level {q[1:]}", c["at_note_levels"][q], off) for q, off in (("p97.5", (14, -6)), ("p90", (14, -8)))]
    for name, d, off in marks:
        px, py = 100 * d["correct_clips_of_hidden_speakers_flagged"] / n_ok, 100 * d["missed_errors_found"] / n_err
        ax.plot([px], [py], "o", ms=9, color=INK, mec="white", mew=2, zorder=5, clip_on=False)
        ax.annotate(f"{name}: {d['missed_errors_found']} of {n_err} errors,\n{d['correct_clips_of_hidden_speakers_flagged']} of {n_ok} correct clips, "
                    f"{d['certified_flagged']} certified", (px, py), xytext=off, textcoords="offset points", fontsize=9, color=INK,
                    va="top" if off[1] < 0 else "bottom")
    ax.set_xlim(-1.5, 100); ax.set_ylim(-2, 104)
    ax.set_xlabel("correct readings above the limit, %")
    ax.set_ylabel(f"errors above the limit, % of {n_err}")
    ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9, title="Each limit, read against", title_fontsize=9, alignment="left")
    ax.set_title("Errors the module misses that a limit on the score would find,\nagainst correct readings it would flag (sealed speakers)",
                 loc="left", fontsize=11, color=INK, pad=12)
    fig.tight_layout()
    out = Path(out) if out else results / "curve.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
