"""One picture of three hand-marked development clips: a held clear noon, a hidden noon and a certified
reading, each from the doubled noon of the word before to the end of «أَنتَ», with the hand marks drawn.

    python render_examples.py FEATURES_DIR OUT.png [mark names: held hidden certified]
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).parent
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
TITLES = {"held_clear": "Learner, clear noon held as long as an ikhfa (second annotator wrote the noon as ن, repeated)",
          "hidden": "Learner, hidden noon (second annotator wrote ں)",
          "certified": "Certified reciter"}


def main(feat, out, names=("m44", "m13", "m06")):
    key = json.loads((HERE / "marks" / "marks_key.json").read_text())
    marks = {r["name"]: r for r in csv.DictReader(open(HERE / "marks" / "marks.csv"))}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 3.3 * len(names)))
    for ax, name, letter in zip(axes, names, "ABC"):
        k, m = key[name], marks[name]
        d = np.load(Path(feat) / k["file"])
        wav, sr = d["wav"], 16000
        v0, n0, n1, t1 = (float(m[c]) for c in ("v0", "n0", "n1", "t1"))
        r0, r1 = (float(x) - float(d["w0"]) for x in d["ref_seg"])
        end = min(len(wav) / sr, t1 + 0.25)
        pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
        n = int(0.005 * sr)
        f, tt, S = signal.spectrogram(pre, sr, window="hann", nperseg=n, noverlap=n - int(0.002 * sr), nfft=1024)
        S = 10 * np.log10(S + 1e-12)
        keep = (tt <= end)
        ax.pcolormesh(tt[keep], f[f <= 5000] / 1000, S[f <= 5000][:, keep], cmap="gray_r", vmin=S.max() - 60, vmax=S.max(),
                      shading="auto", rasterized=True)
        for x in (v0, n0, n1, t1):
            ax.axvline(x, color=ORANGE, lw=1.5)
        for x in (r0, r1):
            ax.axvline(x, color=BLUE, lw=1.5)
        top = 5.0
        for a, b, lab in ((r0, r1, "the reader's own doubled noon\n(word before; module's boundaries)"), (v0, n0, "vowel"),
                          (n0, n1, "nasal of anta (hand-marked)"), (n1, t1, "t")):
            ax.text((a + b) / 2, top * 1.02, lab, ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xlim(0, end); ax.set_ylim(0, top)
        ax.set_ylabel("kHz"); ax.set_yticks([0, 1, 2, 3, 4, 5])
        ax.set_title(f"{letter}. {TITLES[k['kind']]}", loc="left", fontsize=10, color=INK, pad=30)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(out, [(n, key[n]["kind"], key[n]["speaker"]) for n in names])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *([tuple(sys.argv[3:6])] if len(sys.argv) > 5 else []))
