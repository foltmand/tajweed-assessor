"""Spectrograms of the word for marking by eye: 60 development clips, names hidden.

Draws 20 held-clear, 20 hidden and 20 certified development clips by seed 20261217, shuffles them,
and writes for each a picture (waveform, wide-band spectrogram 0-5 kHz with a 10 ms grid, narrow
band 0-1.5 kHz) under OUT/pics/m01.png ... and the key OUT/marks_key.json.  The module's alignment
is shown only as small letters above the waveform, to tell which sound is which; the marks are made
on the spectrogram.  The picture starts at the doubled noon of «إِنَّكَ».  Time zero is the start of the
saved word audio.

    python render_marks.py FEATURES_DIR OUT
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

SEED = 20261217
HERE = Path(__file__).parent


def picture(wav, path, title, guide=(), sr=16000):
    t = np.arange(len(wav)) / sr
    fig, ax = plt.subplots(3, 1, figsize=(20, 9), sharex=True, gridspec_kw=dict(height_ratios=[1, 3, 2]))
    ax[0].plot(t, wav, lw=0.4, color="k"); ax[0].set_ylabel("wave")
    pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
    for a, (win, fmax, src) in zip(ax[1:], ((0.005, 5000, pre), (0.030, 1500, wav))):
        n = int(win * sr)
        f, tt, S = signal.spectrogram(src, sr, window="hann", nperseg=n, noverlap=n - int(0.002 * sr), nfft=1024)
        S = 10 * np.log10(S + 1e-12)
        a.pcolormesh(tt, f[f <= fmax], S[f <= fmax], cmap="gray_r", vmin=S.max() - 60, vmax=S.max(), shading="auto")
        a.set_ylabel(f"Hz (window {int(win * 1000)} ms)")
    for a in ax:
        a.set_xticks(np.arange(0, t[-1], 0.05)); a.set_xticks(np.arange(0, t[-1], 0.01), minor=True)
        a.grid(True, which="major", axis="x", color="tab:blue", lw=0.5, alpha=0.6)
        a.grid(True, which="minor", axis="x", color="tab:blue", lw=0.2, alpha=0.3)
    ax[2].set_xticklabels([f"{x:.2f}" for x in ax[2].get_xticks()], rotation=90, fontsize=7)
    for lab, a, b in guide:
        ax[0].text((a + b) / 2, ax[0].get_ylim()[1], lab, ha="center", va="bottom", fontsize=8, color="tab:red")
    ax[0].set_title(title, loc="left"); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main(feat, out):
    feat, out = Path(feat), Path(out)
    split = json.loads((HERE / "split.json").read_text())
    dev = split["development"]
    rng = np.random.default_rng(SEED)
    chosen = []
    for kind in ("held_clear", "hidden"):
        have = [s for s in sorted(dev[kind]) if (feat / "qdat" / f"{split['bench_clip'][s]}.npz").exists()]
        for s in rng.choice(have, 20, replace=False):
            chosen.append(dict(kind=kind, speaker=str(s), file=f"qdat/{split['bench_clip'][s]}.npz"))
    cert = [("certified_everyayah", r) for r in sorted(dev["certified_everyayah"])] + \
           [("certified_mp3quran", r) for r in sorted(dev["certified_mp3quran"])]
    cert = [(g, r) for g, r in cert if (feat / "certified" / f"{r}.npz").exists()]
    for i in rng.choice(len(cert), 20, replace=False):
        chosen.append(dict(kind="certified", speaker=cert[i][1], file=f"certified/{cert[i][1]}.npz"))
    order = rng.permutation(len(chosen))
    (out / "pics").mkdir(parents=True, exist_ok=True)
    key = {}
    for n, i in enumerate(order, 1):
        c = chosen[i]
        d = np.load(feat / c["file"])
        name = f"m{n:02d}"
        w0 = float(d["w0"])
        guide = [(str(l), a - w0, b - w0) for l, (a, b) in zip(d["all_labels"], d["all_segs"]) if b > w0 and a < w0 + len(d["wav"]) / 16000]
        picture(d["wav"], out / "pics" / f"{name}.png", name, guide)
        key[name] = c
    (out / "marks_key.json").write_text(json.dumps(key, indent=1))
    print(len(key), "pictures")


if __name__ == "__main__":
    main(*sys.argv[1:3])
