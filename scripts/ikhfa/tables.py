"""Per-clip tables for the classifiers: acoustic measures and layer outputs averaged over the vowel and the nasal.

    python tables.py FEAT WAVLM_OUT OUT development|sealed bench|all

Writes OUT/<which>_<scope>.npz: clip, speaker, person (speaker ids that share recordings are one person,
see dupes.py), kind, annotated, female, qdat_wrong, share, bounds,
measures [clips, measures] with measure_names, and for each of "muaalem", "muaalem_top", "wavlm"
an array [clips, layers, 4 x 1024] (means over the vowel, over the nasal, over the doubled noon of
«إِنَّكَ», the same reader's own clear noon with ghunnah, and over 60 ms either side of the nasal's start).
The sealed speakers are read only when asked for by name (after the systems are frozen).
"""
import sys
from pathlib import Path
import numpy as np

import lib
from measures import measure


def pool(frames, t0, shift, a, b):
    """Mean of the frames whose centres fall in [a, b); the nearest frame if none does."""
    t = t0 + (np.arange(frames.shape[0]) + 0.5) * shift
    m = (t >= a) & (t < b)
    if not m.any():
        m = np.zeros(len(t), bool); m[int(np.argmin(np.abs(t - (a + b) / 2)))] = True
    return frames[m].astype(np.float32).mean(0)


def main(feat, wavlm, out, which, scope):
    rows = lib.clips(feat, which, bench_only=(scope == "bench"))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    M, E, keep, names = [], {"muaalem": [], "muaalem_top": [], "wavlm": []}, [], None
    for n, r in enumerate(rows):
        d = np.load(r["path"])
        v0, n0, n1, t1 = lib.bounds(d)
        w0 = float(d["w0"])
        sub = "certified" if r["kind"] == "certified" else "qdat"
        wl = Path(wavlm) / sub / f"{r['clip']}.npy"
        if not wl.exists():
            print("no WavLM output:", r["clip"]); continue
        r0, r1 = lib.ref_bounds(d)
        has_ref = np.isfinite(r0) and r0 >= 0
        m = measure(d["wav"], v0, n0, n1, t1, 5500.0 if r["female"] else 5000.0, r0 if has_ref else None, r1)
        spans = [(v0, n0), (n0, n1), (r0, r1) if has_ref else (n0, n1),     # no doubled noon found: difference is zero
                 (n0 - 0.06, n0 + 0.06)]                                      # the change from vowel to nasal
        names = names or list(m)
        M.append([m[k] for k in names])
        h = d["hidden"]
        E["muaalem"].append(np.concatenate([pool(h, float(d["hidden_t0"]), float(d["hidden_shift"]), w0 + a, w0 + b)
                                            for a, b in spans], -1))
        tp = d["top"][:, None, :]
        E["muaalem_top"].append(np.concatenate([pool(tp, float(d["top_t0"]), float(d["top_shift"]), w0 + a, w0 + b)
                                                for a, b in spans], -1))
        w = np.load(wl)
        E["wavlm"].append(np.concatenate([pool(w, 0.0, 0.02, a, b) for a, b in spans], -1))
        keep.append(dict(r, share=float(d["share"]), bounds=(v0, n0, n1, t1), has_ref=bool(has_ref)))
        if n % 100 == 0:
            print(n, len(rows), flush=True)
    np.savez_compressed(out / f"{which}_{scope}.npz",
                        clip=np.array([k["clip"] for k in keep]), speaker=np.array([k["speaker"] for k in keep]),
                        person=np.array([k["person"] for k in keep]),
                        kind=np.array([k["kind"] for k in keep]), annotated=np.array([k["annotated"] for k in keep]),
                        female=np.array([k["female"] for k in keep]),
                        qdat_wrong=np.array([-1 if k["qdat_wrong"] is None else int(k["qdat_wrong"]) for k in keep]),
                        share=np.array([k["share"] for k in keep]), has_ref=np.array([k["has_ref"] for k in keep]), bounds=np.array([k["bounds"] for k in keep]),
                        measures=np.array(M, dtype=np.float32), measure_names=np.array(names),
                        **{k: np.stack(v).astype(np.float32) for k, v in E.items()})
    print(len(keep), "clips ->", out / f"{which}_{scope}.npz")


if __name__ == "__main__":
    main(*sys.argv[1:6])
