"""Move forced-alignment boundaries to where the sound actually changes.

A CTC model says *which* phone is being read, in frames of 40 ms, and its
tokens come as narrow spikes: the boundary between two phones is known only to
the nearest frame, and the spike of a nasal or of a held vowel is often late.
Durations are what madd, ghunnah and gemination are judged on, so every
boundary is corrected against the audio:

1. the *change curve* of the recording is computed once: at every 5 ms, how
   much the mean log-mel spectrum of the 20 ms (and 40 ms) before differs from
   the 20 ms (40 ms) after.  Phone boundaries are local maxima of this curve
   (acoustic landmarks);
2. each CTC boundary is shifted by the bias of its class pair (vowel to nasal,
   stop to vowel, ...) and then moved to the strongest landmark near it, where
   "near" and the bias are fitted on a hand-marked gold set
   (:func:`fit`, ``validation/boundaries.py``).

The correction never reorders phones and never makes a segment shorter than
``MIN_DUR``.

Before that, :func:`reclaim_tails` repairs a fault no small shift can: when a
vowel is held (a madd before a hamza is the usual case), the model emits the
next consonant's token long before the consonant is said, so the tail of the
vowel, up to a second of it, would be counted as the consonant.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HOP = 0.005          # seconds between points of the change curve
MIN_DUR = 0.015      # a refined segment is never shorter than this

NASALS = {"m", "n", "ŋ"}
LIQUIDS = {"l", "r"}
GLIDES = {"w", "j"}
STOPS = {"ʔ", "b", "t", "d", "k", "q", "tˤ", "dˤ", "ʒ"}     # ʒ: jim, an affricate with a closure


def phone_class(sym: str, kind: str = "C") -> str:
    """V vowel, N nasal, L liquid, G glide, S stop/affricate, F fricative."""
    if kind == "V":
        return "V"
    if sym in NASALS:
        return "N"
    if sym in LIQUIDS:
        return "L"
    if sym in GLIDES:
        return "G"
    if sym in STOPS:
        return "S"
    return "F"


def logmel(y: np.ndarray, sr: int = 16000, n_mels: int = 40) -> np.ndarray:
    import librosa
    S = librosa.feature.melspectrogram(y=np.asarray(y, dtype=np.float32), sr=sr, n_fft=int(0.025 * sr),
                                       hop_length=int(HOP * sr), n_mels=n_mels, fmax=min(8000, sr // 2))
    return np.log(S + 1e-8).T


def _change(L: np.ndarray, w: int) -> np.ndarray:
    """|mean of the w frames before t - mean of the w frames from t|; index t is time (t - 0.5) * HOP."""
    T = len(L)
    d = np.zeros(T)
    if T < 2 * w + 1:
        return d
    c = np.vstack([np.zeros((1, L.shape[1])), np.cumsum(L, 0)])
    t = np.arange(w, T - w + 1)
    before = (c[t] - c[t - w]) / w
    after = (c[t + w] - c[t]) / w
    d[t] = np.linalg.norm(before - after, axis=1)
    return d


def change_curve(y: np.ndarray, sr: int = 16000, L: Optional[np.ndarray] = None) -> np.ndarray:
    """Spectral change every ``HOP`` seconds (the larger of the 20 ms and 40 ms scales)."""
    L = logmel(y, sr) if L is None else L
    return np.maximum(_change(L, 4), 0.85 * _change(L, 8))


def curve_time(i) -> float:
    return (i - 0.5) * HOP


def landmarks(curve: np.ndarray, min_gap: float = 0.025) -> Tuple[np.ndarray, np.ndarray]:
    """Times and prominences of the local maxima of the change curve."""
    from scipy.signal import find_peaks
    pk, pr = find_peaks(curve, distance=max(1, int(round(min_gap / HOP))), prominence=0.0)
    return curve_time(pk), pr["prominences"]


@dataclass
class PairParams:
    bias: float = 0.0        # seconds added to the CTC boundary before the search (gold - CTC, median)
    before: float = 0.05     # search this far before the shifted boundary ...
    after: float = 0.05      # ... and this far after it
    sigma: float = 0.035     # landmarks are weighted by a Gaussian of this width around the shifted boundary
    snap: bool = True        # False: only the bias is applied (landmarks do not help this class pair)


DEFAULT_PARAMS: Dict[str, PairParams] = {"default": PairParams()}


def params_from_json(d: Optional[Dict]) -> Dict[str, PairParams]:
    if not d:
        return dict(DEFAULT_PARAMS)
    return {k: PairParams(**v) for k, v in d.items()}


def refine_boundary(curve: np.ndarray, t: float, lo: float, hi: float, p: PairParams) -> float:
    """The corrected time of one boundary; ``lo``/``hi`` are the limits its neighbours allow."""
    t0 = min(max(t + p.bias, lo), hi)
    if not p.snap:
        return t0
    a = max(lo, t0 - p.before)
    b = min(hi, t0 + p.after)
    i0 = max(0, int(np.ceil(a / HOP + 0.5)))
    i1 = min(len(curve) - 1, int(np.floor(b / HOP + 0.5)))
    if i1 <= i0:
        return t0
    idx = np.arange(i0, i1 + 1)
    tt = curve_time(idx)
    score = curve[idx] * np.exp(-0.5 * ((tt - t0) / p.sigma) ** 2)
    # a landmark is a local maximum of the curve; the window edge is not one
    c = curve[idx]
    peak = np.ones(len(idx), dtype=bool)
    peak[1:] &= c[1:] >= c[:-1]
    peak[:-1] &= c[:-1] >= c[1:]
    if i0 > 0:
        peak[0] &= curve[i0] >= curve[i0 - 1]
    if i1 + 1 < len(curve):
        peak[-1] &= curve[i1] >= curve[i1 + 1]
    if not peak.any():
        return t0
    k = int(np.argmax(np.where(peak, score, -1.0)))
    return float(tt[k])


# ------------------------------------------------------------------ held vowels
TAIL_SUSPECT = {"ʔ": 0.20}     # a single consonant after a vowel that is longer than this is suspect
TAIL_SUSPECT_DEFAULT = 0.30
TAIL_KEEP = 0.08               # left to the consonant when the whole stretch sounds like the vowel
TAIL_LEVEL = 8.0               # dB below the vowel's own level: no longer the vowel
_LN_DB = np.log(10.0) / 10.0


def _envelope(L: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(spectral shape, level) per frame: the log-mel spectrum with its mean removed and
    smoothed over 3 bands (so that moving harmonics matter less), and that mean."""
    level = L.mean(axis=1)
    E = L - level[:, None]
    E = (np.pad(E, ((0, 0), (1, 1)), mode="edge")[:, :-2] + E + np.pad(E, ((0, 0), (1, 1)), mode="edge")[:, 2:]) / 3
    return E, level


def reclaim_tails(y: np.ndarray, sr: int, segs: List, kinds: Sequence[str], syms: Sequence[str],
                  held: Sequence[bool], L: Optional[np.ndarray] = None) -> set:
    """Give a held vowel back the part of it that was aligned to the next consonant.

    ``held``: consonants that are themselves held (doubled, ikhfa, ghunnah); they are left alone.
    For every vowel followed, without a pause, by a single consonant that is implausibly long
    (``TAIL_SUSPECT``):

    * a hamza has no sound of its own, so whatever still sounds at the vowel's level is the
      vowel.  If at least four fifths of the stretch does, the hamza is the dip in level in
      its last 200 ms (or its last ``TAIL_KEEP`` when there is no dip);
    * for any other consonant, frames at its start that keep the vowel's spectral shape and
      level belong to the vowel; the boundary moves to where that stops (two frames in three
      unlike the vowel over 30 ms), leaving the consonant at least ``TAIL_KEEP``.

    Returns the indices of the segments whose start was moved, so that the landmark
    correction snaps them without the CTC bias."""
    moved = set()
    if len(segs) < 2:
        return moved
    L = logmel(y, sr) if L is None else L
    E, level = _envelope(L)
    T = len(L)
    fr = lambda t: int(np.clip(round(t / HOP), 0, T - 1))
    for k in range(len(segs) - 1):
        a, b = segs[k], segs[k + 1]
        if kinds[k] != "V" or kinds[k + 1] != "C" or held[k + 1] or b.start - a.end > 0.03:
            continue
        if b.end - b.start <= TAIL_SUSPECT.get(syms[k + 1], TAIL_SUSPECT_DEFAULT):
            continue
        v0, v1 = fr(max(a.start, a.end - 0.30)), fr(a.end)
        c0, c1 = fr(b.start), fr(b.end - TAIL_KEEP)
        if v1 - v0 < 6 or c1 - c0 < 6:
            continue
        lev = float(np.median(level[v0:v1]))
        loud = level[c0:c1] >= lev - TAIL_LEVEL * _LN_DB
        if syms[k + 1] == "ʔ":
            if loud.mean() < 0.8:
                continue
            w0 = max(c0, fr(b.end - 0.20))
            w1 = fr(b.end)
            i = w0 + int(np.argmin(level[w0:w1])) if w1 > w0 else w1
            dip = (lev - float(level[i])) / _LN_DB
            t = (i * HOP - 0.03) if dip >= 3.0 else (b.end - TAIL_KEEP)
        else:
            tmpl = np.median(E[v0:v1], axis=0)
            dv = np.sqrt(np.mean((E[v0:v1] - tmpl) ** 2, axis=1))
            d0 = float(np.median(dv))
            s0 = 1.4826 * float(np.median(np.abs(dv - d0)))
            like = (np.sqrt(np.mean((E[c0:c1] - tmpl) ** 2, axis=1)) <= max(1.8 * d0, d0 + 3.0 * s0)) & loud
            cut = len(like)
            for i in range(len(like) - 5):
                if like[i:i + 6].sum() <= 2:
                    cut = i
                    break
            t = b.start + cut * HOP
        t = float(min(max(t, b.start), b.end - 0.03))
        if t - b.start >= 0.04:
            a.end = b.start = t
            moved.add(k + 1)
    return moved


def refine_segments(y: np.ndarray, sr: int, segs: List, classes: Sequence[str],
                    params: Optional[Dict[str, PairParams]] = None, curve: Optional[np.ndarray] = None,
                    gap: float = 0.03, acoustic: Sequence[int] = ()) -> List:
    """Correct every boundary of ``segs`` in place (they stay in order).

    ``classes``: the phone class of each segment (:func:`phone_class`).  Two segments further
    apart than ``gap`` have a silence between them: the end of the first is left to the
    energy-based rule of the aligner, the start of the second is treated as an onset ("#X").
    ``acoustic``: segments whose start was already placed on the audio (:func:`reclaim_tails`):
    they are only snapped to the nearest landmark within 30 ms, with no CTC bias.
    """
    if not segs:
        return segs
    params = params or DEFAULT_PARAMS
    curve = change_curve(y, sr) if curve is None else curve
    acoustic = set(acoustic)
    dflt = params.get("default", PairParams())
    dur = len(y) / sr

    def par(key):
        return params.get(key, dflt)

    # onset of the first segment
    first = segs[0]
    first.start = refine_boundary(curve, first.start, 0.0, max(0.0, first.end - MIN_DUR), par("#" + classes[0]))
    for k in range(len(segs) - 1):
        a, b = segs[k], segs[k + 1]
        lo = a.start + MIN_DUR
        hi = b.end - MIN_DUR
        if hi <= lo:
            continue
        if b.start - a.end > gap:                       # a silence between them
            b.start = refine_boundary(curve, b.start, max(lo, a.end), hi, par("#" + classes[k + 1]))
            continue
        if k + 1 in acoustic:
            t = refine_boundary(curve, b.start, lo, hi, PairParams(0.0, 0.03, 0.03, 0.02, True))
        else:
            t = refine_boundary(curve, b.start, lo, hi, par(classes[k] + classes[k + 1]))
        a.end = b.start = t
    last = segs[-1]
    last.end = min(max(last.end, last.start + MIN_DUR), dur)
    return segs


# ------------------------------------------------------------------ fitting on gold
def fit(items: Sequence[Tuple[np.ndarray, str, float, float, float, float]],
        min_n: int = 25) -> Dict[str, Dict]:
    """Fit :class:`PairParams` per class pair on gold boundaries.

    items: (curve, pair, ctc_time, gold_time, lo, hi) for every gold boundary.
    For each pair with at least ``min_n`` boundaries: bias = median(gold - ctc); the search
    window covers the 5th to 95th percentile of the remaining error; sigma is chosen on a small
    grid, and snapping is kept only if it lowers the median absolute error.  Pairs with fewer
    boundaries use the pooled "default".
    """
    by: Dict[str, list] = {}
    for it in items:
        by.setdefault(it[1], []).append(it)
        by.setdefault("default", []).append(it)

    def one(rows) -> Tuple[PairParams, float]:
        err = np.array([g - c for _, _, c, g, _, _ in rows])
        bias = float(np.median(err))
        rest = err - bias
        before = float(np.clip(-np.percentile(rest, 5), 0.02, 0.12))
        after = float(np.clip(np.percentile(rest, 95), 0.02, 0.12))
        best = (PairParams(bias, before, after, 0.035, False), float(np.median(np.abs(rest))))
        for sigma in (0.015, 0.025, 0.035, 0.05, 0.08):
            p = PairParams(bias, before, after, sigma, True)
            e = [abs(refine_boundary(cv, c, lo, hi, p) - g) for cv, _, c, g, lo, hi in rows]
            m = float(np.median(e))
            if m < best[1] - 1e-9:
                best = (p, m)
        return best

    out: Dict[str, Dict] = {}
    for pair, rows in by.items():
        if pair != "default" and len(rows) < min_n:
            continue
        p, _ = one(rows)
        out[pair] = dict(bias=round(p.bias, 4), before=round(p.before, 4), after=round(p.after, 4),
                         sigma=p.sigma, snap=p.snap)
    return out
