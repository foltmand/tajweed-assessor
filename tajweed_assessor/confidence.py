"""Calibrated confidence of a finding.

Every finding carries two numbers with different meanings.

``p_reciters`` (norms.py)
    The share of certified-reciter values that are at least as extreme as the
    measured one.  It exists for every rule that has a pool, and answers "how
    unusual would this be for a certified reciter?".  A flag always has the
    smallest possible value (it lies beyond every reciter).  Its calibration is
    checked on reciters who were not used for the pools: the share of their
    values with ``p_reciters <= a`` should be about ``a``.

``confidence`` (this module)
    The probability that a teacher marks the instance wrong, for the rules that
    have teacher-labelled learner recordings.  Today that is QDAT's three rules
    (the separated madd, the ghunnah of the doubled noon, ikhfa), on the short
    side only, because QDAT's labels are about under-holding.  It is a monotone
    function of the measured length's z in the reciters' pool, fitted separately
    for findings that the phonemes detector also reports ("both") and findings
    it does not ("acoustic"), by isotonic regression on QDAT.  The numbers
    describe learners like QDAT's (adult learners, about four errors in ten on
    these rules): with far fewer errors in the population the same measurement
    means a lower probability.

For any other rule or direction there are no labelled errors to calibrate
against and ``confidence`` is ``None``; ``p_reciters`` is all that can be said.

``validation/qdat.py`` builds the rows the curves are fitted on
(``tier_table``) and prints the reliability table from QDAT speakers left out
of the fit (``reliability_report``); ``tajweed zero-flags --qdat`` stores the
curves with the norms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# rule -> the side that the labels are about
LABELLED: Dict[str, str] = {"madd_munfasil": "low", "ghunnah_mushaddadah": "low", "noon_ikhfa": "low"}
LOW_FAILURES = {"too_short", "too_short_severe", "not_geminated"}
MIN_BIN = 40          # values per bin before the monotone fit
MIN_STRATUM = 60      # a stratum ("both" / "acoustic") with fewer values uses the rule's pooled curve
P_FLOOR = 0.01        # a probability is never reported as 0 or 1


def side_of(failure: str) -> str:
    return "low" if failure in LOW_FAILURES else "high"


def _pav_decreasing(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators for a non-increasing sequence."""
    blocks = [[float(a), float(b), 1] for a, b in zip(p, w)]      # mean, weight, length
    out: List[List[float]] = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] < out[-1][0]:           # violation: must not rise
            m2, w2, n2 = out.pop()
            m1, w1, n1 = out.pop()
            out.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(int(n), m) for m, _, n in out])


@dataclass
class Curve:
    """P(error) as a piecewise-linear, non-increasing function of z."""
    z: List[float]
    p: List[float]
    n: int = 0

    def __call__(self, z: float) -> float:
        return float(np.clip(np.interp(z, self.z, self.p), P_FLOOR, 1.0 - P_FLOOR))


def fit_curve(z: Sequence[float], err: Sequence[bool], min_bin: int = MIN_BIN) -> Optional[Curve]:
    """Bin the values (equal counts), take each bin's smoothed error rate, make it monotone."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(err, dtype=float)
    ok = np.isfinite(z)
    z, y = z[ok], y[ok]
    if len(z) < min_bin:
        return None
    order = np.argsort(z)
    z, y = z[order], y[order]
    nb = max(1, len(z) // min_bin)
    idx = np.array_split(np.arange(len(z)), nb)
    zc = np.array([z[i].mean() for i in idx])
    w = np.array([len(i) for i in idx], dtype=float)
    p = np.array([(y[i].sum() + 0.5) / (len(i) + 1.0) for i in idx])
    p = _pav_decreasing(p, w)
    return Curve([float(a) for a in zc], [float(a) for a in p], int(len(z)))


@dataclass
class ErrorModel:
    curves: Dict[str, Curve] = field(default_factory=dict)      # "rule|side|both" / "|acoustic" / "|any"
    meta: Dict = field(default_factory=dict)

    def p_error(self, rule_id: str, failure_or_side: str, z: Optional[float], both: bool = False) -> Optional[float]:
        side = failure_or_side if failure_or_side in ("low", "high") else side_of(failure_or_side)
        if z is None or not np.isfinite(z) or LABELLED.get(rule_id) != side:
            return None
        c = self.curves.get(f"{rule_id}|{side}|{'both' if both else 'acoustic'}") or self.curves.get(f"{rule_id}|{side}|any")
        return None if c is None else c(z)

    def to_dict(self) -> Dict:
        return {"meta": self.meta, "curves": {k: {"z": [round(a, 4) for a in c.z], "p": [round(a, 4) for a in c.p], "n": c.n}
                                              for k, c in sorted(self.curves.items())}}

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> Optional["ErrorModel"]:
        if not d:
            return None
        return cls({k: Curve(v["z"], v["p"], v.get("n", 0)) for k, v in d.get("curves", {}).items()}, d.get("meta", {}))


Row = Dict[str, object]     # rule, z, both (bool), err (bool), speaker


def fit_model(rows: Iterable[Row], meta: Optional[Dict] = None) -> ErrorModel:
    rows = [r for r in rows if r.get("z") is not None and np.isfinite(r["z"]) and r["rule"] in LABELLED]
    m = ErrorModel({}, dict(meta or {}))
    for rule, side in LABELLED.items():
        R = [r for r in rows if r["rule"] == rule]
        c = fit_curve([r["z"] for r in R], [r["err"] for r in R])
        if c is None:
            continue
        m.curves[f"{rule}|{side}|any"] = c
        for name, sel in (("both", True), ("acoustic", False)):
            S = [r for r in R if bool(r["both"]) == sel]
            if len(S) >= MIN_STRATUM:
                cs = fit_curve([r["z"] for r in S], [r["err"] for r in S])
                if cs is not None:
                    m.curves[f"{rule}|{side}|{name}"] = cs
    return m


def predict(model: ErrorModel, rows: Sequence[Row]) -> np.ndarray:
    return np.array([np.nan if (p := model.p_error(r["rule"], LABELLED.get(r["rule"], "low"), r.get("z"), bool(r["both"]))) is None
                     else p for r in rows], dtype=float)


def cross_validate(rows: Sequence[Row], folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold predictions with whole speakers held out."""
    speakers = sorted({str(r["speaker"]) for r in rows})
    rng = np.random.default_rng(seed)
    fold = {s: int(k) for s, k in zip(speakers, rng.permutation(len(speakers)) % folds)}
    pred = np.full(len(rows), np.nan)
    for k in range(folds):
        model = fit_model([r for r in rows if fold[str(r["speaker"])] != k])
        test = [i for i, r in enumerate(rows) if fold[str(r["speaker"])] == k]
        if test:
            pred[test] = predict(model, [rows[i] for i in test])
    return pred


def reliability(pred: Sequence[float], err: Sequence[bool],
                edges: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0001)):
    """Rows of (low, high, n, mean predicted, observed error rate), the Brier score and the
    expected calibration error (count-weighted mean gap)."""
    p = np.asarray(pred, dtype=float)
    y = np.asarray(err, dtype=float)
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi)
        if sel.any():
            table.append((float(lo), float(min(hi, 1.0)), int(sel.sum()), float(p[sel].mean()), float(y[sel].mean())))
    n = max(1, len(p))
    brier = float(np.mean((p - y) ** 2)) if len(p) else float("nan")
    ece = float(sum(t[2] * abs(t[3] - t[4]) for t in table) / n)
    return table, brier, ece
