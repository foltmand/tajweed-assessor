"""Norms: what certified reciters actually do, pooled per rule.

Earlier rounds compared each rule instance with the handful of reference
reciters who read that same word (17 values at best).  A new certified reciter
falls outside the range of 17 others about one time in nine on every measure,
which is where most false flags came from.  Here every instance of a rule, in
every ayah read by the tuning reciters, goes into one pool per rule and
context (hundreds to thousands of values), and a value is judged against that
pool:

* **flag**   -- beyond anything a certified reciter produced, by a margin:
  below ``min - KAPPA * spread`` and below ``median - Z_FLAG * spread`` (or the
  mirror image on the high side).  Where the phonemes detector reports the
  same fault, half the margin is enough (``KAPPA_BOTH``), but only for the
  rules whose teacher-labelled learner recordings show that such an agreement
  is a real error (confidence.LABELLED; 95 to 99.7 % on QDAT);
* **unsure** -- in the outer 2.5 % of what certified reciters do, but not
  beyond it: a teacher should listen;
* **ok**     -- anything else.

Lengths are judged in log-seconds.  *Own-harakah scaling*: a reader's tempo is
their median short-vowel length ``U``.

* Sounds that follow the reading tempo (short vowels, the natural madd and its
  kin, doubled consonants, the plain noon and meem) are judged in the reader's
  own harakah: the length is divided by ``U / U0``.
* Held sounds (ghunnah, ikhfa, every long madd, anything held into a pause) are
  judged in plain seconds on the short side: certified reciters who read fast
  shorten them far less than their short vowels, and learners with quick short
  vowels and an unheld ghunnah would otherwise pass (docs/VALIDATION.md, round
  5, compares the normalisers on QDAT).  On the long side a slow reader gets
  room in proportion to their tempo.

The elasticity fitted on the reciters themselves is kept per pool (``b_fit``)
for the report.

The pools are aligner-specific (they contain its boundary behaviour), so the
table is stored next to the aligner it was fitted with
(``data/muaalem_norms.json`` for the Quran Muʿallim aligner) and rebuilt with
``validation/zero_flags.py``.  The same file carries the confidence curves of
:mod:`tajweed_assessor.confidence`, which are functions of the pool z.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Z_FLAG = 3.5          # tolerance bound, in robust one-sided standard deviations from the median
KAPPA = 1.5           # margin beyond the most extreme certified-reciter value, in the same units
KAPPA_BOTH = 0.75     # ... when the phonemes detector reports the same fault (labelled rules only; None: never)
UNSURE_Q = 2.5        # widest outer percentile of the reciters' pool that is reported as "unsure"
UNSURE_MIN = 0.1      # narrowest
UNSURE_BUDGET = 0.02  # "unsure" notes a certified reciter should get per recording, pool and side
MIN_N = 30            # a pool smaller than this (or with fewer than MIN_RECITERS) cannot flag
MIN_RECITERS = 5
TAIL = 40             # exact values kept at each end of a pool (for p-values in the tails)
UNIT_PRIOR = 4.0      # a recording's own tempo is shrunk towards U0 as if U0 were this many vowels

QGRID = (0.0, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5, 99.9, 100.0)

# rules with too few instances of their own share the pool of a family
FAMILY: Dict[str, str] = {
    "ghunnah_mushaddadah": "ghunnah2", "noon_ikhfa": "ghunnah2", "noon_idgham_ghunnah": "ghunnah2",
    "noon_iqlab": "ghunnah2", "meem_ikhfa_shafawi": "ghunnah2", "meem_idgham_mithlayn": "ghunnah2",
    "madd_tabii": "madd2", "madd_badal": "madd2", "madd_silah_sughra": "madd2", "madd_iwad": "madd2",
    "madd_silah_kubra": "madd_munfasil", "madd_muttasil_waqf": "madd_muttasil",
    "madd_lazim_kalimi": "madd6", "madd_lazim_harfi": "madd6", "madd_farq": "madd6", "madd_leen_lazim": "madd6",
    "madd_leen_arid": "madd_arid",
    "noon_izhar": "izhar", "noon_izhar_mutlaq": "izhar", "meem_izhar_shafawi": "izhar",
    "shaddah": "gemination", "lam_shamsiyya": "gemination", "idgham_mithlayn": "gemination",
    "idgham_mutajanisayn_mutaqaribayn": "gemination", "noon_idgham_no_ghunnah": "gemination",
    "qalqalah_kubra": "qalqalah", "qalqalah_sughra": "qalqalah",
    "tafkhim_itbaq": "tafkhim", "tafkhim_istila": "tafkhim",
}
# the goodness-of-pronunciation score is pooled over all consonants / all short vowels
GOP_FAMILY: Dict[str, str] = {"lam_shamsiyya": "makharij", "lam_qamariyya": "makharij",
                              "hamzat_wasl_ibtida": "short_vowel"}
# pools (rule or family) whose lengths follow the reading tempo: judged in the reader's own harakah
TEMPO_FOLLOWING = {"short_vowel", "madd2", "gemination"}
# lengths of these families do not depend on a following pause (one pool for both contexts)
CONTEXT_FREE = {"madd6"}


def family_of(measure: str, rule_id: str) -> Optional[str]:
    return (GOP_FAMILY if measure.startswith("gop") else FAMILY).get(rule_id)


def context(measure: str, rule_id: str, before_pause) -> str:
    """The pool context of a measured value: "pause" for a length in the last syllable before a
    pause, "" otherwise."""
    if measure != "seconds" or not before_pause or FAMILY.get(rule_id, rule_id) in CONTEXT_FREE:
        return ""
    return "pause"
# spread floors per measure, so that a very tight pool cannot make the test hypersensitive
SPREAD_FLOOR: Dict[str, float] = {"seconds": 0.12}
LOG_MEASURES = {"seconds"}        # judged on a log scale, with own-harakah scaling


def tempo_elasticity(name: str, ctx: str = "") -> float:
    """1 for sounds judged in the reader's own harakah, 0 for held sounds (plain seconds)."""
    if ctx == "pause":
        return 0.0
    return 1.0 if (name in TEMPO_FOLLOWING or FAMILY.get(name) in TEMPO_FOLLOWING) else 0.0


def group_key(measure: str, name: str, ctx: str = "") -> str:
    return f"{measure}|{name}|{ctx}"


@dataclass
class Verdict:
    status: str                 # "ok" | "unsure" | "flag" | "none" (no usable pool)
    side: str = ""              # "low" | "high"
    group: str = ""
    n: int = 0
    z: Optional[float] = None   # robust z of the value in the pool (one-sided spread)
    p: Optional[float] = None   # share of certified-reciter values at least as extreme (conformal)
    x: Optional[float] = None   # the value on the pool's scale
    median: Optional[float] = None
    lo_unsure: Optional[float] = None
    hi_unsure: Optional[float] = None
    lo_flag: Optional[float] = None
    hi_flag: Optional[float] = None
    excess: float = 0.0         # how far past the flag bound, in spreads (0 when not a flag)
    beyond: float = 0.0         # how far past the most extreme certified value, in spreads (0 when inside)
    can_flag: bool = False      # the pool is large enough to carry a flag
    loose: bool = False         # a flag given as unsure: it does not hold for every place its boundary can be


@dataclass
class Pool:
    n: int
    reciters: int
    q: List[float]              # percentiles on QGRID
    lo: List[float]             # the TAIL lowest values, ascending
    hi: List[float]             # the TAIL highest values, ascending
    b: float = 0.0              # own-harakah elasticity used for this pool
    b_fit: Optional[float] = None   # the fitted elasticity (kept for the report)
    rate: float = 0.0           # instances per recording (sets the width of the "unsure" band)

    def quantile(self, pct: float) -> float:
        return float(np.interp(pct, QGRID, self.q))

    @property
    def median(self) -> float:
        return self.quantile(50.0)

    def spreads(self, floor: float) -> Tuple[float, float]:
        m = self.median
        return (max((m - self.quantile(2.5)) / 1.96, floor), max((self.quantile(97.5) - m) / 1.96, floor))

    @property
    def unsure_pct(self) -> float:
        """Outer percentile reported as unsure: UNSURE_BUDGET notes per recording from this pool
        and side on certified reciters, within [UNSURE_MIN, UNSURE_Q]."""
        if self.rate <= 0:
            return UNSURE_Q
        return float(min(UNSURE_Q, max(UNSURE_MIN, 100.0 * UNSURE_BUDGET / self.rate)))

    def bounds(self, floor: float, z_flag: float = Z_FLAG, kappa: float = KAPPA):
        m = self.median
        s_lo, s_hi = self.spreads(floor)
        u = self.unsure_pct
        return dict(lo_flag=min(self.q[0] - kappa * s_lo, m - z_flag * s_lo), lo_unsure=self.quantile(u),
                    hi_unsure=self.quantile(100.0 - u), hi_flag=max(self.q[-1] + kappa * s_hi, m + z_flag * s_hi),
                    s_lo=s_lo, s_hi=s_hi, median=m)

    def p_low(self, x: float) -> float:
        """(1 + number of pool values <= x) / (n + 1)."""
        if self.lo and x <= self.lo[-1]:
            k = int(np.searchsorted(np.asarray(self.lo), x, side="right"))
        else:
            k = int(round(np.interp(x, self.q, QGRID) / 100.0 * self.n))
            k = max(k, len(self.lo))
        return (1 + k) / (self.n + 1)

    def p_high(self, x: float) -> float:
        if self.hi and x >= self.hi[0]:
            k = len(self.hi) - int(np.searchsorted(np.asarray(self.hi), x, side="left"))
        else:
            k = int(round((100.0 - np.interp(x, self.q, QGRID)) / 100.0 * self.n))
            k = max(k, len(self.hi))
        return (1 + k) / (self.n + 1)


def make_pool(values: Sequence[float], reciters: int, b: float = 0.0, b_fit: Optional[float] = None,
              rate: float = 0.0) -> Pool:
    v = np.sort(np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float))
    return Pool(int(len(v)), int(reciters), [float(x) for x in np.percentile(v, QGRID)],
                [float(x) for x in v[:TAIL]], [float(x) for x in v[-TAIL:]], float(b), b_fit, float(rate))


@dataclass
class Norms:
    pools: Dict[str, Pool] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)
    z_flag: float = Z_FLAG
    kappa: float = KAPPA
    confidence: Optional[object] = None      # confidence.ErrorModel, when one was fitted
    kappa_both: Optional[float] = KAPPA_BOTH

    def p_error(self, rule_id: str, failure: str, z: Optional[float], both: bool = False) -> Optional[float]:
        """Probability that a teacher marks this wrong (confidence.py); None where it is not calibrated."""
        return None if self.confidence is None else self.confidence.p_error(rule_id, failure, z, both)

    # ------------------------------------------------------------ tempo
    @property
    def u0(self) -> float:
        return float(self.meta.get("U0", 0.145))

    def unit(self, unit: Optional[float], n: float = 0.0) -> float:
        """The reader's seconds per short vowel, shrunk towards the reciters' median ``U0``
        (a short recording has few short vowels) and kept within what reciters do."""
        u0 = self.u0
        if unit is None or not np.isfinite(unit) or unit <= 0:
            return u0
        w = n / (n + UNIT_PRIOR) if n > 0 else 0.0
        u = math.exp(w * math.log(unit) + (1 - w) * math.log(u0))
        lo, hi = self.meta.get("U_range", (0.6 * u0, 1.8 * u0))
        return float(min(max(u, lo), hi))

    def scale(self, measure: str, value: float, pool: Pool, unit: float) -> float:
        if measure in LOG_MEASURES:
            return math.log(max(value, 1e-3)) - pool.b * math.log(unit / self.u0)
        return float(value)

    def unscale(self, measure: str, x: float, pool: Pool, unit: float) -> float:
        if measure in LOG_MEASURES:
            return math.exp(x + pool.b * math.log(unit / self.u0))
        return float(x)

    # ------------------------------------------------------------ lookup
    def find(self, measure: str, rule_id: str, ctx: str = "") -> Tuple[Optional[str], Optional[Pool]]:
        """The pool a value is judged against: the family's (rules of one family have the same
        length by rule, and one reciter's habit cannot dominate a big pool), or the rule's own
        if it has no family or the family's pool is too small."""
        names = (family_of(measure, rule_id), rule_id)
        best = (None, None)
        for name in names:
            if not name:
                continue
            k = group_key(measure, name, ctx)
            p = self.pools.get(k)
            if p is None:
                continue
            if p.n >= MIN_N and p.reciters >= MIN_RECITERS:
                return k, p
            if best[1] is None:
                best = (k, p)
        return best

    def decide(self, measure: str, rule_id: str, value: float, side: str = "both", ctx: str = "",
               unit: Optional[float] = None) -> Verdict:
        """Judge one value.  ``side``: which direction can be an error ("low", "high", "both")."""
        k, pool = self.find(measure, rule_id, ctx)
        if pool is None or value is None or not np.isfinite(value):
            return Verdict("none")
        u = unit if unit is not None else self.u0
        x = self.scale(measure, value, pool, u)
        b = pool.bounds(SPREAD_FLOOR.get(measure, 1e-6), self.z_flag, self.kappa)
        can_flag = pool.n >= MIN_N and pool.reciters >= MIN_RECITERS
        # a held sound (b < 1) is judged in seconds, but a slow reader may hold it longer in
        # proportion to their tempo: the long side moves up by the part of the tempo not scaled away
        slack = (1.0 - pool.b) * max(0.0, math.log(u / self.u0)) if measure in LOG_MEASURES else 0.0
        un = lambda t: self.unscale(measure, t, pool, u)
        v = Verdict("ok", "", k, pool.n, None, None, x, un(b["median"]), un(b["lo_unsure"]), un(b["hi_unsure"] + slack),
                    un(b["lo_flag"]), un(b["hi_flag"] + slack), can_flag=can_flag)
        if x < b["median"]:
            v.z = (x - b["median"]) / b["s_lo"]
            v.p = pool.p_low(x)
            if side in ("low", "both"):
                v.side = "low"
                v.beyond = max(0.0, (pool.q[0] - x) / b["s_lo"])
                if x < b["lo_flag"] and can_flag:
                    v.status, v.excess = "flag", (b["lo_flag"] - x) / b["s_lo"]
                elif x < b["lo_unsure"]:
                    v.status = "unsure"
        else:
            xh = max(b["median"], x - slack)
            v.z = (xh - b["median"]) / b["s_hi"]
            v.p = pool.p_high(xh)
            if side in ("high", "both"):
                v.side = "high"
                v.beyond = max(0.0, (xh - pool.q[-1]) / b["s_hi"])
                if xh > b["hi_flag"] and can_flag:
                    v.status, v.excess = "flag", (xh - b["hi_flag"]) / b["s_hi"]
                elif xh > b["hi_unsure"]:
                    v.status = "unsure"
        return v

    # ------------------------------------------------------------ storage
    def to_dict(self) -> Dict:
        return {"meta": self.meta, "z_flag": self.z_flag, "kappa": self.kappa, "kappa_both": self.kappa_both,
                "confidence": None if self.confidence is None else self.confidence.to_dict(),
                "pools": {k: dict(n=p.n, reciters=p.reciters, b=round(p.b, 4),
                                  b_fit=None if p.b_fit is None else round(p.b_fit, 4), rate=round(p.rate, 5),
                                  q=[round(x, 5) for x in p.q], lo=[round(x, 5) for x in p.lo],
                                  hi=[round(x, 5) for x in p.hi]) for k, p in sorted(self.pools.items())}}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=0), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: Dict) -> "Norms":
        from .confidence import ErrorModel
        return cls({k: Pool(**v) for k, v in d["pools"].items()}, d.get("meta", {}),
                   d.get("z_flag", Z_FLAG), d.get("kappa", KAPPA), ErrorModel.from_dict(d.get("confidence")),
                   d.get("kappa_both"))

    @classmethod
    def load(cls, path=None) -> Optional["Norms"]:
        if path is None:
            try:
                text = resources.files("tajweed_assessor").joinpath("data/muaalem_norms.json").read_text(encoding="utf-8")
            except (FileNotFoundError, OSError):
                return None
        else:
            text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))


# ---------------------------------------------------------------------- fitting
Obs = Tuple[str, str, str, str, float, float]     # reciter, measure, rule_id, ctx, raw value, reader's unit


def elasticity(values: Sequence[float], units: Sequence[float]) -> Optional[float]:
    """Slope of log(length) on log(reader's short-vowel length) over a pool."""
    v, u = np.asarray(values, dtype=float), np.asarray(units, dtype=float)
    ok = np.isfinite(v) & np.isfinite(u) & (v > 0) & (u > 0)
    if ok.sum() < 60 or np.std(np.log(u[ok])) < 0.05:
        return None
    return float(np.polyfit(np.log(u[ok]), np.log(v[ok]), 1)[0])


def fit(observations: Iterable[Obs], meta: Optional[Dict] = None, u0: Optional[float] = None,
        z_flag: float = Z_FLAG, kappa: float = KAPPA, n_recordings: Optional[int] = None,
        kappa_both: Optional[float] = KAPPA_BOTH) -> Norms:
    """Build the pools.  Every observation goes into its rule's pool and its family's pool.
    ``unit`` is the reader's (shrunk) seconds per short vowel for that recording;
    ``n_recordings`` (how many recordings the observations come from) sets each pool's rate."""
    by: Dict[str, List[Tuple[str, float, float]]] = {}
    units = []
    for reciter, measure, rule_id, ctx, value, unit in observations:
        if value is None or not np.isfinite(value):
            continue
        units.append(unit)
        for name in {rule_id, family_of(measure, rule_id)} - {None}:
            by.setdefault(group_key(measure, name, ctx), []).append((reciter, float(value), float(unit)))
    m = dict(meta or {})
    uu = np.asarray([u for u in units if u is not None and np.isfinite(u)], dtype=float)
    m["U0"] = float(u0 if u0 is not None else (np.median(uu) if len(uu) else 0.145))
    if len(uu):
        m["U_range"] = [float(np.min(uu)), float(np.max(uu))]
    if n_recordings:
        m["n_recordings"] = int(n_recordings)
    nm = Norms({}, m, z_flag, kappa, kappa_both=kappa_both)
    for k, rows in by.items():
        measure, name, ctx = k.split("|")
        vals = np.asarray([r[1] for r in rows])
        us = np.asarray([r[2] for r in rows])
        b, b_fit = 0.0, None
        if measure in LOG_MEASURES:
            b_fit = elasticity(vals, us)
            b = tempo_elasticity(name, ctx)
            x = np.log(np.maximum(vals, 1e-3)) - b * np.log(us / m["U0"])
        else:
            x = vals
        nm.pools[k] = make_pool(x, len({r[0] for r in rows}), b, b_fit,
                                len(rows) / n_recordings if n_recordings else 0.0)
    return nm
