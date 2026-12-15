"""Round 5: pooled norms, leave-one-reciter-out, and the held-out zero-flag test.

Everything here works on recordings that were measured once
(:meth:`Assessor.measure`), so fitting, the leave-one-reciter-out check, both
modes and the held-out test are cheap to rerun.

* :func:`routes` -- which (reciter, surah) shorten the separated madd (a Tayyibah
  route of Hafs): the median munfasil is under ``ROUTE_RATIO`` times the reciter's
  own natural madd.  Those instances stay out of the munfasil pool.
* :func:`fit_norms` -- the pools of :mod:`tajweed_assessor.norms` from the tuning
  reciters on the tuning ayat.
* :func:`loro` -- every tuning reciter judged against norms fitted without them.
  Any flag here is a false flag; the margins in norms.py were set so that there
  are none, before the held-out reciters were looked at.
* :func:`judge` -- held-out reciters on the evaluation ayat against the frozen norms.
* :func:`p_calibration` -- whether ``p_reciters`` is honest on reciters outside the pools.
"""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..norms import Norms, context, fit as fit_pools, UNIT_PRIOR
from ..scoring import QASR_RULES, _norm_specs

Rec = Tuple[str, int, int, object]          # reciter, surah, ayah, Measurement
ROUTE_RATIO = 2.2     # munfasil / own natural madd below this: the reader shortens the separated madd


def _ok(recs: Iterable[Rec]) -> List[Rec]:
    return [x for x in recs if x[3] is not None and x[3].status == "ok"]


def median_unit(recs: Iterable[Rec]) -> float:
    u = [ms.norm.unit for _, _, _, ms in _ok(recs) if ms.norm is not None and np.isfinite(ms.norm.unit)]
    return float(np.median(u)) if u else 0.145


def shrunk_unit(ms, u0: float) -> float:
    n = getattr(ms.norm, "unit_n", 0) or 1e9
    w = n / (n + UNIT_PRIOR)
    return float(np.exp(w * np.log(ms.norm.unit) + (1 - w) * np.log(u0)))


def _lengths(recs: Iterable[Rec], rule_ids: Sequence[str], wasl_only: bool = True):
    """(reciter, surah) -> seconds of every instance of the rules."""
    out = defaultdict(list)
    for r, s, a, ms in _ok(recs):
        for inst in ms.an.instances:
            if inst.rule_id not in rule_ids:
                continue
            m = ms.measured.get(inst.key(s, a), {})
            if "seconds" in m and not (wasl_only and m.get("before_pause")):
                out[(r, s)].append(m["seconds"])
    return out


def routes(recs: Iterable[Rec], reciters: Iterable[str], ayat: Optional[Set[Tuple[int, int]]] = None,
           by_surah: bool = True) -> Dict:
    """reciter -> route and, with ``by_surah``, (reciter, surah) -> route, read from ``ayat``.
    Reciters do switch between recordings (a short separated madd in one surah, a medium one in
    another), so the tuning pools are cleaned per reciter and surah, while a reader under test is
    given one route from the ayat set aside for that."""
    recs = [x for x in _ok(recs) if ayat is None or (x[1], x[2]) in ayat]
    mun = _lengths(recs, QASR_RULES)
    nat = _lengths(recs, ("madd_tabii",))
    out: Dict = {}
    for r in reciters:
        base = [v for (rr, _), vs in nat.items() if rr == r for v in vs]
        allm = [v for (rr, _), vs in mun.items() if rr == r for v in vs]
        if not base or not allm:
            out[r] = "shatibiyyah"
            continue
        b = float(np.median(base))
        out[r] = "qasr_munfasil" if float(np.median(allm)) / b < ROUTE_RATIO else "shatibiyyah"
        if by_surah:
            for (rr, s), vs in mun.items():
                if rr == r:
                    out[(r, s)] = "qasr_munfasil" if float(np.median(vs)) / b < ROUTE_RATIO else "shatibiyyah"
    return out


def route_for(rts: Optional[Dict], reciter: str, surah: int) -> str:
    rts = rts or {}
    return rts.get((reciter, surah)) or rts.get(reciter, "shatibiyyah")


def observations(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]], rts: Optional[Dict] = None,
                 u0: Optional[float] = None):
    """Every measured value of the chosen recordings as norms observations."""
    recs = [x for x in _ok(recs) if x[0] in reciters and (x[1], x[2]) in ayat]
    u0 = u0 or median_unit(recs)
    for r, s, a, ms in recs:
        unit = shrunk_unit(ms, u0)
        short_route = route_for(rts, r, s) == "qasr_munfasil"
        for inst in ms.an.instances:
            m = ms.measured.get(inst.key(s, a), {})
            if not m:
                continue
            if m.get("cut"):
                continue                      # the file starts or ends inside this stretch
            for measure, _, _, _ in _norm_specs(inst):
                x = m.get(measure)
                if x is None or not np.isfinite(x):
                    continue
                if short_route and inst.rule_id in QASR_RULES and measure == "seconds":
                    continue                  # not a Shatibiyyah length: kept out of the munfasil pool
                yield (r, measure, inst.rule_id, context(measure, inst.rule_id, m.get("before_pause")), float(x), unit)


def fit_norms(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]], rts: Optional[Dict] = None,
              meta: Optional[Dict] = None, **kw) -> Norms:
    recs = [x for x in _ok(recs) if x[0] in reciters and (x[1], x[2]) in ayat]
    u0 = median_unit(recs)
    m = dict(meta or {})
    m.setdefault("reciters", sorted(reciters))
    m.setdefault("ayat", sorted(f"{s}:{a}" for s, a in ayat))
    return fit_pools(observations(recs, reciters, ayat, rts, u0), m, u0, n_recordings=len(recs), **kw)


@dataclass
class Result:
    mode: str
    n_recordings: int = 0
    unassessable: int = 0
    flags: List[tuple] = field(default_factory=list)       # (reciter, LahnError)
    unsure: List[tuple] = field(default_factory=list)

    def by(self, what: str = "flags", key: Callable = lambda r, e: (e.rule_id, e.failure, e.detector, e.measure)):
        return Counter(key(r, e) for r, e in getattr(self, what)).most_common()

    def summary(self, label: str = "", top: int = 40) -> str:
        lines = [f"[{self.mode}{(' ' + label) if label else ''}] {len(self.flags)} flag(s), {len(self.unsure)} unsure "
                 f"on {self.n_recordings} recordings ({self.unassessable} unassessable)"]
        for k, v in self.by("flags")[:top]:
            lines.append(f"    flag   {v:4d}  {' '.join(str(x) for x in k)}")
        for k, v in self.by("unsure")[:top]:
            lines.append(f"    unsure {v:4d}  {' '.join(str(x) for x in k)}")
        return "\n".join(lines)


def judge(recs: Iterable[Rec], assessor_for: Callable, mode: str, reciters: Set[str], ayat: Set[Tuple[int, int]],
          norms: Norms, rts: Optional[Dict] = None, result: Optional[Result] = None,
          route: Optional[str] = None) -> Result:
    """assessor_for(mode, norms, route) -> Assessor (the caller supplies aligner and phonemes detector).
    ``route``: judge every recording by this route ("unknown": the reciters' routes are not declared;
    "shatibiyyah": strictly) instead of the routes in ``rts``."""
    res = result or Result(mode)
    cache: Dict[str, object] = {}
    fixed = route
    for r, s, a, ms in recs:
        if r not in reciters or (s, a) not in ayat or ms is None:
            continue
        route = fixed or route_for(rts, r, s)
        if route not in cache:
            cache[route] = assessor_for(mode, norms, route)
        asr = cache[route]
        ms = copy.copy(ms)
        if ms.status == "ok":
            ms.an = asr._routed(copy.deepcopy(ms.an))
        rep = asr.judge(ms)
        res.n_recordings += 1
        res.unassessable += rep.status != "ok"
        res.flags += [(r, e) for e in rep.errors]
        res.unsure += [(r, e) for e in rep.unsure]
    return res


def loro(recs: Sequence[Rec], assessor_for: Callable, mode: str, reciters: Set[str], fit_ayat: Set[Tuple[int, int]],
         test_ayat: Set[Tuple[int, int]], rts: Optional[Dict] = None, route: Optional[str] = None, **kw) -> Result:
    """Leave one reciter out: norms from the others on ``fit_ayat``, the reciter judged on ``test_ayat``.
    ``rts`` always cleans the pools; ``route`` (see :func:`judge`) replaces it for the judging."""
    res = Result(mode)
    for r in sorted(reciters):
        nm = fit_norms(recs, set(reciters) - {r}, fit_ayat, rts, **kw)
        judge(recs, assessor_for, mode, {r}, test_ayat, nm, rts, res, route)
    return res


def p_values(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]], norms: Norms,
             rts: Optional[Dict] = None):
    """(reciter, pool, side, p_reciters) of every measured value of the chosen recordings.  A separated
    madd read by a route that shortens it (``rts``) is left out, as it is from the pools."""
    for r, s, a, ms in _ok(recs):
        if r not in reciters or (s, a) not in ayat:
            continue
        unit = norms.unit(ms.norm.unit, getattr(ms.norm, "unit_n", 0) or 1e9)
        short_route = route_for(rts, r, s) == "qasr_munfasil"
        for inst in ms.an.instances:
            m = ms.measured.get(inst.key(s, a), {})
            if not m or m.get("cut"):
                continue
            for measure, _, _, _ in _norm_specs(inst):
                x = m.get(measure)
                if x is None or not np.isfinite(x):
                    continue
                if short_route and inst.rule_id in QASR_RULES and measure == "seconds":
                    continue
                v = norms.decide(measure, inst.rule_id, float(x), "both",
                                 context(measure, inst.rule_id, m.get("before_pause")), unit)
                if v.p is not None and v.z is not None:
                    yield r, v.group, "low" if v.z < 0 else "high", float(v.p)


def p_calibration(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]], norms: Norms,
                  rts: Optional[Dict] = None, alphas: Sequence[float] = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1)):
    """Is ``p_reciters`` honest on reciters who are not in the pools?  Returns the number of values
    and, per alpha, the share of values on the low side with p <= alpha and the same on the high
    side.  Each share should be about alpha."""
    P = list(p_values(recs, reciters, ayat, norms, rts))
    n = max(1, len(P))
    rows = [(a, sum(1 for _, _, side, p in P if side == "low" and p <= a) / n,
             sum(1 for _, _, side, p in P if side == "high" and p <= a) / n) for a in alphas]
    return len(P), rows


def format_p_calibration(n: int, rows) -> str:
    lines = [f"p_reciters on {n} values of reciters outside the pools (each share should be about alpha)"]
    lines += [f"    alpha {a:.3f}   short side {lo:.4f}   long side {hi:.4f}" for a, lo, hi in rows]
    return "\n".join(lines)

