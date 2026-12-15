"""Zero-false-flag test on reciters the system has never heard.

Protocol (fixed before looking at the test results):

* **Reciters** are split once, with a seeded random draw, into *tuning* reciters
  (the reference voices, also used to fit the abstain table) and *held-out*
  reciters.  Held-out reciters are never in any reference or fit.
* **Ayat** are split into *tuning* ayat (fitting only) and *evaluation* ayat.
* **Route.**  Each reciter's munfasil route is read from the *tuning* ayat only:
  a median munfasil under 3 harakat means qasr al-munfasil (a Tayyibah route of
  Hafs, not the Shatibiyyah).  That reciter is then judged with
  ``route="qasr_munfasil"``, as a teacher who knows the route would.  Results
  are also reported with every reciter judged by the Shatibiyyah.
* **Abstain table** (:mod:`tajweed_assessor.abstain`): tuning reciters x tuning
  ayat, each recording judged against a reference of the *other* tuning
  reciters.  Every finding there is false; their excursions form the null.
* **Test:** held-out reciters x evaluation ayat, judged against a reference of
  the tuning reciters' recordings of the same ayat.  Target: zero flags.

Every recording is measured once (:meth:`Assessor.measure`), so the split,
the abstain fit and both modes are cheap to rerun.
"""
from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..abstain import Abstain, fit, group_of, rule_group
from ..assess import Assessor
from ..scoring import Reference

Rec = Tuple[str, int, int, object]      # reciter, surah, ayah, Measurement


def measure_recordings(recordings, assessor: Assessor, on_error=None) -> List[Rec]:
    out = []
    for reciter, s, a, path in recordings:
        try:
            out.append((reciter, s, a, assessor.measure(str(path), s, a)))
        except Exception as e:                       # noqa: BLE001 - reported, not hidden
            if on_error:
                on_error(reciter, s, a, e)
    return out


def split_reciters(reciters: Sequence[str], fixed_tuning: Sequence[str] = (), n_extra: int = 9,
                   seed: int = 0) -> Tuple[List[str], List[str]]:
    rest = sorted(set(reciters) - set(fixed_tuning))
    extra = sorted(random.Random(seed).sample(rest, min(n_extra, len(rest))))
    tune = sorted(set(fixed_tuning) | set(extra))
    return tune, sorted(set(reciters) - set(tune))


def build_reference(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]]) -> Reference:
    ref = Reference()
    for r, s, a, ms in recs:
        if r in reciters and (s, a) in ayat and ms.status == "ok":
            for k, m in ms.measured.items():
                ref.add(k, r, m)
    return ref


def route_of(recs: Iterable[Rec], reciter: str, tuning_ayat: Set[Tuple[int, int]],
             surah: Optional[int] = None) -> str:
    """qasr_munfasil if the reciter's median munfasil on these ayat (of one surah, if given) is
    under 3 harakat.  Reciters switch route between recordings (e.g. qasr in Juz ʿAmma only),
    so the tuning null is cleaned per reciter and surah, while a held-out reciter's route is
    read from the tuning ayat alone."""
    v = [m["harakat"] for r, s, a, ms in recs if r == reciter and (s, a) in tuning_ayat and ms.status == "ok"
         and (surah is None or s == surah)
         for k, m in ms.measured.items() if ":madd_munfasil:" in k and "harakat" in m]
    return "qasr_munfasil" if v and float(np.median(v)) < 3.0 else "shatibiyyah"


def surah_routes(recs: List[Rec], reciters: Iterable[str], ayat: Set[Tuple[int, int]]) -> Dict:
    """(reciter, surah) -> route, for cleaning the tuning null."""
    out = {}
    for r in reciters:
        for s in {s for s, _ in ayat}:
            out[(r, s)] = route_of(recs, r, ayat, s)
    return out


@dataclass
class Result:
    mode: str
    n_recordings: int
    unassessable: int
    flags: List[tuple] = field(default_factory=list)      # (reciter, LahnError)
    unsure: List[tuple] = field(default_factory=list)

    def by_rule(self) -> Dict[str, int]:
        return dict(Counter(e.rule_id for _, e in self.flags).most_common())

    def by_reciter(self) -> Dict[str, int]:
        return dict(Counter(r for r, _ in self.flags).most_common())


def judge(recs: Iterable[Rec], assessor_for, mode: str, reciters: Set[str], ayat: Set[Tuple[int, int]],
          reference: Reference, exclude_self: bool = False, routes: Optional[Dict[str, str]] = None,
          abstain: Optional[Abstain] = None) -> Result:
    """assessor_for(mode, reference, route, abstain) -> Assessor (lets callers supply the aligner)."""
    res = Result(mode, 0, 0)
    cache: Dict[str, Assessor] = {}
    for r, s, a, ms in recs:
        if r not in reciters or (s, a) not in ayat:
            continue
        route = (routes or {}).get((r, s)) or (routes or {}).get(r, "shatibiyyah")
        if route not in cache:
            cache[route] = assessor_for(mode, reference, route, abstain)
        asr = cache[route]
        ms = copy.copy(ms)
        if ms.status == "ok":
            ms.an = asr._routed(copy.deepcopy(ms.an))
        rep = asr.judge(ms, r if exclude_self else None)
        res.n_recordings += 1
        res.unassessable += rep.status != "ok"
        res.flags += [(r, e) for e in rep.errors]
        res.unsure += [(r, e) for e in rep.unsure]
    return res


def null_findings(res: Result) -> List[Tuple[str, str, Optional[float]]]:
    out = []
    for _, e in res.flags:
        if e.detector in ("acoustic", "both"):
            out.append((res.mode, rule_group(group_of("acoustic", e.measure), e.rule_id), e.excursion))
        if e.detector in ("phonemes", "both"):
            g = e.ph_group or group_of("phonemes", "phonemes", e.rule_id, e.ph_failure or e.failure)
            out.append((res.mode, rule_group(g, e.rule_id), e.ph_excursion))
    return out


def scored_counts(recs: Iterable[Rec], reciters: Set[str], ayat: Set[Tuple[int, int]]) -> Dict[str, int]:
    """How many rule instances each abstain group was tested on (its evidence size)."""
    c: Counter = Counter()
    for r, s, a, ms in recs:
        if r not in reciters or (s, a) not in ayat or ms.status != "ok":
            continue
        for inst in ms.an.instances:
            rid = inst.rule_id
            groups = [f"acoustic:{m}" for m in ms.measured.get(inst.key(s, a), {})]
            if rid.startswith("madd_") or rid in ("shaddah",):
                groups.append("phonemes:madd")
            if rid.startswith(("ghunnah", "noon_", "meem_")) or rid.startswith("idgham"):
                groups.append("phonemes:nasal")
            if rid == "noon_ikhfa":
                groups.append("phonemes:plain_noon_share")
            if rid.startswith("qalqalah"):
                groups.append("phonemes:no_burst")
            groups += ["phonemes:wrong_phone", "phonemes:no_nasal", "phonemes:other", "phonemes:extra_nasal"]
            for g in groups:
                c[g] += 1
                c[rule_group(g, rid)] += 1
    return dict(c)


def fit_abstain(recs: List[Rec], assessor_for, tuning_reciters: Set[str], tuning_ayat: Set[Tuple[int, int]],
                routes: Optional[Dict[str, str]] = None) -> Tuple[Abstain, Dict[str, Result]]:
    ref = build_reference(recs, tuning_reciters, tuning_ayat)
    items, null = [], {}
    routes = dict(routes or {})
    routes.update(surah_routes(recs, tuning_reciters, tuning_ayat))
    for mode in ("learner", "teacher"):
        r = judge(recs, assessor_for, mode, tuning_reciters, tuning_ayat, ref, exclude_self=True, routes=routes)
        null[mode] = r
        items += null_findings(r)
    ab = fit(items, scored_counts(recs, tuning_reciters, tuning_ayat),
             meta={"fitted_on": "tuning reciters x tuning ayat, leave-one-reciter-out",
                   "tuning_reciters": sorted(tuning_reciters),
                   "tuning_ayat": sorted(f"{s}:{a}" for s, a in tuning_ayat)})
    return ab, null


def format_result(r: Result, label: str = "") -> str:
    lines = [f"[{r.mode}{(' ' + label) if label else ''}] {len(r.flags)} false flag(s), {len(r.unsure)} unsure, "
             f"on {r.n_recordings} held-out recordings ({r.unassessable} unassessable)"
             + ("  -> PASS (zero)" if not r.flags else "  -> FAIL")]
    for k, v in r.by_rule().items():
        lines.append(f"    {k}: {v}")
    for rec, e in r.flags[:15]:
        lines.append(f"    e.g. {rec} {e.surah}:{e.ayah} {e.rule_id} {e.failure} [{e.detector}] word {e.word_index + 1} "
                     f"{e.measure}={e.value:.2f} conf={e.confidence if e.confidence is None else round(e.confidence, 2)}")
    return "\n".join(lines)
