"""Score measurements against the spread of certified reciters.

For every rule instance (keyed by surah:ayah:rule:word:char) the reference
holds each measure as recorded by every reciter.  A learner's value is judged
abnormal only when it is BOTH beyond ``mode.z`` robust standard deviations
from the reciters' median AND outside the reciters' observed range widened by
``mode.range_margin`` spreads.  The second condition means a value inside the
range actually produced by certified reciters is never flagged, which is what
the zero-false-flag check on reciter audio tests (leave-one-reciter-out).

Where the route permits several lengths (e.g. munfasil 4 or 5, ʿarid 2/4/6),
reciters are clustered around the permitted lengths and the learner passes if
close to any cluster or any permitted length.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Mode
from .rules import REGISTRY, RuleInstance

# measure -> (direction, failure mode).  direction: "low" flags values below, "high" above.
def _specs(inst: RuleInstance) -> List[Tuple[str, str, str]]:
    e = inst.expected
    out = []
    for m in inst.measures:
        if m == "duration":
            out += [("harakat", "both", "too_short|too_long")]
        elif m == "nasal_duration":
            if e.get("ghunnah_extended") is False:
                out += [("nasal_harakat", "high", "ghunnah_extended")]
            else:
                out += [("nasal_harakat", "both", "too_short|too_long")]
        elif m == "nasalisation":
            if e.get("nasal") is False:
                out += [("murmur_db", "high", "extra_nasal")]
            else:
                out += [("murmur_db", "low", "no_nasal"), ("a1_p0_db", "high", "no_nasal")]
        elif m == "f2":
            h = e.get("heavy")
            if h is True:
                out += [("f2_z", "high", "not_heavy")]
            elif h is False:
                out += [("f2_z", "low", "not_light")]
        elif m == "burst":
            if e.get("burst", True):
                out += [("burst_prominence_db", "low", "no_burst"), ("echo_ms", "high", "vowelled_release")]
        elif m == "gemination":
            out += [("cons_harakat", "low", "not_geminated")]
        elif m == "pause":
            out += [("pause_harakat", "low", "no_pause"), ("breath", "high", "breath_in_sakt")]
        elif m == "glottal_closure":
            out += [("glottal_dip_db", "high", "wrong_phone")]
        elif m == "phone_identity":
            out += [("gop", "low", "wrong_phone")]
    return out


@dataclass
class Finding:
    rule_id: str
    failure: str
    lahn: str                  # "jali" | "khafi"
    measure: str
    value: float
    ref_median: Optional[float]
    ref_min: Optional[float]
    ref_max: Optional[float]
    n_ref: int
    z: Optional[float]
    calibrated: bool
    reported: bool             # False when the mode does not report this lahn class
    # how far past the acceptance boundary the value lies (0 = on it), in units of the
    # measure's spread (or relative length for calibrated madd); None when uncalibrated.
    # abstain.py compares it with what certified reciters produce to decide flag vs unsure.
    excursion: Optional[float] = None
    # norms path (norms.py): "flag" or "unsure", the share of certified-reciter values at least
    # as extreme, and the pool the value was judged against
    status: str = "flag"
    p: Optional[float] = None
    group: str = ""


def _robust(vals: Sequence[float], floor: float):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med, max(mad, floor), float(v.min()), float(v.max()), v


def _harakat_variant_ok(x, vals, options, mode: Mode, floor: float) -> bool:
    """Accept x if close to the reciter cluster of any permitted length."""
    v = np.asarray([a for a in vals if np.isfinite(a)], dtype=float)
    opts = np.asarray(options, dtype=float)
    if mode.harakat_rel_tol is not None:
        # calibrated scale: any permitted length (within measurement noise) is acceptable,
        # whichever length the reference reciters happened to choose
        if any(abs(x - o) <= mode.harakat_rel_tol * o for o in opts):
            return True
        # a reference value far from every permitted length is a mis-measurement, not a wajh:
        # keep it out of the reciter clusters below
        v = v[np.min(np.abs(v[:, None] - opts[None, :]) / opts[None, :], axis=1) <= 2 * mode.harakat_rel_tol]
        if not len(v):
            return False
    nearest = opts[np.argmin(np.abs(v[:, None] - opts[None, :]), axis=1)]
    ratio = float(np.median(v / nearest)) if len(v) else 1.0
    scaled = opts * ratio
    for o, so in zip(opts, scaled):
        members = v[nearest == o]
        if len(members):
            lo = members.min() - mode.range_margin * floor
            hi = members.max() + mode.range_margin * floor
            if lo <= x <= hi:
                return True
        if abs(x - so) <= max(mode.harakat_tol, floor):
            return True
    return False


def score_instance(inst: RuleInstance, measured: Dict[str, float], ref: Optional[Dict[str, Dict[str, float]]],
                   mode: Mode) -> List[Finding]:
    rule = REGISTRY[inst.rule_id]
    findings: List[Finding] = []
    for measure, direction, fail in _specs(inst):
        x = measured.get(measure)
        if x is None or not np.isfinite(x):
            continue
        floor = mode.spread_floor.get(measure, 1.0)
        vals = list((ref or {}).get(measure, {}).values())
        vals = [a for a in vals if a is not None and np.isfinite(a)]
        options = inst.expected.get("harakat") if measure in ("harakat", "nasal_harakat") else None
        calibrated = len(vals) >= mode.min_reciters
        failure = None
        excursion = None
        z = med = lo = hi = None
        if calibrated:
            med, spread, lo, hi, _ = _robust(vals, floor)
            z = (x - med) / spread
            if options and len(options) > 1 and measure == "harakat":
                if not _harakat_variant_ok(x, vals, options, mode, floor):
                    failure = "too_short" if x < med else "too_long"
                    rel = min(abs(x - o) / o for o in options)
                    excursion = rel - (mode.harakat_rel_tol or 0.0)
            else:
                lo_ok = x >= lo - mode.range_margin * spread
                hi_ok = x <= hi + mode.range_margin * spread
                if direction in ("low", "both") and z < -mode.z and not lo_ok:
                    failure = fail.split("|")[0]
                    excursion = min(-z - mode.z, (lo - mode.range_margin * spread - x) / spread)
                elif direction in ("high", "both") and z > mode.z and not hi_ok:
                    failure = fail.split("|")[-1]
                    excursion = min(z - mode.z, (x - hi - mode.range_margin * spread) / spread)
                if measure == "gop" and failure and mode.gop_needs_competitor and x >= mode.gop_min:
                    # being less confident than the reciters is not a substitution: a wrong
                    # phone needs a competing phone to out-score the expected one
                    failure = None
        else:
            # Uncalibrated fallback: only nominal lengths and posterior floors can be judged.
            if measure == "harakat" and options:
                tol = 2 * mode.harakat_tol
                if min(abs(x - o) for o in options) > tol:
                    failure = "too_short" if x < min(options) else "too_long"
            elif measure == "gop" and x < mode.gop_min:
                failure = "wrong_phone"
            elif measure == "burst_prominence_db" and x < 2.0:
                failure = "no_burst"
        if failure is None:
            continue
        if failure == "too_short" and "too_short_severe" in rule.severity and measure == "harakat":
            # shortened to (about) natural length: severe class for obligatory madd
            nat = 2.0 * (med / max(options)) if (calibrated and options) else 2.0
            if x <= nat + 0.5:
                failure = "too_short_severe"
        lahn = rule.severity.get(failure)
        if lahn is None:
            continue
        findings.append(Finding(inst.rule_id, failure, lahn, measure, float(x), med, lo, hi, len(vals), z,
                                calibrated, lahn in mode.report,
                                None if excursion is None else max(0.0, float(excursion))))
    return findings


# ---------------------------------------------------------------- pooled norms
def _norm_specs(inst: RuleInstance) -> List[Tuple[str, str, str, str]]:
    """(measure, side, failure when low, failure when high) for the norms path."""
    e = inst.expected
    out = []
    for m in inst.measures:
        if m == "duration":
            out.append(("seconds", "both", "too_short", "too_long"))
        elif m == "nasal_duration":
            if e.get("ghunnah_extended") is False:
                out.append(("seconds", "high", "", "ghunnah_extended"))
            else:
                out.append(("seconds", "both", "too_short", "too_long"))
        elif m == "gemination":
            out.append(("seconds", "low", "not_geminated", ""))
        elif m == "f2":
            h = e.get("heavy")
            if h is True:
                out.append(("heavy_db", "low", "not_heavy", ""))
            elif h is False:
                out.append(("heavy_db", "high", "", "not_light"))
        elif m == "burst":
            if e.get("burst", True):
                out.append(("release_db", "low", "no_burst", ""))
                out.append(("release_rel", "high", "", "vowelled_release"))
        elif m == "nasalisation":
            if e.get("nasal") is False:
                out.append(("nasal_db", "high", "", "extra_nasal"))
            else:
                out.append(("nasal_db", "low", "no_nasal", ""))
        elif m == "phone_identity":
            out.append(("gop_peak", "low", "wrong_phone", ""))
    return out


QASR_RULES = ("madd_munfasil", "madd_silah_kubra")


def score_norms(inst: RuleInstance, measured: Dict[str, float], norms, mode: Mode, unit: float,
                route: str = "shatibiyyah", loose_boundary: bool = True) -> Tuple[List[Finding], Dict[str, object]]:
    """Judge one rule instance against the pooled norms of certified reciters.

    Returns the findings (status "flag" or "unsure") and every verdict by measure (also the
    "ok" ones; the phonemes detector uses them to tell when its count is contradicted).
    ``loose_boundary``: give a length flag as unsure when it does not hold for every place its
    boundary can be (``seconds_max`` / ``seconds_min`` of the measurement)."""
    from .norms import context
    rule = REGISTRY[inst.rule_id]
    findings: List[Finding] = []
    verdicts: Dict[str, object] = {}
    for measure, side, f_low, f_high in _norm_specs(inst):
        x = measured.get(measure)
        if x is None or not np.isfinite(x):
            continue
        ctx = context(measure, inst.rule_id, measured.get("before_pause"))
        v = norms.decide(measure, inst.rule_id, x, side, ctx, unit)
        pool_of = (inst.rule_id, side, ctx)
        if route == "qasr_munfasil" and inst.rule_id in QASR_RULES and measure == "seconds" and v.side == "low":
            # the reader's route shortens the separated madd: it may be as short as a natural madd,
            # and where it ends in the hamza is too uncertain for more than a note
            v = norms.decide(measure, "madd_tabii", x, "low", "", unit)
            pool_of = ("madd_tabii", "low", "")
            if v.status == "flag":
                v = replace(v, status="unsure")
        elif route == "unknown" and inst.rule_id in QASR_RULES and measure == "seconds" and v.side == "low":
            # the route was not declared: a short separated madd is right by the Tayyibah routes and
            # wrong by the Shatibiyyah, and the recording cannot say which the reader follows
            if v.status == "flag":
                v = replace(v, status="unsure")
        if measured.get("cut") and (measure != "seconds" or v.side == "low"):
            # the recording starts or stops inside this stretch: nothing can be said about it
            v = replace(v, status="none", z=0.0, excess=0.0, beyond=0.0)
        if measure != "seconds" and v.status == "flag" and measured.get("waqf_dropped"):
            # the sound a stop on this word leaves out: if the stop went unnoticed it is simply absent
            v = replace(v, status="unsure")
        if measure == "seconds" and v.side == "high" and v.status == "flag" and measured.get("word_final"):
            # a stop is permitted after any word and reciters linger there: lengthening at the end
            # of a word is a note for the teacher, not an error
            v = replace(v, status="unsure")
        if loose_boundary and measure == "seconds" and v.status == "flag":
            # one end of this sound lies in a stretch where the model wrote nothing (a very long
            # vowel running into a voiced consonant): the flag stands only if the sound is still
            # too short at its longest, or still too long at its shortest, that the stretch allows
            alt = measured.get("seconds_max" if v.side == "low" else "seconds_min")
            if alt is not None and np.isfinite(alt) and alt != x:
                w = norms.decide(measure, pool_of[0], alt, pool_of[1], pool_of[2], unit)
                if not (w.status == "flag" and w.side == v.side):
                    v = replace(v, status="unsure", can_flag=False, loose=True)
        verdicts[measure] = v
        if v.status not in ("flag", "unsure"):
            continue
        failure = f_low if v.side == "low" else f_high
        if not failure:
            continue
        if failure == "too_short" and measure == "seconds":
            if "too_short_severe" in rule.severity:
                nat = norms.decide("seconds", "madd_tabii", x, "high", "", unit)
                if nat.status == "ok":              # no longer than a natural madd
                    failure = "too_short_severe"
            elif "not_geminated" in rule.severity and "nasal_duration" in inst.measures:
                one = norms.decide("seconds", "noon_izhar", x, "high", "", unit)
                if one.status == "ok":              # no longer than a single plain noon
                    failure = "not_geminated"
        lahn = rule.severity.get(failure)
        if lahn is None:
            continue
        findings.append(Finding(inst.rule_id, failure, lahn, measure, float(x), v.median, v.lo_unsure, v.hi_unsure,
                                v.n, v.z, True, lahn in mode.report, v.excess, v.status, v.p, v.group))
    return findings, verdicts


# ---------------------------------------------------------------- reference
class Reference:
    """Per-instance reciter measurements: key -> measure -> reciter -> value."""

    def __init__(self, data: Optional[Dict] = None):
        data = data or {"meta": {"reciters": []}, "instances": {}}
        self.meta = data["meta"]
        self.instances: Dict[str, Dict[str, Dict[str, float]]] = data["instances"]

    def add(self, key: str, reciter: str, measured: Dict[str, float]):
        slot = self.instances.setdefault(key, {})
        for m, v in measured.items():
            if v is not None and np.isfinite(v):
                slot.setdefault(m, {})[reciter] = float(v)
        if reciter not in self.meta["reciters"]:
            self.meta["reciters"].append(reciter)

    def get(self, key: str, exclude: Optional[str] = None):
        slot = self.instances.get(key)
        if slot is None or exclude is None:
            return slot
        return {m: {r: v for r, v in d.items() if r != exclude} for m, d in slot.items()}

    def save(self, path):
        Path(path).write_text(json.dumps({"meta": self.meta, "instances": self.instances},
                                         ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
