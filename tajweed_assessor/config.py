"""Strictness modes.  Both run the same engine; they differ only in what is
reported and how far outside the reciters' spread a measurement must fall.

learner  -- reports lahn jali only, with lenient thresholds
teacher  -- reports lahn jali and lahn khafi, with tight thresholds (examiner use)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Optional


@dataclass(frozen=True)
class Mode:
    name: str
    report: FrozenSet[str]          # lahn classes reported
    z: float                        # robust z beyond which a value is abnormal
    range_margin: float             # extra margin beyond the reciters' [min, max], as a share of spread
    harakat_tol: float              # accepted distance (harakat) from a permitted length when uncalibrated
    gop_min: float                  # goodness-of-pronunciation floor (log-posterior ratio)
    min_reciters: int = 5           # reference must have at least this many reciters
    # with a calibrated aligner (harakat on the nominal scale): accept a permitted length within
    # this share of it, with no rescaling by the reference (set by Assessor from the aligner)
    harakat_rel_tol: Optional[float] = None
    gop_needs_competitor: bool = True   # wrong_phone also needs gop < gop_min (a competitor out-scores the phone)
    # floors on the spread so a tight reference cannot make the test hypersensitive
    spread_floor: Dict[str, float] = field(default_factory=lambda: {
        "harakat": 0.35, "nasal_harakat": 0.35, "cons_harakat": 0.3, "murmur_db": 2.0,
        "a1_p0_db": 2.5, "f2_z": 0.35, "burst_jump_db": 3.0, "burst_prominence_db": 2.0, "echo_ms": 15.0, "pause_harakat": 0.3,
        "glottal_dip_db": 3.0, "gop": 0.75,
    })


LEARNER = Mode("learner", frozenset({"jali"}), z=3.5, range_margin=1.0, harakat_tol=1.0, gop_min=-4.0)
TEACHER = Mode("teacher", frozenset({"jali", "khafi"}), z=2.0, range_margin=0.25, harakat_tol=0.5,
               gop_min=-2.0)
MODES = {"learner": LEARNER, "teacher": TEACHER}


def get_mode(name_or_mode, **overrides) -> Mode:
    m = MODES[name_or_mode] if isinstance(name_or_mode, str) else name_or_mode
    return replace(m, **overrides) if overrides else m
