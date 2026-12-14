"""Fit the phonemes detector's tolerances on certified reciters (tuning ayat only).

For each mode, each tolerance (harakat beyond the route-permitted lengths) is the
smallest value on a fixed grid that gives zero flags on the reciters' tuning
recordings; if no value reaches zero, the smallest with the fewest flags.  Madd and
nasal counts, and the short and long side, are fitted separately.  Letter/vowel substitutions (lahn jali)
are reported in a mode only if they raise no flag on the tuning recordings.

Only the tuning ayat (1:1-7, 2:1-5) may be passed here; the evaluation ayat and
QDAT must stay unseen.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

from ..phonemes import LETTER_RULES, NASAL_RULES, PhonemeDetector, PhonemeFinding

GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def heard_strings(recordings, aligner, assessor) -> List[Tuple[str, int, int, object, str]]:
    """(reciter, surah, ayah, analysis, heard) for each recording; one model pass each."""
    from ..acoustics import load_audio
    out = []
    for reciter, s, a, path in recordings:
        an = assessor.analysis(s, a)
        em = aligner.emission_fn(load_audio(str(path), 16000))
        out.append((reciter, s, a, an, PhonemeDetector().heard(em, aligner.inv_vocab, aligner.blank)))
    return out


def _flags(items, det: PhonemeDetector, mode: str) -> List[Tuple[str, PhonemeFinding]]:
    """Findings that ``mode`` would report (learner: lahn jali only)."""
    keep = {"jali"} if mode == "learner" else {"jali", "khafi"}
    out = []
    for reciter, s, a, an, heard in items:
        out += [(f"{reciter} {s}:{a}", f) for f in det.judge(an, heard, mode) if f.lahn in keep]
    return out


def fit(items, modes: Sequence[str] = ("learner", "teacher"), grid: Sequence[float] = GRID) -> Dict[str, dict]:
    """Each of the four tolerances is fitted with the other three wide open (no letters)."""
    keys = ("madd_short", "madd_long", "nasal_short", "nasal_long")
    res = {}
    for mode in modes:
        fitted = {}
        for key in keys:
            kind, side = key.split("_")
            counts = []
            for t in grid:
                tol = {k: 99.0 for k in keys}
                tol[key] = t
                det = PhonemeDetector(tol={mode: tol}, letters={mode: False})
                n = sum(1 for _, f in _flags(items, det, mode)
                        if (f.rule_id in NASAL_RULES if kind == "nasal" else f.rule_id.startswith("madd_"))
                        and (f.failure == "too_long") == (side == "long") and f.heard_len is not None)
                counts.append(n)
            best = min(counts)
            fitted[key] = grid[counts.index(best)]
            fitted[f"{key}_flags_by_tol"] = dict(zip(grid, counts))
        tol = {k: fitted[k] for k in keys}
        det = PhonemeDetector(tol={mode: tol}, letters={mode: True})
        letter_flags = [x for x in _flags(items, det, mode) if x[1].rule_id in LETTER_RULES]
        fitted["letters"] = len(letter_flags) == 0
        fitted["letter_flags"] = len(letter_flags)
        det = PhonemeDetector(tol={mode: tol}, letters={mode: fitted["letters"]})
        left = _flags(items, det, mode)
        fitted["remaining"] = Counter(f.rule_id for _, f in left)
        fitted["examples"] = [f"{k} {f.rule_id} {f.failure} {f.expected_ph}->{f.heard_ph}" for k, f in left[:20]]
        res[mode] = fitted
    return res


def detector_from_fit(res: Dict[str, dict]) -> PhonemeDetector:
    keys = ("madd_short", "madd_long", "nasal_short", "nasal_long")
    return PhonemeDetector(tol={m: {k: r[k] for k in keys} for m, r in res.items()},
                           letters={m: r["letters"] for m, r in res.items()})
