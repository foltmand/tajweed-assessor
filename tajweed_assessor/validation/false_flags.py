"""Zero-false-flag check on certified reciter audio (leave-one-reciter-out).

Each reciter is assessed against a reference built from the *other* reciters
only, in both modes.  Any flag on a certified reciter is a false flag; the
target is zero.  With N reciters each held-out reference has N-1, so at least
6 reciters are needed for the 5-reciter minimum to hold during the check.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

from ..assess import Assessor, measure_all
from ..acoustics import load_audio
from ..scoring import Reference


@dataclass
class FalseFlagResult:
    mode: str
    n_recordings: int
    n_flags: int
    by_rule: Dict[str, int]
    by_reciter: Dict[str, int]
    examples: List[str] = field(default_factory=list)


def run(recordings, aligner, reference: Reference, modes=("learner", "teacher"),
        max_formant: float = 5000.0, phonemes=None, detectors=("acoustic", "phonemes")) -> List[FalseFlagResult]:
    """recordings: (reciter, surah, ayah, path) -- the same ones the reference was built from."""
    out = []
    for mode in modes:
        a = Assessor(aligner, reference, mode, max_formant=max_formant, phonemes=phonemes, detectors=detectors)
        by_rule, by_rec = Counter(), Counter()
        ex = []
        for reciter, s, ay, path in recordings:
            rep = a.assess(str(path), s, ay, exclude_reciter=reciter)
            for e in rep.errors:
                by_rule[e.rule_id] += 1
                by_rec[reciter] += 1
                if len(ex) < 50:
                    ex.append(f"{reciter} {s}:{ay} {e.lahn} {e.rule_id} {e.failure} [{e.detector}] word {e.word_index + 1} "
                              f"{e.measure}={e.value:.2f} ref={e.ref_median}")
        out.append(FalseFlagResult(mode, len(recordings), sum(by_rule.values()), dict(by_rule), dict(by_rec), ex))
    return out


def format_results(results: List[FalseFlagResult]) -> str:
    lines = []
    for r in results:
        lines.append(f"[{r.mode}] {r.n_flags} false flag(s) on {r.n_recordings} reciter recordings"
                     + ("  -> PASS (zero)" if r.n_flags == 0 else "  -> FAIL"))
        for k, v in sorted(r.by_rule.items(), key=lambda x: -x[1]):
            lines.append(f"    {k}: {v}")
        lines += [f"    e.g. {e}" for e in r.examples[:10]]
    return "\n".join(lines)
