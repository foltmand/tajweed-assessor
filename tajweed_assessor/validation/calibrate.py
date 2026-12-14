"""Fit the duration -> harakat calibration of an aligner on tuning recordings.

Measured lengths in short-vowel units are not linear in harakat: certified
reciters hold madd lazim about 20 short-vowel lengths, not 6.  The fit is a
power law, harakat = a * d ** b, through the reciters' median measured length of
each madd whose length is fixed in Hafs by the Shatibiyyah route.  Madd ʿarid
(2/4/6 by choice) is left out because its nominal length is not known.

Fit on ayat that are NOT used for evaluation, so the false-flag check stays honest.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

NOMINAL = {          # rule -> nominal harakat (munfasil/muttasil: 4 or 5 by this route -> 4.5)
    "madd_tabii": 2.0, "madd_badal": 2.0, "madd_iwad": 2.0, "madd_silah_sughra": 2.0,
    "madd_munfasil": 4.5, "madd_muttasil": 4.5,
    "madd_lazim_kalimi": 6.0, "madd_lazim_harfi": 6.0, "madd_lazim": 6.0,
}


def fit(reference) -> Tuple[Tuple[float, float], Dict[str, Tuple[int, float]]]:
    """reference: a Reference built with the identity calibration.  Returns ((a, b), per-rule medians)."""
    by = defaultdict(list)
    for key, d in reference.instances.items():
        rule = key.split(":")[2]
        if rule in NOMINAL and "harakat" in d:
            by[rule] += [v for v in d["harakat"].values() if np.isfinite(v) and v > 0]
    xs, ys, ws, med = [], [], [], {}
    for rule, v in by.items():
        m = float(np.median(v))
        med[rule] = (len(v), m)
        xs.append(np.log(m)); ys.append(np.log(NOMINAL[rule])); ws.append(np.sqrt(len(v)))
    if len(set(NOMINAL[r] for r in by)) < 2:
        raise ValueError("need madd of at least two nominal lengths to fit")
    b, ln_a = np.polyfit(np.array(xs), np.array(ys), 1, w=np.array(ws))
    return (float(np.exp(ln_a)), float(b)), med
