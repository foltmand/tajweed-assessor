"""Flag, or say "unsure": confidence from what certified reciters produce.

Every finding carries an *excursion*: how far past the acceptance boundary its
value lies.  Certified reciters, scored leave-one-reciter-out on the tuning
ayat, also produce findings; all of those are false, so their excursions form
the null distribution of each measure (a conformal calibration set; no error
labels are needed).

For a new finding the conformal p-value is the share of null findings (plus
one) whose excursion is at least as large.  ``confidence = 1 - p``.  A finding
is *flagged* only when its excursion is larger than every null excursion of its
group (``tau``); otherwise it is reported as *unsure*: the value is unusual, but
certified reciters have produced values as unusual, so a human should listen.

Groups are per detector, measure and rule (``acoustic:harakat:madd_munfasil``,
``phonemes:madd:madd_tabii``), because one measure is clean for one rule and noisy
for another.  A rule group scored fewer than ``MIN_NULL_RULE_INSTANCES`` times on
the tuning set falls back to its measure group (``acoustic:harakat``); if that is
also too small there is no evidence either way, so its findings are unsure.

``fit`` builds the table; ``validation/heldout.py`` fits it on the tuning
reciters x tuning ayat and tests it on held-out reciters x evaluation ayat.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

MIN_NULL_RULE_INSTANCES = 30


def group_of(detector: str, measure: str, rule_id: str = "", failure: str = "") -> str:
    """Measure group, e.g. ``acoustic:harakat`` or ``phonemes:madd``; see :func:`rule_group`."""
    if detector == "phonemes":
        if measure == "phoneme_count":
            nasal = rule_id.startswith(("ghunnah", "noon_", "meem_")) or failure in ("not_geminated",)
            return "phonemes:nasal" if nasal else "phonemes:madd"
        return f"phonemes:{failure or 'other'}"
    return f"acoustic:{measure}"


def rule_group(group: str, rule_id: str) -> str:
    return f"{group}:{rule_id}" if rule_id else group


@dataclass
class Abstain:
    # mode -> group -> {"tau": float, "null": [excursions], "n_scored": int}
    table: Dict[str, Dict[str, Dict]] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)

    def _resolve(self, group: str) -> str:
        """The finest group with enough evidence: rule group, else its measure group."""
        if group.startswith("phonemes:contradicted"):
            return "phonemes:contradicted"
        scored = self.meta.get("scored", {})
        if scored.get(group, 0) >= MIN_NULL_RULE_INSTANCES or group.count(":") < 2:
            return group
        return group.rsplit(":", 1)[0]

    def decide(self, mode: str, group: str, excursion: Optional[float]) -> Tuple[str, float]:
        """("flag" | "unsure", confidence in [0, 1]).  ``group`` may name a rule group
        (``acoustic:harakat:madd_munfasil``); see :meth:`_resolve`."""
        group = self._resolve(group)
        g = self.table.get(mode, {}).get(group)
        if excursion is None:
            return "unsure", 0.0
        if group == "phonemes:contradicted":
            return "unsure", 0.0
        if g is None:
            # never seen misfiring on the tuning set: only trust it if the group was scored enough
            return ("flag", 1.0) if self.meta.get("scored", {}).get(group, 0) >= MIN_NULL_RULE_INSTANCES \
                else ("unsure", 0.0)
        null = np.asarray(g["null"], dtype=float)
        p = (1 + int(np.sum(null >= excursion))) / (len(null) + 1)
        if g.get("n_scored", 0) < MIN_NULL_RULE_INSTANCES:
            return "unsure", 1 - p
        return ("flag" if excursion > g["tau"] else "unsure"), 1 - p

    def save(self, path):
        Path(path).write_text(json.dumps({"meta": self.meta, "table": self.table}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=None) -> Optional["Abstain"]:
        if path is None:
            try:
                text = resources.files("tajweed_assessor").joinpath("data/abstain.json").read_text(encoding="utf-8")
            except (FileNotFoundError, OSError):
                return None
        else:
            text = Path(path).read_text(encoding="utf-8")
        d = json.loads(text)
        return cls(d["table"], d.get("meta", {}))


def fit(null_findings: Iterable[Tuple[str, str, float]], scored: Dict[str, int], meta: Optional[Dict] = None,
        margin: float = 0.0) -> Abstain:
    """null_findings: (mode, group, excursion) for every finding on certified reciters.
    scored: group -> number of rule instances scored on the tuning set (evidence size).
    ``tau`` is the largest null excursion (times 1 + margin)."""
    table: Dict[str, Dict[str, Dict]] = {}
    for mode, group, e in null_findings:
        names = [group] + ([group.rsplit(":", 1)[0]] if group.count(":") >= 2 else [])
        for name in names:      # rule group and its measure group
            g = table.setdefault(mode, {}).setdefault(name, {"null": []})
            g["null"].append(float(1e9 if e is None else e))
    for mode, groups in table.items():
        for group, g in groups.items():
            g["null"] = sorted(g["null"])
            g["tau"] = float(max(g["null"]) * (1 + margin))
            g["n_scored"] = int(scored.get(group, 0))
    m = dict(meta or {})
    m["scored"] = dict(scored)
    return Abstain(table, m)
