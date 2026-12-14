"""Rule engine: apply every registered tajweed rule to an utterance."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List

from ..text.phonemizer import Phone, Utterance, phonemize
from .base import JALI, KHAFI, REGISTRY, Rule, RuleInstance
from . import catalog  # noqa: F401  (registers the rules)


@dataclass
class Analysis:
    utterance: Utterance
    phones: List[Phone]              # with expected surface properties set
    instances: List[RuleInstance]

    @property
    def surface(self) -> List[Phone]:
        return [p for p in self.phones if not p.deleted]


def analyse(utt: Utterance) -> Analysis:
    phones = copy.deepcopy(utt.phones)
    seen = set()
    instances: List[RuleInstance] = []
    for rule in sorted(REGISTRY.values(), key=lambda r: r.order):
        fn = rule.apply
        if fn in seen:
            continue
        seen.add(fn)
        instances += fn(phones, utt)
    for inst in instances:
        if inst.rule_id not in REGISTRY:
            raise KeyError(f"instance of unregistered rule {inst.rule_id}")
    return Analysis(utt, phones, instances)


def analyse_text(text: str, surah: int = 0, ayah: int = 0, **kw) -> Analysis:
    return analyse(phonemize(text, surah, ayah, **kw))


__all__ = ["analyse", "analyse_text", "Analysis", "REGISTRY", "Rule", "RuleInstance", "JALI", "KHAFI"]
