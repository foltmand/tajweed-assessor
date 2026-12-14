"""Rule framework: each tajweed rule is a named context rule over phones.

A rule's ``apply`` scans the phone sequence, and for every context it matches
it (a) returns a :class:`RuleInstance` describing what the reciter must do and
which acoustic measurements test it, and (b) sets the expected surface
properties on the phones (nasal, heavy, harakat, deleted, geminate).  Because
every change from the underlying form goes through a rule, every expected
property is traceable to a rule id and a source text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..text.phonemizer import Phone, Utterance

JALI, KHAFI = "jali", "khafi"


@dataclass
class Source:
    work: str          # "al-Jazariyyah" | "al-Nashr" | "al-Shatibiyyah" | "Hafs route note"
    ref: str           # section / verse locator
    quote: str = ""    # Arabic text of the verse when quoted


@dataclass
class RuleInstance:
    rule_id: str
    phone_idx: List[int]                  # phones the rule constrains (measured span)
    word: int
    char: int                             # char offset in the ayah text
    expected: Dict[str, object]           # e.g. {"harakat": [4, 5], "nasal": True}
    measures: List[str]                   # acoustic measures that test it
    note: str = ""
    variant_id: Optional[str] = None      # route variant that widens `expected`

    def key(self, surah: int, ayah: int) -> str:
        return f"{surah}:{ayah}:{self.rule_id}:{self.word}:{self.char}"


@dataclass
class Rule:
    id: str
    name_en: str
    name_ar: str
    sources: List[Source]
    # failure mode -> lahn class.  Failure modes are produced by the scorer.
    severity: Dict[str, str]
    apply: Callable[[List[Phone], Utterance], List[RuleInstance]]
    # (surah, ayah, word_index) examples used by the test-suite
    positive: List[Tuple[int, int, int]] = field(default_factory=list)
    negative: List[Tuple[int, int, int]] = field(default_factory=list)
    order: int = 100


REGISTRY: Dict[str, Rule] = {}


def register(rule: Rule) -> Rule:
    if rule.id in REGISTRY:
        raise ValueError(f"duplicate rule id {rule.id}")
    REGISTRY[rule.id] = rule
    return rule


# ------------------------------------------------------------- phone helpers
def nxt(ph: Sequence[Phone], i: int, skip_deleted: bool = True) -> Optional[int]:
    j = i + 1
    while j < len(ph) and skip_deleted and ph[j].deleted:
        j += 1
    return j if j < len(ph) else None


def prv(ph: Sequence[Phone], i: int, skip_deleted: bool = True) -> Optional[int]:
    j = i - 1
    while j >= 0 and skip_deleted and ph[j].deleted:
        j -= 1
    return j if j >= 0 else None


def is_sakin(ph: Sequence[Phone], i: int) -> bool:
    """A consonant with no vowel after it (in the surface form)."""
    if ph[i].kind != "C" or ph[i].deleted:
        return False
    j = nxt(ph, i)
    return j is None or ph[j].kind == "C"


def next_consonant(ph: Sequence[Phone], i: int) -> Optional[int]:
    j = nxt(ph, i)
    return j if j is not None and ph[j].kind == "C" else None


def vowel_after(ph: Sequence[Phone], i: int) -> Optional[int]:
    j = nxt(ph, i)
    return j if j is not None and ph[j].kind == "V" else None
