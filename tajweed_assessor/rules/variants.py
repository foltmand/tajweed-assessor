"""Permitted variants (awjuh) for Hafs ʿan ʿAsim by the Shatibiyyah route.

Each entry widens what the scorer accepts at that position; anything outside
the listed options is an error.  Options that belong to the Tayyibah (al-Nashr)
routes of Hafs but *not* to the Shatibiyyah (e.g. qasr al-munfasil, takbir,
ghunnah in lam/ra) are deliberately absent and are therefore flagged.

Positions are given by surah, ayah and the consonant skeleton of the word, so
the table works with the KFGQPC and Tanzil encodings alike.

Every entry carries ``verify=True`` where the wording of the source should be
checked by the supervising teacher before the module is used for certification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

_SKEL_DROP = re.compile("[ً-ٰٟۖ-ۭـ]")


def skeleton(word: str) -> str:
    s = _SKEL_DROP.sub("", word).replace("ٱ", "ا")
    return s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")


@dataclass
class RouteVariant:
    id: str
    description: str
    # locations: (surah, ayah, skeleton) ; skeleton None = rule-wide variant
    locations: List[Tuple[int, int, Optional[str]]]
    options: Dict[str, object]       # option name -> expectation override
    default: str
    source: str
    verify: bool = False
    applies_in: str = "both"         # "wasl" | "waqf" | "both"


# Rule-wide length options (harakat) for the Shatibiyyah route of Hafs.
MADD_LENGTHS = {
    "madd_tabii": [2],
    "madd_badal": [2],
    "madd_iwad": [2],
    "madd_silah_sughra": [2],
    "madd_muttasil": [4, 5],         # tawassut or fuwayq al-tawassut
    "madd_muttasil_waqf": [4, 5, 6], # hamza at the pause: ishbaʿ also allowed
    "madd_munfasil": [4, 5],         # qasr is NOT a Shatibiyyah option for Hafs
    "madd_silah_kubra": [4, 5],      # treated as munfasil
    "madd_lazim_kalimi": [6],
    "madd_lazim_harfi": [6],
    "madd_leen_lazim": [4, 6],       # ʿayn of Maryam and al-Shura
    "madd_arid": [2, 4, 6],
    "madd_leen_arid": [2, 4, 6],
    "madd_farq": [6],
    "ghunnah": [2],
}

# Opt-in routes beyond the Shatibiyyah (``Assessor(route=...)``).  The default stays the
# Shatibiyyah, so qasr al-munfasil is flagged unless the teacher selects a route that has it.
# "qasr_munfasil": Hafs by Tayyibah routes that shorten the separated madd (e.g. tariq al-Fil
# ʿan ʿAmr ibn al-Sabbah; al-Nashr 1/321ff), common among Gulf imams.  Each value is added
# to the permitted lengths.
# "unknown": the reader's route was not declared, as for a published recitation.  Reciters with
# ijazah read the separated madd short in one recording and medium in the next, so its length
# cannot be an error by itself: a short one is listed as "unsure" with a note and never
# flagged.  Use this for anyone whose route you do not know; a learner who is being taught the
# Shatibiyyah should be assessed with the default.
ROUTE_LENGTHS: Dict[str, Dict[str, List[int]]] = {
    "shatibiyyah": {},
    "qasr_munfasil": {"madd_munfasil": [2], "madd_silah_kubra": [2]},
    "unknown": {"madd_munfasil": [2], "madd_silah_kubra": [2]},
}

VARIANTS: List[RouteVariant] = [
    RouteVariant("farq_tashil", "Hamza of question before the article's wasl hamza: ibdal with "
                 "madd lazim (6) or tashil", [(10, 51, None), (10, 91, None), (6, 143, None),
                                              (6, 144, None), (10, 59, None), (27, 59, None)],
                 {"ibdal": {"harakat": [6]}, "tashil": {"tashil": True}}, "ibdal",
                 "al-Shatibiyyah, bab al-hamzatayn min kalima; al-Nashr 1/363ff", verify=True),
    RouteVariant("alif_lam_mim_wasl", "Meem of ALM joined to 'Allah' (Al Imran 1-2): 6 or 2",
                 [(3, 1, "الم")], {"tul": {"harakat": [6]}, "qasr": {"harakat": [2]}}, "tul",
                 "al-Shatibiyyah, bab al-madd wal-qasr", applies_in="wasl", verify=True),
    RouteVariant("ayn_leen", "ʿAyn in Maryam 1 and al-Shura 2: tawassut or tul",
                 [(19, 1, None), (42, 2, None)], {"tawassut": {"harakat": [4]}, "tul": {"harakat": [6]}},
                 "tul", "al-Shatibiyyah, bab al-madd wal-qasr"),
    RouteVariant("tamanna_ishmam", "تأمنا (Yusuf 11): ishmam or rawm", [(12, 11, "تامنا")],
                 {"ishmam": {"ishmam": True}, "rawm": {"rawm": True}}, "ishmam",
                 "al-Shatibiyyah, Surat Yusuf", verify=True),
    RouteVariant("daf_vowel", "ضعف (al-Rum 54, three places): fath or damm of the dad",
                 [(30, 54, "ضعف"), (30, 54, "ضعفا")], {"fath": {"vowel": "a"}, "damm": {"vowel": "u"}},
                 "fath", "al-Shatibiyyah, Surat al-Rum (Hafs both)", verify=True),
    RouteVariant("musaytirun", "المصيطرون (al-Tur 37): sad or seen", [(52, 37, "المصيطرون")],
                 {"sad": {"phone": "sˤ"}, "seen": {"phone": "s"}}, "sad",
                 "al-Shatibiyyah, Surat al-Tur", verify=True),
    RouteVariant("firq_ra", "فرق (al-Shuʿara 63): ra with tafkhim or tarqiq", [(26, 63, "فرق")],
                 {"tafkhim": {"heavy": True}, "tarqiq": {"heavy": False}}, "tafkhim",
                 "al-Jazariyyah: wal-khulfu fi firqin li-kasrin yujad"),
    RouteVariant("ra_waqf_both", "Ra at the pause where both are read: مصر (tafkhim preferred), "
                 "القطر (tarqiq preferred), يسر/أسر/فأسر, نذر in al-Qamar",
                 [(10, 87, "بمصر"), (12, 21, "مصر"), (12, 99, "مصر"), (43, 51, "مصر"),
                  (34, 12, "القطر"), (89, 4, "يسر"), (20, 77, "اسر"), (26, 52, "اسر"),
                  (11, 81, "فاسر"), (15, 65, "فاسر"), (44, 23, "فاسر"), (54, 16, "ونذر"),
                  (54, 18, "ونذر"), (54, 21, "ونذر"), (54, 30, "ونذر"), (54, 37, "ونذر"),
                  (54, 39, "ونذر")],
                 {"tafkhim": {"heavy": True}, "tarqiq": {"heavy": False}}, "tafkhim",
                 "al-Nashr 2/99ff (ra at waqf)", applies_in="waqf", verify=True),
    RouteVariant("salasila_waqf", "سلاسلا (al-Insan 4) at the pause: with or without alif",
                 [(76, 4, "سلاسلا")], {"alif": {"harakat": [2]}, "no_alif": {"sukun": True}}, "no_alif",
                 "al-Shatibiyyah, Surat al-Insan", applies_in="waqf", verify=True),
    RouteVariant("atani_waqf", "ءاتىن (al-Naml 36) at the pause: with or without yaʾ",
                 [(27, 36, "ءاتىن")], {"ya": {"harakat": [2]}, "no_ya": {"sukun": True}}, "no_ya",
                 "al-Shatibiyyah, Surat al-Naml", applies_in="waqf", verify=True),
    RouteVariant("maliyah_sakt", "ماليه هلك (al-Haqqa 28-29): sakt or idgham", [(69, 28, "ماليه")],
                 {"sakt": {"sakt": True}, "idgham": {"idgham": True}}, "sakt",
                 "al-Shatibiyyah, bab al-sakt; al-Nashr", applies_in="wasl", verify=True),
    RouteVariant("anfal_tawba", "Between al-Anfal and al-Tawba: waqf, sakt or wasl", [(8, 75, None)],
                 {"waqf": {}, "sakt": {}, "wasl": {}}, "waqf", "al-Shatibiyyah, bab al-basmala"),
]

# Sakt that is obligatory for Hafs by the Shatibiyyah route (word after which to pause briefly).
SAKT_POSITIONS = [(18, 1, "عوجا"), (36, 52, "مرقدنا"), (75, 27, "من"), (83, 14, "بل")]

# Hafs reads izhar of the noon of these letter names before waw (Shatibiyyah route).
IZHAR_NOON_HURUF = [(36, 1, "يس"), (68, 1, "ن")]
# Tight idgham that Hafs reads by the Shatibiyyah route (written with shadda on the 2nd letter).
FORCED_IDGHAM = [(7, 176, "يلهث"), (11, 42, "اركب")]


def word_index(words: Sequence[str], skel: str) -> List[int]:
    return [i for i, w in enumerate(words) if skeleton(w) == skel]


def variants_at(surah: int, ayah: int, words: Sequence[str], word: int) -> List[RouteVariant]:
    out = []
    for v in VARIANTS:
        for s, a, sk in v.locations:
            if (s, a) == (surah, ayah) and (sk is None or (word < len(words) and skeleton(words[word]) == sk)):
                out.append(v)
                break
    return out


def at_position(table, surah: int, ayah: int, words: Sequence[str], word: int) -> bool:
    return any((s, a) == (surah, ayah) and word < len(words) and skeleton(words[word]) == sk
               for s, a, sk in table)
