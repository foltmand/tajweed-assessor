"""Load the Uthmani Quran text.

Two formats are supported, and both pass through the same normaliser so the
rest of the module never sees encoding differences:

* KFGQPC (King Fahd Glorious Quran Printing Complex) Uthmani Hafs text, as the
  JSON or tab-separated file published by the Complex (``hafs_smart_v8.json``
  style records with ``sura_no``, ``aya_no``, ``aya_text``; or ``sura|aya|text``
  lines).  This is the authoritative source the module is designed for.
* Tanzil Uthmani XML (Medina mushaf based, CC-BY 3.0, verbatim copy bundled in
  ``tajweed_assessor/data/tanzil-uthmani.xml``).  Used as the fallback because
  the KFGQPC file cannot be redistributed or downloaded in every environment.

The KFGQPC encoding differs from Tanzil in a few code points.  ``normalise``
maps them onto one internal convention:

=====================  ===========  ======================================
meaning                KFGQPC       internal (Tanzil convention)
=====================  ===========  ======================================
sukun (jazm head)      U+06E1       U+0652
open fathatan          U+08F0       U+064B + U+06ED (non-izhar tanween)
open dammatan          U+08F1       U+064C + U+06ED
open kasratan          U+08F2       U+064D + U+06ED
alef with madda        U+0622       U+0627 + U+0653
=====================  ===========  ======================================
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TANZIL_PATH = DATA_DIR / "tanzil-uthmani.xml"

_KFGQPC_MAP = {
    "ۡ": "ْ",
    "ࣰ": "ًۭ",
    "ࣱ": "ٌۭ",
    "ࣲ": "ٍۭ",
    "آ": "آ",
    " ": " ",
}
# Pause / sajda / hizb / ayah-number marks that carry no phonetic content.
_DROP = set("ۖۗۘۙۚۛ۞۩۝٠١٢"
            "٣٤٥٦٧٨٩‏‎﻿")


def normalise(text: str) -> str:
    """Map KFGQPC/Tanzil encodings onto the internal convention."""
    text = unicodedata.normalize("NFC", text)
    out = []
    for ch in text:
        if ch in _DROP:
            continue
        out.append(_KFGQPC_MAP.get(ch, ch))
    text = "".join(out)
    # KFGQPC puts sukun on letters that Tanzil leaves bare in ikhfa/idgham
    # contexts; that difference is handled by the phonemiser (bare == sakin).
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


@dataclass(frozen=True)
class Ayah:
    surah: int
    ayah: int
    text: str  # normalised Uthmani


class QuranText:
    """Ayah lookup over a loaded mushaf text."""

    def __init__(self, ayat: Dict[Tuple[int, int], str], source: str):
        self._ayat = ayat
        self.source = source

    def __getitem__(self, key: Tuple[int, int]) -> Ayah:
        s, a = key
        return Ayah(s, a, self._ayat[(s, a)])

    def __iter__(self) -> Iterator[Ayah]:
        for (s, a), t in sorted(self._ayat.items()):
            yield Ayah(s, a, t)

    def __len__(self) -> int:
        return len(self._ayat)

    # ------------------------------------------------------------------ loaders
    @classmethod
    def from_tanzil_xml(cls, path: os.PathLike = TANZIL_PATH) -> "QuranText":
        raw = Path(path).read_text(encoding="utf-8")
        ayat: Dict[Tuple[int, int], str] = {}
        for sm in re.finditer(r'<sura index="(\d+)"(.*?)</sura>', raw, re.S):
            s = int(sm.group(1))
            for am in re.finditer(r'<aya index="(\d+)" text="([^"]*)"', sm.group(2)):
                ayat[(s, int(am.group(1)))] = normalise(am.group(2))
        if len(ayat) != 6236:
            raise ValueError(f"expected 6236 ayat, found {len(ayat)} in {path}")
        return cls(ayat, f"tanzil:{Path(path).name}")

    @classmethod
    def from_kfgqpc(cls, path: os.PathLike) -> "QuranText":
        """Load the KFGQPC Hafs text (JSON records or ``sura|aya|text`` lines)."""
        p = Path(path)
        raw = p.read_text(encoding="utf-8-sig")
        ayat: Dict[Tuple[int, int], str] = {}
        if raw.lstrip().startswith(("[", "{")):
            data = json.loads(raw)
            if isinstance(data, dict):
                data = next(v for v in data.values() if isinstance(v, list))
            for rec in data:
                s = int(rec.get("sura_no") or rec.get("sura") or rec["surah"])
                a = int(rec.get("aya_no") or rec.get("aya") or rec["ayah"])
                t = rec.get("aya_text") or rec.get("text") or rec["uthmani"]
                # KFGQPC appends the ayah-end glyph and number; strip trailing digits.
                t = re.sub(r"[\s۝٠-٩﴾﴿0-9]+$", "", t)
                ayat[(s, a)] = normalise(t)
        else:
            for line in raw.splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                s, a, t = re.split(r"[|\t]", line, maxsplit=2)
                ayat[(int(s), int(a))] = normalise(t)
        if len(ayat) != 6236:
            raise ValueError(f"expected 6236 ayat, found {len(ayat)} in {path}")
        return cls(ayat, f"kfgqpc:{p.name}")


@lru_cache(maxsize=2)
def load_quran(path: Optional[str] = None) -> QuranText:
    """Load the KFGQPC file if given (or ``$TAJWEED_KFGQPC_TEXT``), else Tanzil."""
    path = path or os.environ.get("TAJWEED_KFGQPC_TEXT")
    if path:
        return QuranText.from_kfgqpc(path)
    return QuranText.from_tanzil_xml()
