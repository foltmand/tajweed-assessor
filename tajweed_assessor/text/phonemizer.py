"""Uthmani text -> underlying phoneme sequence, with exact text provenance.

Every phone records the word index and the character offset (in the normalised
ayah string) of the letter it came from, so an error found in the audio can be
reported at its exact position in the verse.

The phonemiser does *orthography to phonology* only: hamzat al-wasl, lam
shamsiyya, silent letters (U+06DF / U+06E0), dagger alif, silah letters,
tanween, ta marbuta, muqatta'at letter names, and the wasl/waqf form of each
word.  Tajweed assimilations (idgham, ikhfa, iqlab ...) are applied afterwards
by the rule engine in :mod:`tajweed_assessor.rules`, so that every change from
the underlying form is traceable to a named, testable rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# --------------------------------------------------------------------- symbols
FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
SHADDA, SUKUN, MADDAH, HAMZA_ABOVE = "ّ", "ْ", "ٓ", "ٔ"
DAGGER_ALIF = "ٰ"
ALEF_WASLA = "ٱ"
TATWEEL = "ـ"
SILENT_ALWAYS = "۟"        # small high rounded zero
SILENT_IN_WASL = "۠"       # small high upright rectangular zero
HIGH_MEEM = "ۢ"            # iqlab mark
LOW_MEEM = "ۭ"             # non-izhar tanween mark
SMALL_WAW, SMALL_YEH, SMALL_HIGH_YEH = "ۥ", "ۦ", "ۧ"
SMALL_HIGH_NOON = "ۨ"
SMALL_HIGH_SEEN, SMALL_LOW_SEEN = "\u06DC", "\u06E3"
IMALA_MARK, ISHMAM_MARK, TASHIL_MARK = "\u06EA", "\u06EB", "\u06EC"

VOWEL_MARKS = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWEEN_MARKS = {FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}
MARKS = set(VOWEL_MARKS) | set(TANWEEN_MARKS) | {
    SHADDA, SUKUN, MADDAH, HAMZA_ABOVE, DAGGER_ALIF, SILENT_ALWAYS, SILENT_IN_WASL,
    HIGH_MEEM, LOW_MEEM, SMALL_HIGH_YEH, SMALL_HIGH_NOON, SMALL_HIGH_SEEN,
    SMALL_LOW_SEEN, "۪", "۫", "۬",
}

CONSONANTS: Dict[str, str] = {
    "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
    "ب": "b", "ت": "t", "ث": "θ", "ج": "ʒ", "ح": "ħ",
    "خ": "x", "د": "d", "ذ": "ð", "ر": "r", "ز": "z",
    "س": "s", "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ",
    "ظ": "ðˤ", "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q",
    "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h",
    "و": "w", "ي": "j", "ى": "j", "ة": "t",
}
ALEF, WAW, YEH, ALEF_MAKSURA, TEH_MARBUTA, LAM = "ا", "و", "ي", "ى", "ة", "ل"
BASE_LETTERS = set(CONSONANTS) | {ALEF, ALEF_WASLA, SMALL_WAW, SMALL_YEH}

# Letter classes (by phone symbol)
HEAVY = {"sˤ", "dˤ", "tˤ", "ðˤ", "x", "ɣ", "q"}          # huruf al-isti'la (khuṣṣa ḍaghṭ qiẓ)
ITBAQ = {"sˤ", "dˤ", "tˤ", "ðˤ"}
QALQALAH = {"q", "tˤ", "b", "ʒ", "d"}                    # quṭbu jad
THROAT = {"ʔ", "h", "ʕ", "ħ", "ɣ", "x"}
SUN_LETTERS = {"t", "θ", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ", "l", "n"}
LONG = {"a": "aː", "i": "iː", "u": "uː", "e": "eː"}

# Muqatta'at: letter -> (phones of its name, harakat of the madd in it)
MUQATTAAT_NAMES: Dict[str, Tuple[List[str], Optional[int]]] = {
    "ا": (["ʔ", "a", "l", "i", "f"], None),
    "ل": (["l", "aː", "m"], 6), "م": (["m", "iː", "m"], 6),
    "ص": (["sˤ", "aː", "d"], 6), "ر": (["r", "aː"], 2),
    "ك": (["k", "aː", "f"], 6), "ه": (["h", "aː"], 2),
    "ي": (["j", "aː"], 2), "ع": (["ʕ", "a", "j", "n"], 6),
    "ط": (["tˤ", "aː"], 2), "س": (["s", "iː", "n"], 6),
    "ح": (["ħ", "aː"], 2), "ق": (["q", "aː", "f"], 6),
    "ن": (["n", "uː", "n"], 6),
}
MUQATTAAT_AYAT = {(2, 1), (3, 1), (7, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1),
                  (15, 1), (19, 1), (20, 1), (26, 1), (27, 1), (28, 1), (29, 1), (30, 1),
                  (31, 1), (32, 1), (36, 1), (38, 1), (40, 1), (41, 1), (42, 1), (42, 2),
                  (43, 1), (44, 1), (45, 1), (46, 1), (50, 1), (68, 1)}


@dataclass
class Phone:
    sym: str
    kind: str                     # "C" consonant, "V" vowel
    word: int                     # word index in the ayah (0-based)
    char: int                     # char offset of the source letter in the ayah text
    letter: str = ""              # source Arabic letter
    geminate: bool = False
    tags: Set[str] = field(default_factory=set)
    # filled by rules
    nasal: bool = False           # expected nasalisation (ghunnah)
    heavy: Optional[bool] = None  # expected tafkhim (True) / tarqiq (False)
    harakat: Optional[float] = None  # expected length in harakat (vowels, ghunnah)
    deleted: bool = False         # assimilated away (idgham) -- not in the surface form

    @property
    def is_long(self) -> bool:
        return self.kind == "V" and self.sym.endswith("ː")

    def __repr__(self) -> str:  # compact debugging form
        g = ":" if self.geminate else ""
        n = "~" if self.nasal else ""
        return f"{self.sym}{g}{n}"


@dataclass
class Unit:
    """A base letter with its attached marks."""
    base: str
    marks: List[str]
    char: int
    word: int

    def has(self, m: str) -> bool:
        return m in self.marks

    @property
    def vowel(self) -> Optional[str]:
        for m in self.marks:
            if m in VOWEL_MARKS:
                return VOWEL_MARKS[m]
        return None

    @property
    def tanween(self) -> Optional[str]:
        for m in self.marks:
            if m in TANWEEN_MARKS:
                return TANWEEN_MARKS[m]
        return None

    @property
    def bare(self) -> bool:
        return not any(m in VOWEL_MARKS or m in TANWEEN_MARKS or m in (SHADDA, SUKUN, DAGGER_ALIF)
                       for m in self.marks)


# ------------------------------------------------------------------ tokenising
def tokenize(text: str) -> List[List[Unit]]:
    words: List[List[Unit]] = []
    cur: List[Unit] = []
    w = 0
    for i, ch in enumerate(text):
        if ch == " ":
            if cur:
                words.append(cur)
                cur = []
                w += 1
            continue
        if ch == TATWEEL:
            # tatweel carries a hamza (يَسْـَٔلُونَ) or extends the previous letter.
            nxt = text[i + 1:i + 4]
            if HAMZA_ABOVE in nxt:
                cur.append(Unit("\u0621", [], i, w))
            elif SMALL_HIGH_YEH in nxt and any(m in nxt for m in VOWEL_MARKS):
                # the tatweel stands for a voweled yeh (25:49, 7:196)
                cur.append(Unit(YEH, [], i, w))
                cur[-1].marks.append(SMALL_HIGH_YEH + "c")
            continue
        if ch in BASE_LETTERS:
            cur.append(Unit(ch, [], i, w))
        elif ch in MARKS:
            if ch == HAMZA_ABOVE and cur and cur[-1].base == "\u0621":
                continue
            if ch == SMALL_HIGH_YEH and cur and SMALL_HIGH_YEH + "c" in cur[-1].marks:
                continue
            if not cur:
                raise ValueError(f"mark {ch!r} at {i} with no base letter")
            cur[-1].marks.append(ch)
        else:
            raise ValueError(f"unexpected character U+{ord(ch):04X} at {i}: {text!r}")
    if cur:
        words.append(cur)
    return words


# ----------------------------------------------------------------- phonemising
@dataclass
class Utterance:
    surah: int
    ayah: int
    text: str
    words: List[str]
    phones: List[Phone]
    ibtida: bool = True
    waqf: bool = True


def _wasla_vowel(word: List[Unit]) -> str:
    """Vowel of hamzat al-wasl when starting on it (ibtida)."""
    if len(word) > 1 and word[1].base == LAM and (word[1].has(SUKUN) or word[1].bare or word[1].has(SHADDA)):
        return "a"  # definite article and the name of Allah
    # third letter of the verb: damma -> u, else i
    if len(word) > 2 and word[2].vowel == "u":
        if word[1].base == "م" and word[2].base == "ر":  # ٱمْرُؤٌا
            return "i"
        return "u"
    return "i"


def _word_phones(units: List[Unit], wi: int, initial: bool, final_waqf: bool,
                 next_starts_wasla: bool) -> List[Phone]:
    ph: List[Phone] = []

    def add(sym, kind, u, **kw):
        p = Phone(sym, kind, wi, u.char, u.base, **kw)
        ph.append(p)
        return p

    def last_vowel() -> Optional[Phone]:
        return ph[-1] if ph and ph[-1].kind == "V" else None

    def lengthen(u: Unit, tag: str):
        v = last_vowel()
        if v is None or v.is_long:
            return None
        v.sym = LONG[v.sym]
        v.tags.add(tag)
        v.tags.add("madd_tabii_base")
        v.char = u.char  # the madd letter is where a madd error is reported
        v.letter = u.base
        if MADDAH in u.marks:
            v.tags.add("maddah")
        return v

    n = len(units)
    pending: Set[str] = set()
    for k, u in enumerate(units):
        b = u.base
        is_last = k == n - 1
        prev = units[k - 1] if k else None
        nxt = units[k + 1] if k + 1 < n else None

        # ---- silent letters
        if SILENT_ALWAYS in u.marks:
            continue
        if SILENT_IN_WASL in u.marks:
            if final_waqf and is_last:
                lengthen(u, "alif_waqf")
            continue

        # ---- hamzat al-wasl
        if b == ALEF_WASLA:
            if k == 0 and initial:
                add("ʔ", "C", u, tags={"hamzat_wasl"})
                add(_wasla_vowel(units), "V", u, tags={"hamzat_wasl"})
            continue

        # ---- lam of the article before a sun letter (written bare, next has shadda)
        if b == LAM and u.bare and nxt is not None and nxt.has(SHADDA) and prev is not None \
                and prev.base in (ALEF_WASLA, ALEF) and k <= 3:
            pending.add("lam_shamsiyya")
            continue

        # ---- alif
        if b == ALEF:
            v = last_vowel()
            if MADDAH in u.marks and k == 0 and HAMZA_ABOVE not in u.marks:
                # bare آ word-initially: hamza + long a (normalised U+0622)
                add("ʔ", "C", u)
                add("aː", "V", u, tags={"maddah", "madd_badal_like"})
                continue
            if TASHIL_MARK in u.marks:
                # ءَا۬عْجَمِىٌّ : second hamza with tashil (between hamza and alif)
                add("ʔ", "C", u, tags={"tashil"})
                add("a", "V", u, tags={"tashil"})
                continue
            if v is not None and v.sym == "a" and "tanween" in v.tags:
                continue  # alif after fathatan: handled at waqf
            if v is not None and v.sym == "a":
                lengthen(u, "madd_letter")
            continue

        # ---- small waw / yeh (silah and similar)
        if b in (SMALL_WAW, SMALL_YEH):
            if u.vowel and not (is_last and final_waqf):
                # ءَاتَىٰنِۦَ ٱللَّهُ : the small yeh carries a fatha in wasl
                add("j" if b == SMALL_YEH else "w", "C", u, tags={"small_letter_voweled"})
                add(u.vowel, "V", u)
                continue
            if is_last and final_waqf:
                continue
            v = lengthen(u, "silah" if is_last else "madd_letter")
            continue

        cons = CONSONANTS[b]

        # ---- waw / yeh / alif maksura as madd letters
        if b in (WAW, YEH, ALEF_MAKSURA):
            v = last_vowel()
            if DAGGER_ALIF in u.marks and u.vowel is None:
                # ٱلصَّلَوٰةَ / عَلَىٰ : the letter is silent, dagger alif lengthens fatha
                if v is not None and v.sym in ("a", "e"):
                    lengthen(u, "madd_letter")
                    if MADDAH in u.marks:
                        ph[-1].tags.add("maddah")
                continue
            if u.vowel is None and u.tanween is None and SHADDA not in u.marks and SUKUN in u.marks:
                if v is not None and v.sym == "a":
                    add(cons, "C", u, tags={"leen"})  # شَىْءٍ / خَوْفٍ
                    continue
            if u.vowel is None and u.tanween is None and SHADDA not in u.marks and SUKUN not in u.marks:
                if v is not None and "tanween" in v.tags and b == ALEF_MAKSURA:
                    continue  # هُدًۭى : waqf form handled later
                if v is not None and ((b == WAW and v.sym == "u") or (b != WAW and v.sym == "i")):
                    lengthen(u, "madd_letter")
                    continue
                if v is not None and v.sym == "a" and b == ALEF_MAKSURA:
                    lengthen(u, "madd_letter")
                    continue
                if v is not None and v.sym == "a":
                    add(cons, "C", u, tags={"leen"})  # diphthong ay/aw
                    continue
                if SUKUN not in u.marks and v is None and ph:
                    continue
        if b == TEH_MARBUTA and is_last and final_waqf:
            add("h", "C", u, tags={"teh_marbuta_waqf"})
            continue

        # ---- ordinary consonant
        sym = cons
        if SMALL_HIGH_SEEN in u.marks and cons == "sˤ":
            sym = "s"  # يَبْصُۜطُ, بَصْۜطَةً
        p = add(sym, "C", u)
        if pending:
            p.tags |= pending
            pending = set()
        if b == LAM and SUKUN in u.marks and prev is not None and prev.base in (ALEF_WASLA, ALEF) \
                and k <= 3:
            p.tags.add("lam_qamariyya")
        if SHADDA in u.marks:
            if initial and len(ph) == 1:
                # a shaddah on the first letter of a word is written for the idgham of the
                # previous word's last letter (مِن رَّبِّهِمْ ; ثَجَّاجًا ۝ لِّنُخْرِجَ).  Starting on
                # the word there is nothing to merge, so the letter is single.
                p.tags.add("ibtida_single")
            else:
                p.geminate = True
        if u.bare and SUKUN not in u.marks:
            p.tags.add("written_bare")
        if HIGH_MEEM in u.marks:
            p.tags.add("iqlab_mark")
        if IMALA_MARK in u.marks and u.vowel is None:
            # مَجْر۪ىٰهَا : imala kubra; the following ى+dagger lengthens it
            add("e", "V", u, tags={"imala"})
        if ISHMAM_MARK in u.marks:
            p.tags.add("ishmam")
        if SMALL_LOW_SEEN in u.marks:
            p.tags.add("seen_or_sad")
        if u.vowel:
            vt = set()
            vp = add(u.vowel, "V", u, tags=vt)
            allah = (b == LAM and SHADDA in u.marks and prev is not None and prev.base == LAM
                     and nxt is not None and nxt.base == "\u0647" and DAGGER_ALIF not in u.marks
                     and SUKUN not in nxt.marks)
            if (DAGGER_ALIF in u.marks or allah) and u.vowel == "a":
                vp.sym = "aː"
                vp.tags |= {"madd_letter", "madd_tabii_base", "dagger_alif"}
                if MADDAH in u.marks:
                    vp.tags.add("maddah")
        elif DAGGER_ALIF in u.marks:
            # dagger alif directly on an unvowelled consonant (e.g. after tatweel)
            add("aː", "V", u, tags={"madd_letter", "madd_tabii_base", "dagger_alif"}
                | ({"maddah"} if MADDAH in u.marks else set()))
        if u.tanween:
            add(u.tanween, "V", u, tags={"tanween"})
            add("n", "C", u, tags={"tanween", "written_bare"} if LOW_MEEM in u.marks or HIGH_MEEM in u.marks
                else {"tanween"})
            ph[-1].char = u.char + 1      # the noon of tanween is its own sound: located at the mark
            if HIGH_MEEM in u.marks:
                ph[-1].tags.add("iqlab_mark")
        if SMALL_HIGH_NOON in u.marks:
            add("n", "C", u, tags={"written_bare", "small_noon"})
        if SMALL_HIGH_YEH in u.marks:
            lengthen(u, "silah")

    # ---- waqf (pause) form of the final word
    if final_waqf and ph:
        _apply_waqf(ph, units)
    # ---- wasl into hamzat al-wasl: final long vowel shortened, tanween takes kasra
    if not final_waqf and next_starts_wasla and ph:
        last = ph[-1]
        if last.kind == "V" and last.is_long:
            last.sym = last.sym[0]
            last.tags.add("shortened_before_sakin")
        elif last.sym == "n" and "tanween" in last.tags:
            last.tags.add("nun_wiqaya")
            ph.append(Phone("i", "V", last.word, last.char, last.letter, tags={"nun_wiqaya"}))
    return ph


def _apply_waqf(ph: List[Phone], units: List[Unit]) -> None:
    last_unit = units[-1]
    # tanween
    if len(ph) >= 2 and "tanween" in ph[-1].tags and ph[-1].sym == "n":
        vowel = ph[-2]
        del ph[-1]
        if vowel.sym == "a" and last_unit.base != TEH_MARBUTA:
            vowel.sym = "aː"
            vowel.tags |= {"madd_iwad"}
        else:
            del ph[-1]
            ph[-1].tags.add("waqf_sakin")
        return
    if ph[-1].kind == "V" and not ph[-1].is_long:
        del ph[-1]
        ph[-1].tags.add("waqf_sakin")
        return
    if ph[-1].kind == "C":
        ph[-1].tags.add("waqf_sakin")


def _muqattaat_phones(units: List[Unit], wi: int) -> List[Phone]:
    ph: List[Phone] = []
    for u in units:
        names, harakat = MUQATTAAT_NAMES[u.base]
        for s in names:
            kind = "V" if s[0] in "aiu" else "C"
            p = Phone(s, kind, wi, u.char, u.base, tags={"muqattaat"})
            if kind == "V" and s.endswith("ː"):
                p.tags.add("madd_tabii_base")
                if harakat == 6:
                    p.tags |= {"madd_lazim_harfi", "maddah"}
            if u.base == "ع" and s == "j":
                p.tags |= {"leen", "madd_leen_lazim"}
            ph.append(p)
    return ph


def _is_muqattaat_word(surah: int, ayah: int, wi: int, units: List[Unit]) -> bool:
    if (surah, ayah) not in MUQATTAAT_AYAT or wi > 0:
        return False
    return all(not any(m in VOWEL_MARKS or m in TANWEEN_MARKS or m in (SHADDA, SUKUN) for m in u.marks)
               for u in units) and all(u.base in MUQATTAAT_NAMES for u in units)


def phonemize(text: str, surah: int = 0, ayah: int = 0, ibtida: bool = True,
              waqf: bool = True, pause_after: Sequence[int] = ()) -> Utterance:
    """Phonemise one ayah (or any span), starting fresh and pausing at the end.

    ``pause_after`` lists word indices after which the reciter pauses mid-ayah;
    the paused word takes its waqf form and the next word its ibtida form.
    """
    words = tokenize(text)
    phones: List[Phone] = []
    pauses = set(pause_after)
    for wi, units in enumerate(words):
        initial = (wi == 0 and ibtida) or (wi - 1) in pauses
        final = (wi == len(words) - 1 and waqf) or wi in pauses
        if _is_muqattaat_word(surah, ayah, wi, units):
            wp = _muqattaat_phones(units, wi)
            if final and wp and wp[-1].kind == "C":
                wp[-1].tags.add("waqf_sakin")
            phones += wp
            continue
        nxt_wasla = wi + 1 < len(words) and words[wi + 1][0].base == ALEF_WASLA
        phones += _word_phones(units, wi, initial, final, nxt_wasla)
    for p in phones:
        if p.word in pauses or p.word == len(words) - 1:
            p.tags.add("pause_word") if (p.word in pauses or waqf) else None
    return Utterance(surah, ayah, text, text.split(" "), phones, ibtida, waqf)


def phone_string(phones: Sequence[Phone], surface: bool = True) -> str:
    out = []
    for p in phones:
        if surface and p.deleted:
            continue
        out.append(repr(p))
    return " ".join(out)
