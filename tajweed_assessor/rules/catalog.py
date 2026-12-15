"""The tajweed rules of Hafs ʿan ʿAsim (Shatibiyyah route) as context rules.

Sources quoted are from al-Muqaddimah al-Jazariyyah (Ibn al-Jazari) and
al-Nashr fi al-Qiraʾat al-ʿAshr (Ibn al-Jazari).  Verse text is quoted so a
teacher can check each rule against its source; locators are by chapter
(bab) rather than page, because page numbers differ between editions.

Failure modes produced by the scorer:
  too_short, too_long          duration in harakat outside the accepted range
  no_nasal, extra_nasal        nasalisation (ghunnah) missing / where none belongs
  not_heavy, not_light         tafkhim / tarqiq (F2 of the adjacent vowel)
  no_burst, vowelled_release   qalqalah missing / turned into a full vowel
  not_geminated                shadda not held
  wrong_phone                  letter or vowel replaced (posterior-based)
  no_pause, breath_in_sakt     sakt not observed / breath taken
  unmeasurable                 needs a human (e.g. ishmam is a lip gesture)
"""
from __future__ import annotations

from typing import List

from ..text.phonemizer import (HEAVY, ITBAQ, QALQALAH, THROAT, Phone, Utterance)
from .base import (JALI, KHAFI, Rule, RuleInstance, Source, is_sakin, next_consonant, nxt,
                   prv, register, vowel_after)
from .variants import (FORCED_IDGHAM, IZHAR_NOON_HURUF, MADD_LENGTHS, SAKT_POSITIONS,
                       at_position, variants_at)

J = "al-Jazariyyah"
N = "al-Nashr"
NOON_SRC = [
    Source(J, "bab ahkam al-nun al-sakina wal-tanwin",
           "وَحُكْمُ تَنْوِينٍ وَنُونٍ يُلْفَى ... إِظْهَارٌ ادْغَامٌ وَقَلْبٌ إِخْفَا"),
    Source(N, "bab ahkam al-nun al-sakina wal-tanwin"),
]
MEEM_SRC = [
    Source(J, "bab al-mim al-sakina",
           "وَأَخْفِيَنْ الْمِيمَ إِنْ تَسْكُنْ بِغُنَّةٍ لَدَى ... بَاءٍ عَلَى الْمُخْتَارِ مِنْ أَهْلِ الأَدَا"),
    Source(J, "bab al-mim al-sakina",
           "وَأَظْهِرَنْهَا عِنْدَ بَاقِي الأَحْرُفِ ... وَاحْذَرْ لَدَى وَاوٍ وَفَا أَنْ تَخْتَفِي"),
]
MADD_SRC = [
    Source(J, "bab al-madd wal-qasr",
           "وَالْمَدُّ لاَزِمٌ وَوَاجِبٌ أَتَى ... وَجَائِزٌ وَهْوَ وَقَصْرٌ ثَبَتَا"),
    Source(N, "bab al-madd wal-qasr"),
]

LEN = ["too_short", "too_long"]


def _sev(**kw):
    return dict(kw)


def _word_of(utt: Utterance, i: int, ph: List[Phone]) -> int:
    return ph[i].word


def _inst(rule_id, ph, idx, expected, measures, note="", variant=None):
    p = ph[idx[0]]
    return RuleInstance(rule_id, list(idx), p.word, p.char, expected, measures, note, variant)


# =========================================================== noon sakinah
YANMU = {"j", "n", "m", "w"}
IKHFA_LETTERS = {"t", "θ", "ʒ", "d", "ð", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ", "f", "q", "k"}


def _noon_sakin(ph, i) -> bool:
    p = ph[i]
    return p.sym == "n" and not p.geminate and not p.deleted and is_sakin(ph, i)


def apply_noon(ph: List[Phone], utt: Utterance) -> List[RuleInstance]:
    out = []
    for i, p in enumerate(ph):
        if not _noon_sakin(ph, i):
            continue
        j = next_consonant(ph, i)
        if j is None:
            continue
        c = ph[j]
        same_word = c.word == p.word
        heavy_next = c.sym in HEAVY
        if c.sym in THROAT:
            p.nasal = True
            p.harakat = None
            out.append(_inst("noon_izhar", ph, [i], {"ghunnah_extended": False}, ["nasal_duration"]))
        elif c.sym in YANMU:
            if (same_word and c.sym in ("j", "w")) or (c.sym == "w" and at_position(
                    IZHAR_NOON_HURUF, utt.surah, utt.ayah, utt.words, p.word)):
                out.append(_inst("noon_izhar_mutlaq", ph, [i], {"ghunnah_extended": False},
                                 ["nasal_duration"]))
                continue
            p.deleted = True
            c.geminate = True
            c.nasal = True
            c.harakat = 2
            out.append(_inst("noon_idgham_ghunnah", ph, [i, j],
                             {"harakat": MADD_LENGTHS["ghunnah"], "nasal": True, "geminate": True},
                             ["nasal_duration", "nasalisation"]))
        elif c.sym in ("l", "r"):
            if at_position(SAKT_POSITIONS, utt.surah, utt.ayah, utt.words, p.word):
                out.append(_inst("noon_izhar_sakt", ph, [i], {"pause_after": True}, ["pause"]))
                continue
            p.deleted = True
            c.geminate = True
            c.nasal = False
            out.append(_inst("noon_idgham_no_ghunnah", ph, [i, j], {"nasal": False, "geminate": True},
                             ["nasalisation", "gemination"]))
        elif c.sym == "b":
            p.sym = "m"
            p.nasal = True
            p.harakat = 2
            out.append(_inst("noon_iqlab", ph, [i], {"harakat": MADD_LENGTHS["ghunnah"], "nasal": True,
                                                     "labial": True},
                             ["nasal_duration", "nasalisation"]))
        elif c.sym in IKHFA_LETTERS:
            p.sym = "ŋ"
            p.nasal = True
            p.harakat = 2
            p.heavy = heavy_next
            out.append(_inst("noon_ikhfa", ph, [i], {"harakat": MADD_LENGTHS["ghunnah"], "nasal": True,
                                                     "heavy": heavy_next},
                             ["nasal_duration", "nasalisation"]))
    return out


register(Rule("noon_izhar", "Izhar halqi of noon sakinah/tanween", "إظهار حلقي", NOON_SRC
              + [Source(J, "", "فَعِنْدَ حَرْفِ الْحَلْقِ أَظْهِرْ")],
              _sev(ghunnah_extended=KHAFI, wrong_phone=JALI), apply_noon,
              positive=[(1, 7, 2)], order=10))
register(Rule("noon_izhar_mutlaq", "Izhar mutlaq (dunya, bunyan, sinwan, qinwan; Ya-Sin/Nun)",
              "إظهار مطلق", NOON_SRC + [Source(J, "", "إِلاَّ بِكِلْمَةٍ كَدُنْيَا عَنْوَنُوا")],
              _sev(ghunnah_extended=KHAFI, extra_nasal=KHAFI), lambda ph, u: [], order=11))
register(Rule("noon_idgham_ghunnah", "Idgham with ghunnah", "إدغام بغنة",
              NOON_SRC + [Source(J, "", "وَأَدْغِمَنْ بِغُنَّةٍ فِي يُومِنُ")],
              _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI, not_geminated=KHAFI),
              lambda ph, u: [], positive=[(11, 42, 11)], order=12))
register(Rule("noon_idgham_no_ghunnah", "Idgham without ghunnah (lam, ra)", "إدغام بلا غنة",
              NOON_SRC + [Source(J, "", "وَادَّغِمْ ... فِي اللاَّمِ وَالرَّا لاَ بِغُنَّةٍ لَزِمْ")],
              _sev(extra_nasal=KHAFI, not_geminated=KHAFI), lambda ph, u: [], order=13))
register(Rule("noon_iqlab", "Iqlab", "إقلاب",
              NOON_SRC + [Source(J, "", "وَالْقَلْبُ عِنْدَ الْبَا بِغُنَّةٍ")],
              _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI, wrong_phone=KHAFI),
              lambda ph, u: [], order=14))
register(Rule("noon_ikhfa", "Ikhfa haqiqi", "إخفاء حقيقي",
              NOON_SRC + [Source(J, "", "كَذَا الاِخْفَا لَدَى بَاقِي الْحُرُوفِ أُخِذَا")],
              _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI, wrong_phone=KHAFI,
                   not_heavy=KHAFI, not_light=KHAFI),
              lambda ph, u: [], positive=[(5, 109, 12)], order=15))
register(Rule("noon_izhar_sakt", "Sakt blocks idgham (man raq)", "سكت يمنع الإدغام",
              NOON_SRC, _sev(no_pause=KHAFI), lambda ph, u: [], order=16))


# =========================================================== meem sakinah
def apply_meem(ph: List[Phone], utt: Utterance) -> List[RuleInstance]:
    out = []
    for i, p in enumerate(ph):
        if p.sym != "m" or p.geminate or p.deleted or not is_sakin(ph, i):
            continue
        j = next_consonant(ph, i)
        if j is None:
            continue
        c = ph[j]
        if c.sym == "b":
            p.nasal, p.harakat = True, 2
            out.append(_inst("meem_ikhfa_shafawi", ph, [i], {"harakat": [2], "nasal": True},
                             ["nasal_duration", "nasalisation"]))
        elif c.sym == "m":
            p.deleted = True
            c.geminate, c.nasal, c.harakat = True, True, 2
            out.append(_inst("meem_idgham_mithlayn", ph, [i, j], {"harakat": [2], "nasal": True,
                                                                  "geminate": True},
                             ["nasal_duration", "nasalisation"]))
        else:
            out.append(_inst("meem_izhar_shafawi", ph, [i], {"ghunnah_extended": False},
                             ["nasal_duration"],
                             note="take care before waw and fa" if c.sym in ("w", "f") else ""))
    return out


register(Rule("meem_ikhfa_shafawi", "Ikhfa shafawi", "إخفاء شفوي", MEEM_SRC,
              _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI), apply_meem, order=20))
register(Rule("meem_idgham_mithlayn", "Idgham mithlayn saghir (meem)", "إدغام مثلين صغير",
              MEEM_SRC, _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI, not_geminated=KHAFI),
              lambda ph, u: [], order=21))
register(Rule("meem_izhar_shafawi", "Izhar shafawi", "إظهار شفوي", MEEM_SRC,
              _sev(ghunnah_extended=KHAFI), lambda ph, u: [], order=22))


# ====================================== idgham of other letters (written shadda)
def apply_idgham_other(ph: List[Phone], utt: Utterance) -> List[RuleInstance]:
    """Mithlayn / mutajanisayn / mutaqaribayn: a bare sakin letter before a shadda."""
    out = []
    for i, p in enumerate(ph):
        if p.kind != "C" or p.deleted or p.sym in ("n", "m", "ŋ") or "written_bare" not in p.tags:
            continue
        j = nxt(ph, i)
        if j is None or ph[j].kind != "C" or not ph[j].geminate:
            continue
        c = ph[j]
        if p.sym == "tˤ" and c.sym == "t":   # بَسَطتَ / أَحَطتُ / فَرَّطتُ : incomplete
            p.tags.add("itbaq_retained")
            out.append(_inst("idgham_naqis_ta", ph, [i, j], {"heavy": True, "burst": False},
                             ["f2", "burst"]))
            continue
        p.deleted = True
        kind = "mithlayn" if p.sym == c.sym else "mutajanisayn_mutaqaribayn"
        out.append(_inst("idgham_" + kind, ph, [i, j], {"geminate": True}, ["gemination", "burst"]))
    return out


register(Rule("idgham_mithlayn", "Idgham of identical letters", "إدغام المثلين",
              [Source(J, "bab al-idgham", "وَأَوَّلَيْ مِثْلٍ وَجِنْسٍ إِنْ سَكَنْ ... أَدْغِمْ كَقُلْ رَبِّ وَبَلْ لاَ وَأَبِنْ")],
              _sev(not_geminated=KHAFI, vowelled_release=JALI), apply_idgham_other, order=5))
register(Rule("idgham_mutajanisayn_mutaqaribayn", "Idgham of related letters (e.g. qad tabayyana, "
              "yalhath dhalik, irkab maʿana, qul rabbi)", "إدغام المتجانسين والمتقاربين",
              [Source(J, "bab al-idgham", "وَأَوَّلَيْ مِثْلٍ وَجِنْسٍ إِنْ سَكَنْ ... أَدْغِمْ")],
              _sev(not_geminated=KHAFI, vowelled_release=JALI, no_burst=KHAFI),
              lambda ph, u: [], order=6))
register(Rule("idgham_naqis_ta", "Incomplete idgham of ta into ta (basatta)", "إدغام ناقص",
              [Source(N, "bab al-idgham al-saghir")], _sev(not_heavy=KHAFI), lambda ph, u: [], order=7))


# ===================================================== ghunnah mushaddadah
def apply_ghunnah_shadda(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.sym in ("n", "m") and p.geminate and not p.deleted and p.harakat is None:
            p.nasal, p.harakat = True, 2
            out.append(_inst("ghunnah_mushaddadah", ph, [i], {"harakat": [2], "nasal": True},
                             ["nasal_duration", "nasalisation"]))
    return out


register(Rule("ghunnah_mushaddadah", "Ghunnah of mushaddad noon and meem", "غنة النون والميم المشددتين",
              [Source(J, "", "وَأَظْهِرِ الْغُنَّةَ مِنْ نُونٍ وَمِنْ ... مِيمٍ إِذَا مَا شُدِّدَا")],
              _sev(too_short=KHAFI, too_long=KHAFI, no_nasal=KHAFI, not_geminated=JALI),
              apply_ghunnah_shadda, positive=[(5, 109, 11)], order=30))


# ===================================================================== madd
def _madd_type(ph, i, utt):
    p = ph[i]
    if "madd_lazim_harfi" in p.tags:
        return "madd_lazim_harfi"
    if "madd_iwad" in p.tags:
        return "madd_iwad"
    if "imala" in p.tags:
        return "madd_tabii"
    j = nxt(ph, i)
    if j is None:
        return "madd_tabii"
    c = ph[j]
    if c.sym == "ʔ" and "tashil" not in c.tags:
        if c.word == p.word and "silah" not in p.tags:
            return "madd_muttasil_waqf" if (nxt(ph, j) is None or
                                            (nxt(ph, j) is not None and nxt(ph, nxt(ph, j)) is None
                                             and "waqf_sakin" in ph[j].tags)) else "madd_muttasil"
        if c.word != p.word:
            return "madd_silah_kubra" if "silah" in p.tags else "madd_munfasil"
    if c.kind == "C" and c.word == p.word and (c.geminate or (is_sakin(ph, j) and "waqf_sakin" not in c.tags)):
        if p.word < len(utt.words) and utt.words[p.word].startswith("ءَآل"):
            return "madd_farq"
        return "madd_lazim_kalimi"
    if c.kind == "C" and "waqf_sakin" in c.tags and nxt(ph, j) is None:
        return "madd_arid"
    if "silah" in p.tags:
        return "madd_silah_sughra"
    q = prv(ph, i)
    if q is not None and ph[q].sym == "ʔ" and "hamzat_wasl" not in ph[q].tags and "madd_letter" in p.tags:
        return "madd_badal"
    return "madd_tabii"


MADD_SEVERITY = {
    "madd_tabii": _sev(too_short=JALI, too_long=KHAFI),
    "madd_badal": _sev(too_short=JALI, too_long=KHAFI),
    "madd_iwad": _sev(too_short=JALI, too_long=KHAFI),
    "madd_silah_sughra": _sev(too_short=JALI, too_long=KHAFI),
    "madd_muttasil": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=JALI),
    "madd_muttasil_waqf": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=JALI),
    "madd_munfasil": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=KHAFI),
    "madd_silah_kubra": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=KHAFI),
    "madd_lazim_kalimi": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=JALI),
    "madd_lazim_harfi": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=JALI),
    "madd_leen_lazim": _sev(too_short=KHAFI, too_long=KHAFI),
    "madd_farq": _sev(too_short=KHAFI, too_long=KHAFI, too_short_severe=JALI),
    "madd_arid": _sev(too_short=KHAFI, too_long=KHAFI),
    "madd_leen_arid": _sev(too_short=KHAFI, too_long=KHAFI),
}
MADD_NAMES = {
    "madd_tabii": ("Natural madd", "المد الطبيعي"),
    "madd_badal": ("Madd badal", "مد البدل"),
    "madd_iwad": ("Madd ʿiwad (pause on fathatan)", "مد العوض"),
    "madd_silah_sughra": ("Madd silah sughra", "مد الصلة الصغرى"),
    "madd_muttasil": ("Madd wajib muttasil", "المد الواجب المتصل"),
    "madd_muttasil_waqf": ("Madd muttasil at the pause", "المد المتصل عند الوقف"),
    "madd_munfasil": ("Madd jaʾiz munfasil", "المد الجائز المنفصل"),
    "madd_silah_kubra": ("Madd silah kubra", "مد الصلة الكبرى"),
    "madd_lazim_kalimi": ("Madd lazim kalimi", "المد اللازم الكلمي"),
    "madd_lazim_harfi": ("Madd lazim harfi", "المد اللازم الحرفي"),
    "madd_leen_lazim": ("Madd leen lazim (ʿayn)", "مد اللين اللازم"),
    "madd_farq": ("Madd al-farq", "مد الفرق"),
    "madd_arid": ("Madd ʿarid lil-sukun", "المد العارض للسكون"),
    "madd_leen_arid": ("Madd leen ʿarid", "مد اللين العارض"),
}


def apply_madd(ph: List[Phone], utt: Utterance) -> List[RuleInstance]:
    out = []
    for i, p in enumerate(ph):
        if p.deleted:
            continue
        if p.kind == "V" and p.is_long:
            t = _madd_type(ph, i, utt)
            lengths = list(MADD_LENGTHS[t])
            var = None
            for v in variants_at(utt.surah, utt.ayah, utt.words, p.word):
                if v.id in ("farq_tashil", "alif_lam_mim_wasl") and t in ("madd_farq", "madd_lazim_harfi",
                                                                         "madd_lazim_kalimi"):
                    if v.applies_in == "wasl" and utt.waqf and p.word == len(utt.words) - 1:
                        continue
                    var = v.id
                    if v.id == "alif_lam_mim_wasl" and p is ph[-2]:
                        lengths = [6, 2]
            p.harakat = lengths[0] if len(lengths) == 1 else None
            out.append(_inst(t, ph, [i], {"harakat": lengths}, ["duration"], variant=var))
        elif p.kind == "C" and ({"leen", "madd_leen_lazim"} & p.tags):
            q = prv(ph, i)
            j = nxt(ph, i)
            if "madd_leen_lazim" in p.tags:
                out.append(_inst("madd_leen_lazim", ph, [q, i], {"harakat": [4, 6]}, ["duration"],
                                 variant="ayn_leen"))
            elif j is not None and "waqf_sakin" in ph[j].tags and nxt(ph, j) is None and q is not None:
                out.append(_inst("madd_leen_arid", ph, [q, i], {"harakat": [2, 4, 6]}, ["duration"]))
    return out


_first = True
for _t, _sv in MADD_SEVERITY.items():
    register(Rule(_t, MADD_NAMES[_t][0], MADD_NAMES[_t][1], MADD_SRC, _sv,
                  apply_madd if _first else (lambda ph, u: []), order=40))
    _first = False


def _in_leen_madd(ph, i) -> bool:
    """The short vowel i is the first half of a madd leen (lazim, or ʿarid at a pause): its
    length belongs to that madd and is not tested as a short vowel."""
    j = nxt(ph, i)
    if j is None or ph[j].kind != "C":
        return False
    if "madd_leen_lazim" in ph[j].tags:
        return True
    if "leen" not in ph[j].tags:
        return False
    k = nxt(ph, j)
    return k is not None and "waqf_sakin" in ph[k].tags and nxt(ph, k) is None


def apply_short_vowels(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.kind == "V" and not p.is_long and not p.deleted:
            measures = ["phone_identity"] if _in_leen_madd(ph, i) else ["duration", "phone_identity"]
            out.append(_inst("short_vowel", ph, [i], {"harakat": [1]}, measures))
    return out


register(Rule("short_vowel", "Short vowel kept short (no added madd), correct haraka",
              "ضبط الحركات", [Source(N, "muqaddimat al-tajwid: al-lahn al-jali")],
              _sev(too_long=JALI, wrong_phone=JALI), apply_short_vowels, order=45))


# =============================================================== gemination
def apply_gemination(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.kind == "C" and p.geminate and not p.deleted and not p.nasal:
            out.append(_inst("shaddah", ph, [i], {"geminate": True}, ["gemination"]))
    return out


register(Rule("shaddah", "Shadda held (gemination)", "إعطاء الشدة حقها",
              [Source(N, "al-lahn al-jali: tark al-tashdid")], _sev(not_geminated=JALI),
              apply_gemination, order=50))


# ================================================================= qalqalah
def apply_qalqalah(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.sym not in QALQALAH or p.deleted:
            continue
        if not (is_sakin(ph, i) or ("waqf_sakin" in p.tags and nxt(ph, i) is None)):
            continue
        j = nxt(ph, i)
        if j is not None and ph[j].kind == "C" and ph[j].geminate and "written_bare" in p.tags:
            continue  # merged by idgham
        kubra = j is None
        out.append(_inst("qalqalah_kubra" if kubra else "qalqalah_sughra", ph, [i],
                         {"burst": True}, ["burst"]))
    return out


QALQ_SRC = [Source(J, "bab al-sifat", "وَبَيِّنَنْ مُقَلْقَلاً إِنْ سَكَنَا ... وَإِنْ يَكُنْ فِي الْوَقْفِ كَانَ أَبْيَنَا")]
register(Rule("qalqalah_sughra", "Qalqalah (mid-word / wasl)", "قلقلة صغرى", QALQ_SRC,
              _sev(no_burst=KHAFI, vowelled_release=JALI), apply_qalqalah, order=60))
register(Rule("qalqalah_kubra", "Qalqalah at the pause", "قلقلة كبرى", QALQ_SRC,
              _sev(no_burst=KHAFI, vowelled_release=JALI), lambda ph, u: [], order=61))


# ===================================================== tafkhim and tarqiq
def apply_heavy(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.kind == "C" and p.sym in HEAVY and not p.deleted:
            p.heavy = True
            sev_id = "tafkhim_itbaq" if p.sym in ITBAQ else "tafkhim_istila"
            out.append(_inst(sev_id, ph, [i], {"heavy": True}, ["f2"]))
    return out


TAF_SRC = [Source(J, "bab al-tafkhim wal-tarqiq",
                  "وَحَرْفَ الاِسْتِعْلاَءِ فَخِّمْ وَاخْصُصَا ... الاِطْبَاقَ أَقْوَى نَحْوُ قَالَ وَالْعَصَا")]
register(Rule("tafkhim_itbaq", "Tafkhim of sad, dad, ta, za (itbaq)", "تفخيم حروف الإطباق", TAF_SRC,
              _sev(not_heavy=JALI), apply_heavy, order=70))
register(Rule("tafkhim_istila", "Tafkhim of kha, ghayn, qaf", "تفخيم حروف الاستعلاء", TAF_SRC,
              _sev(not_heavy=KHAFI), lambda ph, u: [], order=71))


def _ra_heavy(ph, i, utt):
    """Context rule for ra (al-Jazariyyah, bab al-ra'at)."""
    v = vowel_after(ph, i)
    if v is not None:
        s = ph[v].sym
        return not (s.startswith("i") or s.startswith("e"))
    # sakin ra: look back
    q = prv(ph, i)
    if q is None:
        return True
    if ph[q].kind == "C":
        if "leen" in ph[q].tags and ph[q].sym == "j":
            return False                      # خَيْرْ / قَدِيرْ (pause after ya)
        if ph[q].sym in HEAVY:
            return None                       # مِصْرْ / ٱلْقِطْرْ : both read (variants table)
        q = prv(ph, q)                        # pause: skip one sakin letter (ٱلذِّكْرْ)
        if q is None:
            return True
    pv = ph[q]
    if pv.kind == "V" and pv.sym.startswith("i") and "hamzat_wasl" not in pv.tags \
            and pv.word == ph[i].word:
        j = next_consonant(ph, i)
        if j is not None and ph[j].sym in HEAVY and ph[j].word == ph[i].word:
            return True                       # قِرْطَاسٍ, فِرْقَةٍ, مِرْصَادًا
        return False
    if pv.kind == "V" and pv.sym == "iː":
        return False
    return True


def apply_ra(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.sym != "r" or p.deleted:
            continue
        h = _ra_heavy(ph, i, utt)
        vs = [v.id for v in variants_at(utt.surah, utt.ayah, utt.words, p.word)
              if v.id in ("firq_ra", "ra_waqf_both")]
        if vs and not (vs == ["ra_waqf_both"] and not ("waqf_sakin" in p.tags)):
            exp = {"heavy": [True, False]}
            var = vs[0]
        elif h is None:
            exp, var = {"heavy": [True, False]}, None
        else:
            exp, var = {"heavy": h}, None
            p.heavy = h
        out.append(_inst("ra_tafkhim_tarqiq", ph, [i], exp, ["f2"], variant=var))
    return out


register(Rule("ra_tafkhim_tarqiq", "Ra: tafkhim or tarqiq by context", "أحكام الراء",
              [Source(J, "bab al-raʾat", "وَرَقِّقِ الرَّاءَ إِذَا مَا كُسِرَتْ ... كَذَاكَ بَعْدَ الْكَسْرِ حَيْثُ سَكَنَتْ"),
               Source(J, "bab al-raʾat", "إِنْ لَمْ تَكُنْ مِنْ قَبْلِ حَرْفِ اسْتِعْلاَ ... أَوْ كَانَتِ الْكَسْرَةُ لَيْسَتْ أَصْلاَ"),
               Source(N, "bab al-raʾat")],
              _sev(not_heavy=KHAFI, not_light=KHAFI), apply_ra, order=72))


def apply_lam_jalalah(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.sym != "l" or not p.geminate or p.deleted:
            continue
        v = vowel_after(ph, i)
        if v is None or ph[v].sym != "aː":
            continue
        h = nxt(ph, v)
        if h is None or ph[h].sym != "h":
            continue
        w = utt.words[p.word] if p.word < len(utt.words) else ""
        if "لله" not in w.replace("ّ", "").replace("َ", "").replace("ٰ", "") \
                .replace("ـ", "").replace("ِ", "").replace("ُ", "").replace("ْ", ""):
            continue
        q = prv(ph, i)
        heavy = not (q is not None and ph[q].kind == "V" and ph[q].sym.startswith("i"))
        p.heavy = heavy
        out.append(_inst("lam_jalalah", ph, [i, v], {"heavy": heavy}, ["f2"]))
    return out


register(Rule("lam_jalalah", "Lam of the name of Allah", "لام لفظ الجلالة",
              [Source(J, "bab al-lamat", "وَفَخِّمِ اللاَّمَ مِنِ اسْمِ اللهِ ... عَنْ فَتْحٍ اوْ ضَمٍّ كَعَبْدُ اللهِ")],
              _sev(not_heavy=KHAFI, not_light=KHAFI), apply_lam_jalalah, positive=[(1, 1, 1)], order=73))


# ============================================== lam of the article, hamzat wasl
def apply_lam_article(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if "lam_shamsiyya" in p.tags:
            out.append(_inst("lam_shamsiyya", ph, [i], {"geminate": True, "lam_absent": True},
                             ["gemination", "phone_identity"]))
        elif "lam_qamariyya" in p.tags:
            out.append(_inst("lam_qamariyya", ph, [i], {"lam_present": True}, ["phone_identity"]))
    return out


register(Rule("lam_shamsiyya", "Lam of the article assimilated (sun letters)", "اللام الشمسية",
              [Source(N, "bab lam al-taʿrif")], _sev(wrong_phone=JALI, not_geminated=JALI),
              apply_lam_article, order=8))
register(Rule("lam_qamariyya", "Lam of the article pronounced (moon letters)", "اللام القمرية",
              [Source(N, "bab lam al-taʿrif")], _sev(wrong_phone=JALI), lambda ph, u: [], order=9))


def apply_hamzat_wasl(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if p.kind == "V" and "hamzat_wasl" in p.tags:
            out.append(_inst("hamzat_wasl_ibtida", ph, [i], {"vowel": p.sym}, ["phone_identity"]))
    return out


register(Rule("hamzat_wasl_ibtida", "Vowel of hamzat al-wasl when starting", "همزة الوصل في الابتداء",
              [Source(N, "bab hamzat al-wasl")], _sev(wrong_phone=JALI), apply_hamzat_wasl, order=3))


# ===================================================== articulation (makharij)
def apply_makharij(ph, utt):
    # the hidden noon (ikhfa) is not a letter of its own: how it sounds is the ikhfa rule's business
    return [_inst("makharij", ph, [i], {"phone": p.sym}, ["phone_identity"])
            for i, p in enumerate(ph) if p.kind == "C" and not p.deleted and p.sym != "ŋ"]


register(Rule("makharij", "Each letter from its articulation point (no substitution)",
              "إخراج الحروف من مخارجها",
              [Source(J, "bab makharij al-huruf", "مَخَارِجُ الْحُرُوفِ سَبْعَةَ عَشَرْ")],
              _sev(wrong_phone=JALI), apply_makharij, order=90))


# =================================================== sakt and special words
def apply_sakt(ph, utt):
    out = []
    for s, a, sk in SAKT_POSITIONS:
        if (utt.surah, utt.ayah) != (s, a):
            continue
        for wi, w in enumerate(utt.words):
            from .variants import skeleton
            if skeleton(w) == sk and not (utt.waqf and wi == len(utt.words) - 1):
                idx = [i for i, p in enumerate(ph) if p.word == wi and not p.deleted]
                out.append(_inst("sakt", ph, [idx[-1]], {"pause_after": True, "breath": False}, ["pause"]))
    return out


register(Rule("sakt", "Obligatory sakt for Hafs (Shatibiyyah)", "السكت",
              [Source("al-Shatibiyyah", "bab al-sakt (Hafs: ʿiwaja, marqadina, man raq, bal ran)")],
              _sev(no_pause=KHAFI, breath_in_sakt=KHAFI), apply_sakt, order=95))


def apply_specials(ph, utt):
    out = []
    for i, p in enumerate(ph):
        if "imala" in p.tags:
            out.append(_inst("imala", ph, [i], {"imala": True}, ["f2", "duration"]))
        if "ishmam" in p.tags:
            out.append(_inst("ishmam_rawm", ph, [i], {"ishmam_or_rawm": True}, ["unmeasurable"],
                             note="ishmam is a lip gesture; needs a human or video", variant="tamanna_ishmam"))
        if "tashil" in p.tags and p.kind == "C":
            out.append(_inst("tashil", ph, [i], {"glottal_stop": False}, ["glottal_closure"]))
    return out


register(Rule("imala", "Imala kubra in majraha (Hud 41)", "الإمالة", [Source("al-Shatibiyyah", "Surat Hud")],
              _sev(wrong_phone=JALI), apply_specials, order=96))
register(Rule("ishmam_rawm", "Ishmam or rawm in taʾmanna (Yusuf 11)", "الإشمام", [Source("al-Shatibiyyah", "Surat Yusuf")],
              _sev(unmeasurable=KHAFI), lambda ph, u: [], order=97))
register(Rule("tashil", "Tashil in aʾaʿjamiyy (Fussilat 44)", "التسهيل", [Source("al-Shatibiyyah", "Surat Fussilat")],
              _sev(wrong_phone=JALI), lambda ph, u: [], order=98))
