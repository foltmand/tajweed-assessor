"""Phoneme-mismatch detector: a second, independent way of finding errors.

The acoustic path (``acoustics`` + ``scoring``) measures each rule instance and
compares the value with certified reciters.  This module instead asks the CTC
model what it *heard*, written in the Quran phonetic script, and compares that
string with the script the text requires.  It is the approach of the Quran
Muʿallim / quran-transcript pipeline (and of the Tajweed Mufti server, which
runs it), rebuilt here from the open sources:

1. greedy CTC decoding of the ``phonemes`` head of obadx/muaalem-model-v3_2
   (the same log-posteriors the aligner already computed, so no extra model pass);
2. the expected script from ``quran_transcript.quran_phonetizer`` (MIT) with
   Hafs ``MoshafAttributes``;
3. ``quran_transcript.explain_error`` aligns the two strings and explains each
   difference as a tajweed, tashkeel (vowel) or letter error, with the expected
   and heard length for madd and ghunnah (in harakat, counted as repeated
   symbols);
4. each difference is mapped to this module's rule id, word and letter, and
   judged against what the Shatibiyyah route permits *for this module's rule
   instance*.  The server, by contrast, accepts exactly one length (for
   example munfasil 4 only); ``strict=True`` reproduces that behaviour.

Lengths here are whole counts of a symbol, so they complement the acoustic
duration measure: the model's count is robust to tempo, while the measured
duration is finer but depends on the aligner's boundaries.

``quran-transcript`` is an optional dependency (``pip install -e .[phonemes]``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rules import REGISTRY, Analysis, RuleInstance

# quran-transcript TajweedRuleType name -> candidate rule ids of this module (first match in the word wins)
TAJWEED_TO_RULES: Dict[str, Tuple[str, ...]] = {
    "NORMAL_MADD": ("madd_tabii", "madd_badal", "madd_iwad", "madd_silah_sughra"),
    "ELEWAD_MADD": ("madd_iwad", "madd_tabii"),
    "MONFASEL_MADD": ("madd_munfasil", "madd_silah_kubra"),
    "MOTTASEL_MADD": ("madd_muttasil", "madd_muttasil_waqf"),
    "LAZIM_MADD": ("madd_lazim_kalimi", "madd_lazim_harfi", "madd_farq", "madd_leen_lazim"),
    "LEEN_MADD": ("madd_leen_arid", "madd_leen_lazim"),
    "AARED_MADD": ("madd_arid", "madd_leen_arid"),
    "IZHAR_NOON": ("noon_izhar", "noon_izhar_mutlaq"),
    "IDGHAM_GONNAH_NOON": ("noon_idgham_ghunnah",),
    "IQLAB_NOON": ("noon_iqlab",),
    "IKHFAA_NOON": ("noon_ikhfa",),
    "IZHAR_MEEM": ("meem_izhar_shafawi",),
    "IDGHAM_MEEM": ("meem_idgham_mithlayn",),
    "IKHFAA_MEEM": ("meem_ikhfa_shafawi",),
    "MOSHADAD_NOON": ("ghunnah_mushaddadah",),
    "MOSHADAD_MEEM": ("ghunnah_mushaddadah",),
    "IDGHAM_KAMEL": ("idgham_mutajanisayn_mutaqaribayn", "idgham_mithlayn", "noon_idgham_no_ghunnah"),
    "IDGHAM_NAQIS": ("idgham_naqis_ta",),
    "TASHDEED": ("shaddah", "lam_shamsiyya", "idgham_mithlayn"),
    "QALQALAH": ("qalqalah_kubra", "qalqalah_sughra"),
    "TASHEEL": ("tashil",),
}
MADD_RULES = {r for k, v in TAJWEED_TO_RULES.items() if k.endswith("_MADD") for r in v}
NASAL_RULES = {"noon_ikhfa", "noon_iqlab", "meem_ikhfa_shafawi", "noon_idgham_ghunnah", "meem_idgham_mithlayn",
               "ghunnah_mushaddadah"}
LETTER_RULES = {"makharij", "short_vowel"}   # letter / vowel substitutions (switched by ``letters``)
MADD_CHARS = set("اۦۥ")
NASAL_CHAR = "ں"
QALQALAH_CHAR = "ڇ"


# Fitted on the tuning ayat only (validation/phoneme_tune.py); see docs/VALIDATION.md.
# Fitted on the tuning ayat only (1:1-7, 2:1-5; 8 reciters x 12 ayat) with
# validation/phoneme_tune.py: the smallest tolerance on a 0.5-harakah grid that gives zero
# reciter flags.  Short and long sides are separate: reciters hold a natural madd longer
# where they pause (e.g. فِيهِ in 2:2), which needs 2 harakat of room on the long side in teacher
# mode; nothing on the short side needed any.  Letter and vowel substitutions stay off in
# both modes: they raised 12 flags on the tuning reciters (model noise such as هِ heard as ه).
DEFAULT_TOL: Dict[str, Dict[str, float]] = {
    "teacher": {"madd_short": 0.0, "madd_long": 2.0, "nasal_short": 0.0, "nasal_long": 0.0},
    "learner": {"madd_short": 0.0, "madd_long": 0.0, "nasal_short": 0.0, "nasal_long": 0.0},
}
DEFAULT_LETTERS: Dict[str, bool] = {"teacher": False, "learner": False}
# Ikhfa read as a clear noon (izhar): share of the plain-noon posterior in the aligned ikhfa
# segment, P(ن) / (P(ن) + P(ں)).  OFF by default (empty): on 20 unseen EveryAyah reciters, a
# limit of 1e-5 flagged 47 of 113 correct ikhfa readings (1e-4: 21, 1e-3: 8; mostly noon before
# shin, «مِن شَرِّ»), and only a limit that removes all QDAT gain (0.1) spared them.  Pass
# ikhfa_max={"teacher": limit} to experiment; see docs/VALIDATION.md.
IKHFA_PLAIN_NOON_MAX: Dict[str, float] = {}
# The same share, used only at the places that have a limit of their own: (surah, ayah, 0-based
# word) -> limit.  A limit is set from certified readings of that very word and tested on reciters
# and learners it was not set on.  Teacher mode only (a clear noon in place of an ikhfa is a lahn
# khafi).  One place today, «أَنتَ» in 5:109.  The limit is the module's margin rule on the logit of
# the share over 46 certified readings (highest 0.0011).  Tested once on readings it was not set
# on: 22 more certified readings (highest 0.011), 30 readings of reserve reciters (highest 0.0002)
# and 21 learner clips that two annotations call correct stay below it, and all 16 short clear
# noons of unseen learners are above it (lowest 0.44).  See docs/IKHFA_HELD_NOON.md.
# It does not see a clear noon that is held as long as an ikhfa: the model writes that as ں.
IKHFA_PLAIN_NOON_AT: Dict[Tuple[int, int, int], float] = {(5, 109, 12): 0.0296}


@dataclass
class PhonemeFinding:
    rule_id: str
    word: int                   # word index in the ayah (0-based)
    char: int                   # char offset in this module's ayah text (of the rule instance), -1 if none
    phone_idx: List[int]        # this module's phones for the instance (for timing), may be empty
    failure: str
    lahn: str
    error_type: str             # quran-transcript: tajweed | tashkeel | normal
    expected_ph: str
    heard_ph: str
    expected_len: Optional[float]
    heard_len: Optional[float]
    permitted: Optional[List[float]]


def greedy_decode(logp: np.ndarray, inv_vocab: Dict[int, str], blank: int = 0) -> str:
    """Best path through the CTC posteriors, repeats merged and blanks removed."""
    ids = np.asarray(logp).argmax(-1)
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(inv_vocab.get(i, ""))
        prev = i
    s = "".join(out)
    return " ".join(s.split())


@lru_cache(maxsize=None)
def _moshaf(**kw):
    from quran_transcript.phonetics.moshaf_attributes import MoshafAttributes
    base = dict(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4,
                madd_aared_len=4)
    base.update(kw)
    return MoshafAttributes(**base)


@lru_cache(maxsize=512)
def reference_script(surah: int, ayah: int, w0: int, w1: int, moshaf_items: Tuple = ()):
    """(uthmani span, QuranPhoneticScriptOutput) for words [w0, w1) of an ayah (quran-transcript text)."""
    from quran_transcript import Aya, quran_phonetizer
    words = Aya(surah, ayah).get().uthmani_words
    text = " ".join(words[w0:w1])
    return text, quran_phonetizer(text, _moshaf(**dict(moshaf_items)))


def _locate(ref: str, expected: str, hint: int) -> int:
    """Index in ``ref`` of the expected group nearest ``hint``.

    quran-transcript's ``ph_pos`` can point one group early (seen for ghunnah and ikhfa
    groups), which would attribute the error to the previous word, so the position is
    re-anchored on the expected text itself."""
    exp = expected.strip()
    if not exp:
        return hint
    best, i = None, ref.find(exp)
    while i >= 0:
        if best is None or abs(i - hint) < abs(best - hint):
            best = i
        i = ref.find(exp, i + 1)
    return hint if best is None else best


HARAKAT_MARKS = set("َُِ۪")


def _core(group: str) -> str:
    return "".join(c for c in group if c not in HARAKAT_MARKS and not c.isspace())


def _run_lengths(expected: str, heard: str) -> Tuple[Optional[float], Optional[float]]:
    """Expected and heard length in harakat of a held sound, counted in the script:
    a madd letter once per harakah, the ikhfa nasal ں 3 times for 2 harakat, and a
    mushaddad noon/meem with ghunnah 4 times for 2 harakat of ghunnah."""
    exp = _core(expected)
    if not exp or len(set(exp)) != 1:
        return None, None
    c, hc = exp[0], _core(heard)
    if c in MADD_CHARS:
        return float(len(exp)), float(hc.count(c))
    if c == NASAL_CHAR:
        if c not in hc:
            return None, None                # judged as no_nasal
        return 2.0, hc.count(c) * 2.0 / len(exp)
    if c in "نم" and len(exp) >= 3:
        return len(exp) / 2.0, hc.count(c) / 2.0
    return None, None


def _module_script(an: Analysis) -> Tuple[str, List[int]]:
    """This module's expected surface phones written in the Quran phonetic script (as the
    aligner expands them), with the word of every character."""
    from .align.muaalem import PHONE_MAP, _expander
    chars = {c for v in PHONE_MAP.values() for c in v} | {"ا", "ۦ", "ۥ", "ـ", "ڇ", "ں"}
    expand = _expander({c: c for c in chars})
    text, words = [], []
    for k, p in enumerate(an.phones):
        if p.deleted or p.sym not in PHONE_MAP:
            continue
        toks = expand(an.phones, k, list(PHONE_MAP[p.sym]))
        text += toks
        words += [p.word] * len(toks)
    return "".join(text), words


def _ph_to_word(ref: str, an: Analysis) -> List[int]:
    """Word of the ayah that each character of the expected script belongs to.

    The script joins words across idgham (من شر -> مِںںںشَررِ), and quran-transcript's own
    character mapping is not monotonic in places, so the words are carried over from this
    module's phones by aligning the two scripts (they differ only in small details)."""
    import Levenshtein as lv
    mod, mw = _module_script(an)
    pos = [j for j, c in enumerate(ref) if c != " "]
    bare = "".join(ref[j] for j in pos)
    lab = [-1] * len(bare)
    for op, a0, a1, b0, b1 in lv.opcodes(bare, mod):
        if op in ("equal", "replace"):
            for i, j in zip(range(a0, a1), range(b0, b1)):
                lab[i] = mw[j]
            for i in range(a0 + (b1 - b0), a1):          # replace of unequal length
                lab[i] = mw[b1 - 1] if b1 > b0 else -1
    first = next((x for x in lab if x >= 0), min(mw) if mw else 0)
    last = first
    for i in range(len(lab)):
        if lab[i] < 0:
            lab[i] = last
        last = lab[i]
    out, last, k = [first] * len(ref), first, 0
    for j, c in enumerate(ref):
        if c != " ":
            last = lab[k]
            k += 1
        out[j] = last
    return out


class PhonemeDetector:
    """Find errors by comparing what the model heard with the expected phonetic script.

    tol:      per mode, harakat beyond the route-permitted lengths before a count is flagged,
              separately for madd and nasal (ghunnah, ikhfa) counts and for the short and long side
    letters:  per mode, whether letter and vowel substitutions (lahn jali) are reported
    strict:   reproduce the app server: any difference from the single default length is an error
    ikhfa_at: places where an ikhfa read as a clear noon is flagged by the model's plain-noon share
              (see IKHFA_PLAIN_NOON_AT); pass {} to switch it off
    """

    def __init__(self, tol: Optional[Dict[str, float]] = None, letters: Optional[Dict[str, bool]] = None,
                 strict: bool = False, moshaf: Optional[Dict[str, object]] = None,
                 ikhfa_max: Optional[Dict[str, float]] = None,
                 ikhfa_at: Optional[Dict[Tuple[int, int, int], float]] = None):
        self.tol = {m: dict(v) for m, v in (tol or DEFAULT_TOL).items()}
        self.letters = dict(letters or DEFAULT_LETTERS)
        self.ikhfa_max = dict(IKHFA_PLAIN_NOON_MAX if ikhfa_max is None else ikhfa_max)
        self.ikhfa_at = dict(IKHFA_PLAIN_NOON_AT if ikhfa_at is None else ikhfa_at)
        self.strict = strict
        self.moshaf_items = tuple(sorted((moshaf or {}).items()))

    # ------------------------------------------------------------------ core
    def heard(self, logp: np.ndarray, inv_vocab: Dict[int, str], blank: int = 0) -> str:
        return greedy_decode(logp, inv_vocab, blank)

    def explain(self, an: Analysis, heard: str):
        """quran-transcript errors for this analysis' word span, with the word index of each."""
        from quran_transcript import explain_error
        s, a = an.utterance.surah, an.utterance.ayah
        live = [p for p in an.phones if not p.deleted]
        w0 = min(p.word for p in live)
        w1 = max(p.word for p in live) + 1
        uth, out = reference_script(s, a, w0, w1, self.moshaf_items)
        ref = out.phonemes
        errs = explain_error(uth, ref, heard, out.mappings)
        ph_word = _ph_to_word(ref, an)
        res = []
        for e in errs:
            pos = _locate(ref, e.expected_ph, e.ph_pos[0])
            w = ph_word[min(max(pos, 0), len(ref) - 1)]
            idx = [j for j, x in enumerate(ph_word) if x == w and ref[j] != " "]
            rel = (sum(1 for j in idx if j < pos) / max(1, len(idx) - 1)) if idx else 0.5
            res.append((w, rel, e))
        return ref, res

    def _instance(self, an: Analysis, word: int, rel: float, cands: Sequence[str]) -> Optional[RuleInstance]:
        best, best_d = None, None
        ins = [i for i in an.instances if i.word == word and i.rule_id in cands]
        if not ins:
            return None
        wp = [k for k, p in enumerate(an.phones) if p.word == word]
        lo, hi = (min(wp), max(wp)) if wp else (0, 0)
        for rank, rid in enumerate(cands):
            for i in ins:
                if i.rule_id != rid:
                    continue
                r = (i.phone_idx[0] - lo) / max(1, hi - lo) if i.phone_idx else 0.5
                d = abs(r - rel) + rank * 0.01      # nearest in the word; rule order breaks ties
                if best_d is None or d < best_d:
                    best, best_d = i, d
        return best

    def _candidates(self, e) -> Tuple[str, ...]:
        """Rule ids this difference may belong to, most specific first.

        What the expected group *contains* comes first, because explain_error sometimes
        attaches a neighbouring group's rule (e.g. the munfasil before «إِنَّكَ» to its
        ghunnah); the rule types explain_error names come next."""
        cands: List[str] = []

        def add(*rids):
            cands.extend(r for r in rids if r not in cands)

        core = _core(e.expected_ph)
        if core and len(set(core)) == 1 and core[0] in "نم" and len(core) >= 3:
            add("ghunnah_mushaddadah", "noon_idgham_ghunnah", "meem_idgham_mithlayn")
        if NASAL_CHAR in core:
            add("noon_ikhfa", "noon_iqlab", "meem_ikhfa_shafawi")
        if core and set(core) <= MADD_CHARS:
            add(*[r for n in ("MONFASEL_MADD", "MOTTASEL_MADD", "LAZIM_MADD", "AARED_MADD", "LEEN_MADD",
                              "ELEWAD_MADD", "NORMAL_MADD") for r in TAJWEED_TO_RULES[n]])
        for r in list(e.ref_tajweed_rules) + list(e.replaced_tajweed_rules) + list(e.missing_tajweed_rules):
            add(*TAJWEED_TO_RULES.get(getattr(getattr(r, "rule_type", None), "name", None) or "", ()))
        if QALQALAH_CHAR in e.expected_ph or QALQALAH_CHAR in e.preditected_ph:
            add("qalqalah_kubra", "qalqalah_sughra")
        if e.error_type == "tashkeel":
            add("short_vowel")
        if e.error_type == "normal" and not cands:
            add("makharij", "short_vowel")
        return tuple(cands)

    # -------------------------------------------------------- ikhfa posterior
    def ikhfa_posterior(self, an: Analysis, segs, logp: np.ndarray, inv_vocab: Dict[int, str],
                        duration: float) -> Dict[int, float]:
        """Plain-noon share P(ن)/(P(ن)+P(ں)) over the frames aligned to each noon_ikhfa nasal,
        keyed by the instance's index in ``an.instances``.  Forced alignment always places the
        expected nasal tokens, so where the reader said a clear noon, those frames still carry
        the noon's posterior even when greedy decoding hears the nasal."""
        voc = {c: i for i, c in inv_vocab.items()}
        if "ن" not in voc or NASAL_CHAR not in voc:
            return {}
        P = np.exp(np.asarray(logp, dtype=np.float64))
        shift = duration / P.shape[0]
        pos = {sg.phone_index: sg for sg in segs}
        out = {}
        for k, inst in enumerate(an.instances):
            if inst.rule_id != "noon_ikhfa" or not inst.phone_idx or inst.phone_idx[0] not in pos:
                continue
            sg = pos[inst.phone_idx[0]]
            a = int(sg.start / shift)
            b = max(a + 1, int(np.ceil(sg.end / shift)))
            pn, png = P[a:b, voc["ن"]].sum(), P[a:b, voc[NASAL_CHAR]].sum()
            out[k] = float(pn / (pn + png + 1e-12))
        return out

    def ikhfa_findings(self, an: Analysis, segs, logp, inv_vocab, duration: float,
                       mode: str = "teacher") -> List[PhonemeFinding]:
        lim = self.ikhfa_max.get(mode)
        if lim is None:
            return []
        out = []
        for k, share in self.ikhfa_posterior(an, segs, logp, inv_vocab, duration).items():
            if share <= lim:
                continue
            inst = an.instances[k]
            out.append(PhonemeFinding("noon_ikhfa", inst.word, inst.char, list(inst.phone_idx), "no_nasal",
                                      REGISTRY["noon_ikhfa"].severity.get("no_nasal", "khafi"), "posterior",
                                      NASAL_CHAR * 3, "ن", None, share, None))
        return out

    # ----------------------------------------------------------------- judge
    def differences(self, an: Analysis, heard: str) -> List[Dict]:
        """Every difference between the heard and the expected script, before any tolerance:
        dicts with rule_id, inst, word, kind ("length" | "no_nasal" | "extra_nasal" | "no_burst" |
        "extra_burst" | "madd_quality" | "wrong_phone"), exp_len, got_len (harakat counts for
        "length"), error_type, expected_ph, heard_ph."""
        ref, errs = self.explain(an, heard)
        out: List[Dict] = []
        for w, rel, e in errs:
            cands = self._candidates(e)
            inst = self._instance(an, w, rel, cands)
            rid = inst.rule_id if inst else next((c for c in cands if c in REGISTRY), None)
            if rid is None:
                continue
            exp_len, got_len = _run_lengths(e.expected_ph, e.preditected_ph)
            if exp_len is None and e.expected_len is not None and e.expected_len >= 0 \
                    and e.predicted_len is not None and e.predicted_len >= 0:
                exp_len, got_len = float(e.expected_len), float(e.predicted_len)
            if exp_len is not None and got_len is not None:
                kind = "length"
            elif rid in NASAL_RULES and NASAL_CHAR in e.expected_ph and NASAL_CHAR not in e.preditected_ph:
                kind = "no_nasal"
            elif rid in NASAL_RULES and NASAL_CHAR in e.preditected_ph and NASAL_CHAR not in e.expected_ph:
                kind = "extra_nasal"
            elif rid.startswith("qalqalah"):
                kind = "no_burst" if (QALQALAH_CHAR in e.expected_ph and QALQALAH_CHAR not in e.preditected_ph) \
                    else "extra_burst"
            elif rid.startswith("madd_"):
                kind = "madd_quality"
            else:
                kind = "wrong_phone"
            out.append(dict(rule_id=rid, inst=inst, word=w, kind=kind, exp_len=exp_len, got_len=got_len,
                            error_type=e.error_type, expected_ph=e.expected_ph, heard_ph=e.preditected_ph))
        return out

    def judge(self, an: Analysis, heard: str, mode: str = "teacher",
              differences: Optional[List[Dict]] = None) -> List[PhonemeFinding]:
        tols = self.tol.get(mode, DEFAULT_TOL["teacher"])
        out: List[PhonemeFinding] = []
        seen = set()
        for d in (self.differences(an, heard) if differences is None else differences):
            rid, inst, w, kind = d["rule_id"], d["inst"], d["word"], d["kind"]
            exp_len, got_len = d["exp_len"], d["got_len"]
            permitted = None
            failure = None
            if kind == "length":
                if self.strict:
                    permitted = [exp_len]
                else:
                    h = (inst.expected.get("harakat") if inst else None) or [exp_len]
                    permitted = [float(x) for x in (h if isinstance(h, (list, tuple)) else [h])]
                k2 = "nasal" if rid in NASAL_RULES else "madd"
                t_short = 0.0 if self.strict else tols[f"{k2}_short"]
                t_long = 0.0 if self.strict else tols[f"{k2}_long"]
                lo, hi = min(permitted), max(permitted)
                if got_len < lo - t_short:
                    failure = "too_short"
                    if got_len <= 2 and lo >= 4 and "too_short_severe" in REGISTRY[rid].severity:
                        failure = "too_short_severe"
                    if rid in NASAL_RULES and got_len < 1 and "not_geminated" in REGISTRY[rid].severity:
                        failure = "not_geminated"
                elif got_len > hi + t_long:
                    failure = "too_long"
                else:
                    continue
            elif kind == "no_nasal":
                failure = "no_nasal"
            elif kind == "extra_nasal":
                failure = "wrong_phone" if "wrong_phone" in REGISTRY[rid].severity else "extra_nasal"
            elif kind == "no_burst":
                failure = "no_burst"
            elif kind == "extra_burst":
                continue                          # an extra release is not a qalqalah error
            elif kind == "madd_quality":
                if not self.strict:
                    continue                      # vowel-quality changes are not judged on madd counts
                failure = "too_short"
            else:
                failure = "wrong_phone"
            sev = REGISTRY[rid].severity
            lahn = sev.get(failure)
            if lahn is None:
                lahn = "jali" if d["error_type"] in ("tashkeel", "normal") else "khafi"
            if rid in LETTER_RULES and not self.letters.get(mode, True):
                continue
            key = (rid, w)
            if key in seen:
                continue
            seen.add(key)
            out.append(PhonemeFinding(rid, w, inst.char if inst else -1, list(inst.phone_idx) if inst else [],
                                      failure, lahn, d["error_type"], d["expected_ph"], d["heard_ph"], exp_len,
                                      got_len, permitted))
        return out
