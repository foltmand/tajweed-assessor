"""The plain-noon share rule for a clear noon in place of the ikhfa of «أَنتَ» in 5:109.

Kept outside the package until it has passed on the sealed speakers and on the reserve reciters
(docs/IKHFA_HELD_NOON_PROTOCOL.md).  ``apply`` takes the module's report of a recording and gives
the report the module would give with the rule:

    in teacher mode (the error is a lahn khafi), where the model's plain-noon share over the nasal
    of a listed word, P(ن) / (P(ن) + P(ں)) summed over the frames the module aligned to it, is
    above that word's limit, the ikhfa there is a flag.  An "unsure" note about that ikhfa becomes
    the flag; where the module said nothing about it, a finding is added.  Nothing else changes.

The rule holds only for the places it has a limit for.  A limit comes from certified readings of
that very word and is tested on reciters it was not set on; today there is one place.
"""
import copy
import json
import math
from pathlib import Path

from tajweed_assessor.assess import LahnError
from tajweed_assessor.phonemes import NASAL_CHAR
from tajweed_assessor.rules import REGISTRY

HERE = Path(__file__).parent
PLACES = [(5, 109, 12)]                 # (surah, ayah, 0-based word): «أَنتَ» in «إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ»
RULE = "noon_ikhfa"


def limits(frozen=None):
    """place -> limit, from the frozen file (set on the development certified readings only)."""
    fj = json.loads((Path(frozen) / "frozen.json" if frozen else HERE / "frozen.json").read_text())
    return {p: float(fj["share_limit"]) for p in PLACES}


def shares(asr, ms):
    """word index -> (instance index, plain-noon share) for every ikhfa nasal the module aligned,
    from the model output it aligned on."""
    if ms.status != "ok" or ms.emission is None:
        return {}
    post = asr.phonemes.ikhfa_posterior(ms.an, ms.segs, ms.emission, asr.aligner.inv_vocab, ms.duration)
    return {ms.an.instances[k].word: (k, s) for k, s in post.items()}


def tier(rep, word):
    key = (RULE, word)
    if any((e.rule_id, e.word_index) == key for e in rep.errors):
        return "flag"
    return "unsure" if any((e.rule_id, e.word_index) == key for e in rep.unsure) else "ok"


def apply(asr, ms, rep, lim):
    """(the report with the rule applied, one dict per listed word: share, limit, before, after)."""
    out = []
    if rep.status != "ok":
        return rep, out
    rep = copy.copy(rep)
    rep.errors, rep.unsure = list(rep.errors), list(rep.unsure)
    pos = {sg.phone_index: sg for sg in ms.segs}
    rule = REGISTRY[RULE]
    lahn = rule.severity.get("no_nasal", "khafi")
    for w, (k, share) in sorted(shares(asr, ms).items()):
        limit = lim.get((ms.surah, ms.ayah, w))
        if limit is None:
            continue
        before = after = tier(rep, w)
        if lahn in asr.mode.report and share > limit and before != "flag":
            e = next((e for e in rep.unsure if (e.rule_id, e.word_index) == (RULE, w)), None)
            if e is not None:
                rep.unsure.remove(e)
                e = copy.copy(e)
                e.detector = "both" if e.detector == "acoustic" else e.detector
            else:
                inst = ms.an.instances[k]
                sg = pos[inst.phone_idx[0]]
                words = ms.an.utterance.words
                e = LahnError(lahn, RULE, rule.name_en, rule.name_ar, "no_nasal", ms.surah, ms.ayah, w,
                              words[w] if w < len(words) else "", inst.char, ms.an.phones[inst.phone_idx[0]].letter,
                              sg.start + ms.offset, sg.end + ms.offset, "plain_noon_share", float(share), None,
                              [0.0, limit], 0, None, False, None, detector="phonemes", heard="ن",
                              expected_ph=NASAL_CHAR * 3)
            e.ph_failure, e.ph_group = "no_nasal", "phonemes:plain_noon_share"
            e.ph_excursion = float(math.log10(max(share, 1e-12) / limit))
            rep.errors.append(e)
            rep.errors.sort(key=lambda x: (x.start, x.lahn))
            after = "flag"
        out.append(dict(word=w, share=float(share), limit=limit, before=before, after=after))
    return rep, out
