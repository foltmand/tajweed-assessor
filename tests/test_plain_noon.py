"""An ikhfa read as a clear noon, flagged by the model's own output at the places that have a limit."""
import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tajweed_assessor import norms as N
from tajweed_assessor.align import Segment
from tajweed_assessor.assess import Assessor, Measurement
from tajweed_assessor.phonemes import IKHFA_PLAIN_NOON_AT, NASAL_CHAR, PhonemeDetector

PLACE = (5, 109, 12)
LIMIT = IKHFA_PLAIN_NOON_AT[PLACE]


class _Aligner:
    inv_vocab = {0: "", 1: "ن", 2: NASAL_CHAR}

    def __call__(self, *a):
        return []


def _emission(share, frames=40):
    """Model output in which the nasal's frames (1.0 to 2.0 s of 4 s) carry this plain-noon share."""
    p = np.full((frames, 3), 1e-9)
    p[:, 0] = 1.0
    p[10:20] = [0.1, 0.9 * share, 0.9 * (1 - share)]
    return np.log(p / p.sum(1, keepdims=True))


def _seconds(nm, unit, want):
    """A nasal length that the norms judge as ``want`` ("ok" | "unsure" | "flag") on the short side."""
    for s in np.arange(0.70, 0.02, -0.01):
        if nm.decide("seconds", "noon_ikhfa", float(s), "both", "", unit).status == want:
            return float(s)
    raise AssertionError(f"no length is {want}")


def _report(analyses, quran, share, length="ok", mode="teacher", at=None, place=PLACE):
    nm = N.Norms.load()
    unit = 0.15
    an = copy.deepcopy(analyses[place[:2]])
    inst = next(i for i in an.instances if i.rule_id == "noon_ikhfa" and i.word == place[2])
    asr = Assessor(_Aligner(), mode=mode, quran=quran, abstain=None, norms=nm, phonemes=PhonemeDetector(ikhfa_at=at))
    ms = Measurement(place[0], place[1], an, [Segment(inst.phone_idx[0], "ŋ", 1.0, 2.0)], NS(unit=unit, unit_n=30),
                     {inst.key(*place[:2]): {"seconds": _seconds(nm, unit, length)}}, "x", None, [], 0.0, "ok", [],
                     emission=_emission(share), duration=4.0, parts=[])
    rep = asr.judge(ms)
    mine = lambda lst: [e for e in lst if e.rule_id == "noon_ikhfa" and e.word_index == place[2]]
    return mine(rep.errors), mine(rep.unsure)


def test_the_share_is_read_from_the_nasal_frames(analyses):
    an = analyses[PLACE[:2]]
    k, inst = next((k, i) for k, i in enumerate(an.instances) if i.rule_id == "noon_ikhfa" and i.word == PLACE[2])
    got = PhonemeDetector().ikhfa_posterior(an, [Segment(inst.phone_idx[0], "ŋ", 1.0, 2.0)], _emission(0.25),
                                            _Aligner.inv_vocab, 4.0)
    assert got[k] == pytest.approx(0.25, abs=1e-6)


def test_a_clear_noon_is_flagged_where_nothing_was_listed(analyses, quran):
    flags, unsure = _report(analyses, quran, 0.9)
    assert len(flags) == 1 and not unsure
    e = flags[0]
    assert (e.lahn, e.failure, e.measure, e.detector) == ("khafi", "no_nasal", "plain_noon_share", "phonemes")
    assert e.word == "أَنتَ" and e.value == pytest.approx(0.9, abs=1e-6) and (e.start, e.end) == (1.0, 2.0)
    assert e.ref_range == [0.0, LIMIT] and e.ph_excursion > 1


def test_the_summary_names_the_limit(analyses, quran):
    nm = N.Norms.load()
    an = copy.deepcopy(analyses[PLACE[:2]])
    inst = next(i for i in an.instances if i.rule_id == "noon_ikhfa" and i.word == PLACE[2])
    asr = Assessor(_Aligner(), mode="teacher", quran=quran, abstain=None, norms=nm, phonemes=PhonemeDetector())
    ms = Measurement(PLACE[0], PLACE[1], an, [Segment(inst.phone_idx[0], "ŋ", 1.0, 2.0)], NS(unit=0.15, unit_n=30),
                     {inst.key(*PLACE[:2]): {"seconds": _seconds(nm, 0.15, "ok")}}, "x", None, [], 0.0, "ok", [],
                     emission=_emission(0.9), duration=4.0, parts=[])
    line = next(l for l in asr.judge(ms).summary().splitlines() if "plain_noon_share" in l)
    assert "plain_noon_share=0.90 limit 0.0296" in line and "uncalibrated" not in line


def test_an_unsure_note_becomes_the_flag(analyses, quran):
    flags, unsure = _report(analyses, quran, 1e-4, length="unsure")
    assert not flags and len(unsure) == 1 and unsure[0].measure == "seconds"
    flags, unsure = _report(analyses, quran, 0.9, length="unsure")
    assert len(flags) == 1 and not unsure
    assert flags[0].measure == "seconds" and flags[0].failure.startswith("too_short")
    assert flags[0].detector == "both" and flags[0].ph_failure == "no_nasal"


def test_nothing_changes_at_or_below_the_limit(analyses, quran):
    for share in (1e-6, 0.002, LIMIT):
        assert _report(analyses, quran, share) == ([], [])
    flags, unsure = _report(analyses, quran, 1.5 * LIMIT)
    assert len(flags) == 1 and not unsure
    # a length that is already a flag stays one finding
    flags, unsure = _report(analyses, quran, 0.9, length="flag")
    assert len(flags) == 1 and flags[0].measure == "seconds" and not unsure


def test_only_teacher_mode_and_only_listed_places(analyses, quran):
    assert _report(analyses, quran, 0.9, mode="learner") == ([], [])          # a lahn khafi
    assert _report(analyses, quran, 0.9, at={}) == ([], [])                   # switched off
    # the same share at a place that has no limit: «كُنتُم» in 5:112
    an = analyses[(5, 112)]
    w = next(i.word for i in an.instances if i.rule_id == "noon_ikhfa" and an.utterance.words[i.word].startswith("كُنت"))
    assert _report(analyses, quran, 0.9, place=(5, 112, w)) == ([], [])
    flags, _ = _report(analyses, quran, 0.9, place=(5, 112, w), at={(5, 112, w): 0.05})
    assert len(flags) == 1
