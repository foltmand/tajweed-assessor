"""Phoneme-mismatch detector: heard script vs expected script (needs quran-transcript)."""
import numpy as np
import pytest

pytest.importorskip("quran_transcript")

from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector, greedy_decode, reference_script
from tajweed_assessor.rules import analyse
from tajweed_assessor.scoring import Reference
from tajweed_assessor.text.phonemizer import phonemize


def _an(quran, s, a):
    return analyse(phonemize(quran[(s, a)].text, s, a))


def _ref(an):
    s, a = an.utterance.surah, an.utterance.ayah
    return reference_script(s, a, 0, len(an.utterance.words))[1].phonemes


def _judge(quran, s, a, old, new, mode="teacher", **kw):
    an = _an(quran, s, a)
    ref = _ref(an)
    assert old in ref
    fs = PhonemeDetector(**kw).judge(an, ref.replace(old, new, 1), mode)
    return [(f.rule_id, f.word, f.failure, f.lahn) for f in fs]   # word: 0-based index


def test_exact_script_no_findings(quran):
    for s, a in [(1, 1), (1, 7), (2, 5), (5, 109), (113, 4), (114, 4)]:
        an = _an(quran, s, a)
        assert PhonemeDetector().judge(an, _ref(an), "teacher") == []


def test_munfasil_two_counts_flagged_in_any_route(quran):
    assert _judge(quran, 5, 109, "نَاااا", "نَاا") == [("madd_munfasil", 10, "too_short_severe", "khafi")]


def test_route_permitted_lengths_accepted_unless_strict(quran):
    # munfasil 5 and ʿarid 6 are permitted in the Shatibiyyah route; the app server accepts only 4
    assert _judge(quran, 5, 109, "نَاااا", "نَااااا") == []
    assert _judge(quran, 5, 109, "ۥۥۥۥبڇ", "ۥۥۥۥۥۥبڇ") == []
    assert _judge(quran, 5, 109, "نَاااا", "نَااااا", strict=True)[0][2] == "too_long"


def test_ghunnah_and_ikhfa_attributed_to_their_word(quran):
    # quran-transcript's ph_pos points one group early; the finding must still land on the right word
    assert _judge(quran, 5, 109, "ننننَ", "ننَ") == [("ghunnah_mushaddadah", 11, "too_short", "khafi")]
    assert _judge(quran, 5, 109, "ںںں", "ن") == [("noon_ikhfa", 12, "no_nasal", "khafi")]
    # words joined by idgham in the script (مِن شَرِّ -> مِںںںشَررِ) still map back to «مِن»
    assert _judge(quran, 114, 4, "ںںں", "ن") == [("noon_ikhfa", 0, "no_nasal", "khafi")]


def test_madd_tabii_dropped_is_jali_and_vowel_swap_needs_letters(quran):
    assert _judge(quran, 2, 2, "لَاا", "لَ") == [("madd_tabii", 2, "too_short", "jali")]
    assert _judge(quran, 5, 109, "عِلمَ", "عِلمُ", letters={"teacher": True}) == \
        [("short_vowel", 9, "wrong_phone", "jali")]
    assert _judge(quran, 5, 109, "عِلمَ", "عِلمُ", letters={"teacher": False}) == []


def test_greedy_decode_merges_repeats_and_keeps_blank_separated_ones():
    inv = {0: "", 1: "ا", 2: "ل"}
    lp = np.log(np.eye(3)[[2, 2, 1, 0, 1, 1, 0, 1]] * 0.98 + 0.01)
    assert greedy_decode(lp, inv) == "لااا"


class _FakeCTC:
    """Aligner stand-in: fixed segments, and the 'heard' script as one-hot posteriors."""

    def __init__(self, an, heard):
        chars = sorted(set(heard))
        self.inv_vocab = {i + 1: c for i, c in enumerate(chars)}
        idx = {c: i for i, c in self.inv_vocab.items()}
        seq = []
        for c in heard:
            seq += [idx[c], 0]
        self.last_emission = np.log(np.eye(len(chars) + 1)[seq] * 0.98 + 0.001)
        self.blank = 0
        from tajweed_assessor.align import Segment
        self.segs = [Segment(i, p.sym, 0.1 * i, 0.1 * i + 0.1) for i, p in enumerate(an.phones) if not p.deleted]

    def __call__(self, an, y, sr):
        return self.segs


def test_assessor_merges_phoneme_findings(quran, monkeypatch):
    an = _an(quran, 5, 109)
    heard = _ref(an).replace("نَاااا", "نَاا", 1)
    fake = _FakeCTC(an, heard)
    asr = Assessor(fake, Reference(), "teacher", quran, abstain=None, phonemes=PhonemeDetector())
    import tajweed_assessor.assess as A
    monkeypatch.setattr(A, "measure_all", lambda *a, **k: (type("N", (), {"unit": 0.1})(), {}))
    rep = asr.assess(np.zeros(16000, dtype=np.float32), 5, 109)
    assert [(e.rule_id, e.word_index, e.detector) for e in rep.errors] == [("madd_munfasil", 10, "phonemes")]
    e = rep.errors[0]
    assert e.measure == "phoneme_count" and e.value == 2.0 and e.ref_range == [4.0, 5.0]
    # learner mode reports jali only; a munfasil error is khafi
    rep = Assessor(fake, Reference(), "learner", quran, abstain=None, phonemes=PhonemeDetector()).assess(
        np.zeros(16000, dtype=np.float32), 5, 109)
    assert rep.errors == []
    # acoustic-only selection drops it
    rep = Assessor(fake, Reference(), "teacher", quran, abstain=None, phonemes=PhonemeDetector(), detectors=("acoustic",)).assess(
        np.zeros(16000, dtype=np.float32), 5, 109)
    assert rep.errors == []


def test_policy_phonemes_drops_unconfirmed_acoustic_ghunnah(quran, monkeypatch):
    an = _an(quran, 5, 109)
    fake = _FakeCTC(an, _ref(an))                      # heard exactly as expected
    import tajweed_assessor.assess as A
    from tajweed_assessor.scoring import Finding
    monkeypatch.setattr(A, "measure_all", lambda *a, **k: (type("N", (), {"unit": 0.1})(), {"x": {"harakat": 1.0}}))
    ghun = next(i for i in an.instances if i.rule_id == "ghunnah_mushaddadah")

    def fake_measure(asr):
        orig = asr.analysis
        def one(*a, **k):
            x = orig(*a, **k)
            x.instances = [ghun]
            return x
        asr.analysis = one
        return asr
    monkeypatch.setattr(A, "score_instance", lambda inst, m, ref, mode: [
        Finding(inst.rule_id, "too_short", "khafi", "harakat", 1.0, None, None, None, 0, None, False, True)])
    monkeypatch.setattr(ghun, "key", lambda s, a: "x")
    y = np.zeros(16000, dtype=np.float32)
    rep = fake_measure(Assessor(fake, Reference(), "teacher", quran, abstain=None, phonemes=PhonemeDetector())).assess(y, 5, 109)
    assert rep.errors == []                            # acoustic-only ghunnah finding is not confirmed
    rep = fake_measure(Assessor(fake, Reference(), "teacher", quran, abstain=None, phonemes=PhonemeDetector(),
                                policy={})).assess(y, 5, 109)
    assert [e.rule_id for e in rep.errors] == ["ghunnah_mushaddadah"]



def test_ikhfa_posterior_flags_clear_noon_even_if_greedy_hears_nasal(quran):
    an = _an(quran, 5, 109)
    from tajweed_assessor.align import Segment
    live = [i for i, p in enumerate(an.phones) if not p.deleted]
    segs = [Segment(k, an.phones[k].sym, 0.1 * j, 0.1 * j + 0.1) for j, k in enumerate(live)]
    inv = {1: "ں", 2: "ن"}
    T = 2 * len(segs)                                  # 2 frames of 50 ms per segment
    inst = next(i for i in an.instances if i.rule_id == "noon_ikhfa")
    j = live.index(inst.phone_idx[0])
    P = np.full((T, 3), 1e-9)
    P[:, 0] = 1.0
    P[2 * j:2 * j + 2] = [1e-9, 0.99, 1e-9]           # the nasal, no trace of a plain noon
    det = PhonemeDetector(ikhfa_max={"teacher": 1e-5})         # off by default; switched on here
    assert det.ikhfa_findings(an, segs, np.log(P), inv, 0.1 * len(segs)) == []
    P[2 * j:2 * j + 2] = [1e-9, 0.7, 0.3]             # a plain noon competes inside the nasal
    found = det.ikhfa_findings(an, segs, np.log(P), inv, 0.1 * len(segs))
    assert [(f.rule_id, f.word, f.failure) for f in found] == [("noon_ikhfa", 12, "no_nasal")]
    assert PhonemeDetector().ikhfa_findings(an, segs, np.log(P), inv, 0.1 * len(segs)) == []   # default: off
