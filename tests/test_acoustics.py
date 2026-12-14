import numpy as np

from tajweed_assessor import acoustics as A

from .synth import SR, fricative, nasal_murmur, oral_sonorant, stop, vowel


def test_f2_tracks_formant():
    for f2 in (1000, 1500, 2100):
        y = vowel(0.2, f2=f2, f3=max(2500, f2 + 800))
        est = A.f2_hz(y, SR, 0, 0.2)
        assert abs(est - f2) / f2 < 0.12, (f2, est)


def test_f2_lower_for_heavy_vowel():
    assert A.f2_hz(vowel(0.2, f2=1050), SR, 0, 0.2) < A.f2_hz(vowel(0.2, f2=1500), SR, 0, 0.2) - 250


def test_nasal_murmur_index_separates_nasal_from_oral():
    n = A.nasal_murmur_index(nasal_murmur(0.15), SR, 0, 0.15)
    o = A.nasal_murmur_index(oral_sonorant(0.15), SR, 0, 0.15)
    assert n > o + 6, (n, o)


def test_a1_p0_lower_for_nasalised_vowel():
    oral = A.a1_p0(vowel(0.2), SR, 0, 0.2)
    nas = A.a1_p0(vowel(0.2, nasal=True), SR, 0, 0.2)
    assert nas < oral - 3, (oral, nas)


def test_qalqalah_burst_detected_only_with_release():
    # a sakin stop followed by a consonant (as in يَجْمَعُ: jim then mim)
    y = np.concatenate([stop(0.08, burst=True), nasal_murmur(0.1)])
    b = A.burst(y, SR, 0, 0.08)
    y2 = np.concatenate([stop(0.08, burst=False), nasal_murmur(0.1)])
    b2 = A.burst(y2, SR, 0, 0.08)
    assert b.present and not b2.present, (b, b2)


def test_harakah_unit_is_median_short_vowel():
    from tajweed_assessor.align import Segment
    from tajweed_assessor.text.phonemizer import Phone
    phones = [Phone("b", "C", 0, 0), Phone("a", "V", 0, 0), Phone("t", "C", 0, 0), Phone("i", "V", 0, 0),
              Phone("k", "C", 0, 0), Phone("u", "V", 0, 0), Phone("m", "C", 0, 0)]
    durs = [0.07, 0.10, 0.07, 0.12, 0.07, 0.11, 0.07]
    t, segs = 0.0, []
    for i, d in enumerate(durs):
        segs.append(Segment(i, phones[i].sym, t, t + d))
        t += d
    assert abs(A.harakah_unit(segs, phones) - 0.11) < 1e-9
