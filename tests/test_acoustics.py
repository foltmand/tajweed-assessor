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


def _voice(seconds=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_mix_down_takes_the_mean_of_ordinary_channels():
    v = _voice()
    rng = np.random.default_rng(0)
    y = np.stack([v, 0.8 * v + 0.01 * rng.standard_normal(len(v)).astype(np.float32)], axis=1)
    assert not A.antiphase(y)
    assert np.allclose(A.mix_down(y), y.mean(axis=1))
    assert A.mix_down(v) is v                                   # one channel is returned as it is


def test_mix_down_keeps_the_voice_when_the_channels_are_in_opposite_phase():
    v = _voice()
    rng = np.random.default_rng(1)
    noise = 0.01 * rng.standard_normal(len(v)).astype(np.float32)
    y = np.stack([v + noise, -v + noise], axis=1)               # the plain mean is the noise alone
    assert A.antiphase(y)
    m = A.mix_down(y)
    assert m.dtype == y.dtype and np.allclose(m, v, atol=1e-6)
    assert np.sqrt((y.mean(axis=1) ** 2).mean()) < 0.1 * np.sqrt((m ** 2).mean())


def test_unrelated_channels_are_not_taken_for_opposite_phase():
    rng = np.random.default_rng(2)
    y = rng.standard_normal((4000, 2)).astype(np.float32)
    assert not A.antiphase(y)
    assert not A.antiphase(np.zeros((4000, 2), dtype=np.float32))


def test_load_audio_reads_an_opposite_phase_file(tmp_path):
    import soundfile as sf
    v = _voice(1.0)
    sf.write(tmp_path / "anti.wav", np.stack([v, -v], axis=1), SR, subtype="FLOAT")
    sf.write(tmp_path / "plain.wav", np.stack([v, v], axis=1), SR, subtype="FLOAT")
    anti, plain = A.load_audio(tmp_path / "anti.wav", SR), A.load_audio(tmp_path / "plain.wav", SR)
    assert len(anti) == len(v) and np.allclose(anti, v, atol=1e-6)
    assert np.allclose(plain, v, atol=1e-6)


def test_load_audio_resamples_an_opposite_phase_file(tmp_path):
    import soundfile as sf
    sr0 = 44100
    t = np.arange(sr0) / sr0
    v = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    sf.write(tmp_path / "anti44.wav", np.stack([v, -v], axis=1), sr0, subtype="FLOAT")
    y = A.load_audio(tmp_path / "anti44.wav", SR)
    assert abs(len(y) - SR) <= 1
    assert abs(np.sqrt((y ** 2).mean()) - np.sqrt((v ** 2).mean())) < 0.01
