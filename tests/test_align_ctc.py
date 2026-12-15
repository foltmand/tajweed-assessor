import numpy as np

from tajweed_assessor.align import CTCAligner
from tajweed_assessor.rules import analyse_text


def test_ctc_forced_alignment_recovers_spans_and_flags_substitution():
    an = analyse_text("قُلْ هُوَ", 112, 1, waqf=False)
    surf = [p for p in an.phones if not p.deleted]
    syms = sorted({p.sym for p in surf} | {"x_sub"})
    vocab = {s: i + 1 for i, s in enumerate(syms)}          # 0 = blank
    pm = {s: [v] for s, v in vocab.items()}
    T_per = 5
    T = T_per * len(surf)
    em = np.full((T, len(vocab) + 1), -8.0, dtype=np.float32)
    for k, p in enumerate(surf):
        tok = vocab[p.sym]
        if k == 2:   # simulate the learner saying a different sound for the 3rd phone
            em[k * T_per:(k + 1) * T_per, vocab["x_sub"]] = -0.05
            em[k * T_per:(k + 1) * T_per, tok] = -3.5
        else:
            em[k * T_per:(k + 1) * T_per, tok] = -0.05
    em = em - np.log(np.exp(em).sum(1, keepdims=True))
    al = CTCAligner(lambda w: em, pm, blank=0, frame_shift=0.02)
    segs = al.align(np.zeros(16000, dtype=np.float32), 16000, an.phones)
    assert len(segs) == len(surf)
    for k, s in enumerate(segs):
        assert abs(s.start - k * T_per * 0.02) < 0.021
    gops = [s.gop for s in segs]
    assert gops[2] < -2 and min(g for i, g in enumerate(gops) if i != 2) > 0


def test_muaalem_expansion_and_fallback_to_minimal_targets():
    import pytest
    from tajweed_assessor.align import AlignmentError
    from tajweed_assessor.align.muaalem import PHONE_MAP, _expander

    an = analyse_text("قُلْ هُوَ ٱللَّهُ أَحَدٌ", 112, 1)
    chars = sorted({c for v in PHONE_MAP.values() for c in v} | {"ڇ"})
    vocab = {c: i + 1 for i, c in enumerate(chars)}
    pm = {k: [vocab[c] for c in v] for k, v in PHONE_MAP.items()}
    exp = _expander(vocab)
    surf = [k for k, p in enumerate(an.phones) if not p.deleted]
    full = [t for k in surf for t in exp(an.phones, k, list(pm[an.phones[k].sym]))]
    minimal = [t for k in surf for t in pm[an.phones[k].sym]]
    assert vocab["ڇ"] in full                                  # qalqalah on the final dal
    assert full.count(vocab["ا"]) >= 2                          # madd in الله as repeated alif
    assert len(full) > len(minimal)

    def run(T):
        em = np.log(np.full((T, len(vocab) + 1), 1.0 / (len(vocab) + 1), dtype=np.float32))
        return CTCAligner(lambda w: em, pm, blank=0, frame_shift=None, expand=exp) \
            .align(np.zeros(T * 640, dtype=np.float32), 16000, an.phones)

    reps = lambda ts: sum(a == b for a, b in zip(ts, ts[1:]))
    assert len(run(len(full) + reps(full) + 2)) == len(surf)     # full targets fit
    assert len(run(len(minimal) + reps(minimal) + 1)) == len(surf)  # falls back to minimal targets
    with pytest.raises(AlignmentError):
        run(len(minimal) // 2)


def test_a_boundary_inside_a_long_blank_stretch_is_marked_loose():
    # two sounds, the model writes each for 3 frames and nothing for the second and a half between
    # them, while the voice goes on (a very long vowel running into a voiced consonant)
    an = analyse_text("قُلْ", 112, 1, waqf=False)
    surf = [p for p in an.phones if not p.deleted][:2]
    phones = [p for p in an.phones if not p.deleted][:2]
    vocab = {p.sym: i + 1 for i, p in enumerate(surf)}
    pm = {s: [v] for s, v in vocab.items()}
    shift, T = 0.04, 60
    em = np.full((T, 3), -9.0, dtype=np.float32)
    em[:, 0] = -0.01
    for f0, p in ((2, surf[0]), (45, surf[1])):
        em[f0:f0 + 3, vocab[p.sym]] = -0.01
        em[f0:f0 + 3, 0] = -9.0
    em = em - np.log(np.exp(em).sum(1, keepdims=True))
    sr = 16000
    t = np.arange(int(T * shift * sr)) / sr
    y = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    y[int(1.2 * sr):] = (0.3 * np.sin(2 * np.pi * 150 * t[int(1.2 * sr):])
                         + 0.2 * np.sin(2 * np.pi * 1800 * t[int(1.2 * sr):])).astype(np.float32)   # the sound changes at 1.2 s
    al = CTCAligner(lambda w: em, pm, blank=0, frame_shift=shift, refine=True)
    a, b = al.align(y, sr, phones)
    assert a.end == b.start and abs(a.end - 1.2) < 0.05          # placed at the change in the sound
    assert a.loose_end == b.loose_start
    lo, hi = a.loose_end
    assert abs(lo - 5 * shift) < 1e-6 and abs(hi - 45 * shift) < 1e-6   # anywhere between the two marks
    assert a.loose_start is None and b.loose_end is None
    # marks close together leave no doubt
    em2 = np.full((T, 3), -9.0, dtype=np.float32)
    em2[:, 0] = -0.01
    for f0, p in ((2, surf[0]), (8, surf[1])):
        em2[f0:f0 + 3, vocab[p.sym]] = -0.01
        em2[f0:f0 + 3, 0] = -9.0
    em2 = em2 - np.log(np.exp(em2).sum(1, keepdims=True))
    a, b = CTCAligner(lambda w: em2, pm, blank=0, frame_shift=shift, refine=True).align(y, sr, phones)
    assert a.loose_end is None and b.loose_start is None


def test_a_mark_forced_where_the_model_wrote_nothing_leaves_the_boundary_loose():
    # the model writes the first sound, then nothing for a second while the voice holds, then a
    # letter that is not the expected second sound: the second sound's mark is forced right
    # behind the first, and the real boundary can be anywhere before the letter the model wrote
    an = analyse_text("قُلْ هُوَ", 112, 1, waqf=False)
    phones = [p for p in an.phones if not p.deleted][:3]
    syms = [p.sym for p in phones]
    assert len(set(syms)) == 3
    vocab = {s: i + 1 for i, s in enumerate(syms + ["other"])}
    pm = {s: [v] for s, v in vocab.items()}
    shift, T = 0.04, 60
    em = np.full((T, 5), -12.0, dtype=np.float32)
    em[:, 0] = -0.01
    def write(f0, tok, n=3):
        em[f0:f0 + n, tok] = -0.01
        em[f0:f0 + n, 0] = -12.0
    write(2, vocab[syms[0]])
    write(35, vocab["other"])                 # heard as another letter, a second after the first sound
    write(45, vocab[syms[2]])
    em[5, vocab[syms[1]]] = -6.0              # the best place left for the expected second sound: right behind the first
    em = em - np.log(np.exp(em).sum(1, keepdims=True))
    sr = 16000
    t = np.arange(int(T * shift * sr)) / sr
    y = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    a, b, c = CTCAligner(lambda w: em, pm, blank=0, frame_shift=shift, refine=True).align(y, sr, phones)
    assert a.end == b.start and abs(b.start - 5 * shift) < 0.03      # as measured: right behind the first sound
    assert a.loose_end == b.loose_start
    lo, hi = a.loose_end
    assert abs(lo - 5 * shift) < 1e-6 and abs(hi - 35 * shift) < 1e-6   # anywhere up to the letter the model wrote
