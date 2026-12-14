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
