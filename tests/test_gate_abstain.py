"""Span gate, abstain table, routes and the gold-boundary tools."""
import numpy as np

from tajweed_assessor import gate
from tajweed_assessor.abstain import Abstain, fit, group_of
from tajweed_assessor.validation.boundaries import boundary_error, read_textgrid, write_textgrid


def test_semiglobal_finds_ayah_inside_extra_speech():
    d, a, b = gate.semiglobal("قلهو", "بسمقلهوصدق")
    assert (d, a, b) == (0, 3, 7)


def _logp(chars, vocab, frames_per=3):
    T = len(chars) * frames_per
    lp = np.full((T, len(vocab) + 1), -20.0)
    for k, c in enumerate(chars):
        lp[k * frames_per, vocab[c]] = 0.0
        lp[k * frames_per + 1:(k + 1) * frames_per, 0] = 0.0
    return lp


def test_locate_span_crops_basmala_and_rejects_noise():
    vocab = {c: i + 1 for i, c in enumerate("بسملقهوحد")}
    inv = {i: c for c, i in vocab.items()}
    lp = _logp(list("بسملقلهوحد"), vocab)
    dur = lp.shape[0] * 0.04
    sp = gate.locate_span(lp, inv, "قلهوحد", dur)
    assert sp.cer == 0 and sp.extra_before == 4 and sp.extra_after == 0
    assert abs(sp.start - 4 * 3 * 0.04) < 1e-6
    assert gate.needs_crop(sp, dur)
    bad = gate.locate_span(_logp(list("سس"), vocab), inv, "قلهوحد", 0.24)
    assert not bad.assessable


def test_abstain_flags_only_beyond_every_reciter_excursion():
    ab = fit([("teacher", "acoustic:echo_ms", 0.5), ("teacher", "acoustic:echo_ms", 1.2)],
             {"acoustic:echo_ms": 100, "acoustic:harakat": 100})
    assert ab.decide("teacher", "acoustic:echo_ms", 1.0)[0] == "unsure"
    v, c = ab.decide("teacher", "acoustic:echo_ms", 2.0)
    assert v == "flag" and c > 0.6
    # never misfired on the tuning set and well scored: trusted
    assert ab.decide("teacher", "acoustic:harakat", 0.1)[0] == "flag"
    # no evidence at all: unsure
    assert ab.decide("teacher", "acoustic:f2_z", 5.0)[0] == "unsure"
    assert ab.decide("teacher", "acoustic:echo_ms", None)[0] == "unsure"


def test_group_names():
    assert group_of("phonemes", "phoneme_count", "ghunnah_mushaddadah", "too_short") == "phonemes:nasal"
    assert group_of("phonemes", "phoneme_count", "madd_munfasil", "too_short") == "phonemes:madd"
    assert group_of("acoustic", "echo_ms") == "acoustic:echo_ms"


def test_route_qasr_munfasil_widens_permitted_lengths(quran):
    from tajweed_assessor.assess import Assessor

    class _Al:
        pass
    a = Assessor(_Al(), mode="teacher", quran=quran, abstain=None, route="qasr_munfasil")
    an = a._routed(a.analysis(5, 109))
    m = [i for i in an.instances if i.rule_id == "madd_munfasil"]
    assert m and all(2 in i.expected["harakat"] for i in m)
    b = Assessor(_Al(), mode="teacher", quran=quran, abstain=None)
    assert all(2 not in i.expected["harakat"] for i in b._routed(b.analysis(5, 109)).instances
               if i.rule_id == "madd_munfasil")


def test_pause_turns_munfasil_into_tabii(quran):
    from tajweed_assessor.assess import Assessor

    class _Al:
        pass
    a = Assessor(_Al(), quran=quran, abstain=None)
    words = a.analysis(5, 109).utterance.words
    w = next(i for i, x in enumerate(words) if x.startswith("لَنَ"))
    wasl = [i.rule_id for i in a.analysis(5, 109).instances if i.word == w]
    waqf = [i.rule_id for i in a.analysis(5, 109, pause_after=[w]).instances if i.word == w]
    assert "madd_munfasil" in wasl and "madd_munfasil" not in waqf


def test_textgrid_roundtrip_and_boundary_error(tmp_path):
    g, p = tmp_path / "gold", tmp_path / "pred"
    g.mkdir(); p.mkdir()
    write_textgrid(g / "x.TextGrid", 1.0, {"phones": [(0.1, 0.2, "q"), (0.2, 0.35, "u")]})
    write_textgrid(p / "x.TextGrid", 1.0, {"phones": [(0.11, 0.2, "q"), (0.2, 0.30, "u")]})
    tg = read_textgrid(g / "x.TextGrid")
    assert [x for x in tg["phones"] if x[2]] == [(0.1, 0.2, "q"), (0.2, 0.35, "u")]
    rep = boundary_error(g, p)
    assert rep.n_boundaries == 4
    assert abs(rep.by_class["ALL"]["median"] - 5.0) < 1e-6
    assert rep.by_class["ALL"]["within20"] == 0.75


def test_bundled_abstain_table_loads_and_routes_findings():
    ab = Abstain.load()
    assert ab is not None and {"learner", "teacher"} <= set(ab.table)
    assert len(ab.meta["tuning_reciters"]) == 17
    assert ab.decide("teacher", "phonemes:contradicted", 5.0)[0] == "unsure"
