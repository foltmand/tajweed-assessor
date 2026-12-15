"""End-to-end wiring on synthetic audio (see tests/synth.py for the caveat)."""
import numpy as np
import pytest

from tajweed_assessor.assess import Assessor, measure_all
from tajweed_assessor.scoring import Reference
from tajweed_assessor.validation import false_flags

from .synth import OracleAligner, render

S, A = 5, 109


@pytest.fixture(scope="module")
def setup(quran):
    oracle = OracleAligner()
    probe = Assessor(oracle, Reference(), "teacher", quran, abstain=None)
    an = probe.analysis(S, A)
    ph = an.phones
    munf = [i.phone_idx[0] for i in an.instances if i.rule_id == "madd_munfasil"]
    ghun = [i.phone_idx[0] for i in an.instances if i.rule_id == "ghunnah_mushaddadah"]
    tabii = [i.phone_idx[0] for i in an.instances if i.rule_id == "madd_tabii"]
    arid = [i.phone_idx[0] for i in an.instances if i.rule_id == "madd_arid"]
    ref = Reference()
    reciters = []
    for r in range(7):
        unit = 0.10 + 0.005 * r
        L = 4 if r % 2 == 0 else 5
        over = {i: L for i in munf}
        over.update({i: [2, 4, 6][r % 3] for i in arid})
        y, segs = render(ph, unit=unit, harakat_override=over, seed=r, jitter=0.04)
        oracle.register(y, segs)
        reciters.append((f"R{r}", y))
        _, measured = measure_all(an, y, 16000, segs)
        for k, m in measured.items():
            ref.add(k, f"R{r}", m)
    return oracle, ref, an, reciters, munf, ghun, tabii


def learner(setup, quran, mode, **kw):
    oracle, ref, an, _, munf, ghun, tabii = setup
    y, segs = render(an.phones, unit=0.115, seed=99, jitter=0.03, **kw)
    oracle.register(y, segs)
    return Assessor(oracle, ref, mode, quran, abstain=None).assess(y, S, A)


def test_correct_learner_no_flags(setup, quran):
    _, _, _, _, munf, _, _ = setup
    for mode in ("learner", "teacher"):
        rep = learner(setup, quran, mode, harakat_override={i: 4 for i in munf})
        assert rep.errors == [], rep.summary()


def test_short_munfasil_is_khafi_teacher_only(setup, quran):
    _, _, _, _, munf, _, _ = setup
    over = {i: 2 for i in munf}
    t = learner(setup, quran, "teacher", harakat_override=over)
    assert any(e.rule_id == "madd_munfasil" and e.lahn == "khafi" for e in t.errors), t.summary()
    l = learner(setup, quran, "learner", harakat_override=over)
    assert not any(e.rule_id == "madd_munfasil" for e in l.errors), l.summary()


def test_dropped_natural_madd_is_jali_in_both_modes(setup, quran):
    _, _, an, _, munf, _, tabii = setup
    over = {i: 4 for i in munf}
    over[tabii[0]] = 0.8
    for mode in ("learner", "teacher"):
        rep = learner(setup, quran, mode, harakat_override=over)
        hits = [e for e in rep.errors if e.rule_id == "madd_tabii" and e.lahn == "jali"]
        assert hits, rep.summary()
        assert hits[0].char_offset == an.phones[tabii[0]].char   # exact position in the verse


def test_missing_ghunnah_flagged_in_teacher_mode(setup, quran):
    _, _, _, _, munf, ghun, _ = setup
    rep = learner(setup, quran, "teacher", harakat_override={i: 4 for i in munf}, no_nasal=set(ghun))
    assert any(e.rule_id == "ghunnah_mushaddadah" and e.failure == "no_nasal" for e in rep.errors), rep.summary()


def test_zero_false_flags_leave_one_reciter_out(setup, quran):
    oracle, ref, an, reciters, *_ = setup
    for mode in ("learner", "teacher"):
        a = Assessor(oracle, ref, mode, quran, abstain=None)
        for name, y in reciters:
            rep = a.assess(y, S, A, exclude_reciter=name)
            assert rep.errors == [], (name, rep.summary())


def test_missing_qalqalah_flagged_in_teacher_mode(setup, quran):
    _, _, an, _, munf, _, _ = setup
    q = [i.phone_idx[0] for i in an.instances if i.rule_id.startswith("qalqalah")]
    rep = learner(setup, quran, "teacher", harakat_override={i: 4 for i in munf}, no_burst=set(q))
    assert any(e.rule_id.startswith("qalqalah") and e.failure == "no_burst" for e in rep.errors), rep.summary()
