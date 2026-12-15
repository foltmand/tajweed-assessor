"""Pooled norms (norms.py), the route options in scoring, and the confidence curves."""
import numpy as np
import pytest

from tajweed_assessor import confidence as CF
from tajweed_assessor import norms as N
from tajweed_assessor.config import get_mode
from tajweed_assessor.scoring import score_norms

U0 = 0.15


def _norms(seed=0):
    """Pools from 8 synthetic reciters: separated madd about 0.9 s, natural madd about 0.33 s."""
    rng = np.random.default_rng(seed)
    obs = []
    for r in range(8):
        for _ in range(40):
            obs.append((f"r{r}", "seconds", "madd_munfasil", "", float(np.exp(rng.normal(np.log(0.90), 0.12))), U0))
            obs.append((f"r{r}", "seconds", "madd_tabii", "", float(np.exp(rng.normal(np.log(0.33), 0.15))), U0))
    return N.fit(obs, u0=U0, n_recordings=320)


def test_flag_needs_a_value_beyond_every_reciter_by_a_margin():
    nm = _norms()
    key, pool = nm.find("seconds", "madd_munfasil")
    assert key == "seconds|madd_munfasil|" and pool.n == 320
    lowest = float(np.exp(pool.q[0]))
    assert nm.decide("seconds", "madd_munfasil", 0.90, "both", "", U0).status == "ok"
    # just under the shortest reciter value: unusual, not an error
    v = nm.decide("seconds", "madd_munfasil", 0.97 * lowest, "both", "", U0)
    assert v.status == "unsure" and v.side == "low"
    v = nm.decide("seconds", "madd_munfasil", 0.33, "both", "", U0)
    assert v.status == "flag" and v.side == "low" and v.excess > 0 and v.beyond > N.KAPPA
    v = nm.decide("seconds", "madd_munfasil", 4.0, "both", "", U0)
    assert v.status == "flag" and v.side == "high"


def test_a_pool_that_is_too_small_cannot_flag():
    obs = [(f"r{i % 3}", "seconds", "madd_munfasil", "", 0.9, U0) for i in range(12)]
    nm = N.fit(obs, u0=U0, n_recordings=12)
    assert nm.decide("seconds", "madd_munfasil", 0.2, "both", "", U0).status != "flag"


def test_own_harakah_scaling_follows_tempo_only_for_tempo_following_sounds():
    nm = _norms()
    slow = 2 * U0
    # a natural madd twice as long from a reader twice as slow is the same reading
    a = nm.decide("seconds", "madd_tabii", 0.33, "both", "", U0)
    b = nm.decide("seconds", "madd_tabii", 0.66, "both", "", slow)
    assert a.status == b.status == "ok" and abs(a.z - b.z) < 1e-6
    # a held sound is judged in plain seconds on the short side
    c = nm.decide("seconds", "madd_munfasil", 0.33, "both", "", slow)
    assert c.status == "flag"


def test_norms_round_trip_keeps_verdicts_and_confidence():
    nm = _norms()
    nm.confidence = CF.ErrorModel({"madd_munfasil|low|any": CF.Curve([-6.0, 0.0], [0.9, 0.1], 100)})
    back = N.Norms.from_dict(nm.to_dict())
    for x in (0.2, 0.5, 0.9, 2.0):
        a, b = nm.decide("seconds", "madd_munfasil", x, "both", "", U0), back.decide("seconds", "madd_munfasil", x, "both", "", U0)
        assert a.status == b.status and abs(a.z - b.z) < 1e-3     # the table is stored rounded
    # ... so a table read back from its file is the one to judge with: saving it again changes nothing
    assert N.Norms.from_dict(back.to_dict()).to_dict() == back.to_dict()
    assert back.p_error("madd_munfasil", "too_short", -3.0) == pytest.approx(0.5)
    assert back.p_error("madd_munfasil", "too_long", 3.0) is None
    assert back.p_error("shaddah", "not_geminated", -3.0) is None


@pytest.fixture(scope="module")
def munfasil(analyses):
    return next(i for i in analyses[(5, 109)].instances if i.rule_id == "madd_munfasil")


def _status(inst, seconds, route, nm):
    fs, _ = score_norms(inst, {"seconds": seconds}, nm, get_mode("teacher"), U0, route)
    return [(f.failure, f.status) for f in fs]


def test_short_separated_madd_by_route(munfasil):
    nm = _norms()
    # the Shatibiyyah: an error.  A route that shortens it: nothing.  Route not known: unsure.
    assert _status(munfasil, 0.33, "shatibiyyah", nm) == [("too_short_severe", "flag")]
    assert _status(munfasil, 0.33, "qasr_munfasil", nm) == []
    assert _status(munfasil, 0.33, "unknown", nm) == [("too_short_severe", "unsure")]
    for route in ("shatibiyyah", "qasr_munfasil", "unknown"):
        assert _status(munfasil, 0.90, route, nm) == []
        assert _status(munfasil, 4.0, route, nm) == [("too_long", "flag")]


# ------------------------------------------------------------------ confidence
def _labelled(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(-2.0, 2.0, n)
    p = 1.0 / (1.0 + np.exp(1.5 * (z + 2.0)))          # shorter (more negative z) is more often an error
    return z, rng.random(n) < p, p


def test_curve_is_monotone_bounded_and_calibrated():
    z, err, _ = _labelled(4000, 0)
    c = CF.fit_curve(z, err)
    grid = np.linspace(-9, 5, 60)
    p = np.array([c(g) for g in grid])
    assert np.all(np.diff(p) <= 1e-12) and p.min() >= CF.P_FLOOR and p.max() <= 1 - CF.P_FLOOR
    assert c(-6.0) > 0.9 and c(2.0) < 0.1
    z2, err2, _ = _labelled(4000, 1)                    # fresh data
    table, brier, ece = CF.reliability([c(v) for v in z2], err2)
    assert ece < 0.04 and brier < 0.15
    assert CF.fit_curve(z[:10], err[:10]) is None       # too few values to fit


def test_model_strata_fallback_and_speaker_grouped_folds():
    z, err, _ = _labelled(1200, 2)
    rows = [dict(rule="noon_ikhfa", z=float(a), err=bool(b), both=i % 2 == 0, speaker=f"s{i % 30}")
            for i, (a, b) in enumerate(zip(z, err))]
    rows += [dict(rule="madd_munfasil", z=float(a), err=bool(b), both=i < 20, speaker=f"s{i % 30}")
             for i, (a, b) in enumerate(zip(z[:400], err[:400]))]
    m = CF.fit_model(rows)
    assert {"noon_ikhfa|low|any", "noon_ikhfa|low|both", "noon_ikhfa|low|acoustic"} <= set(m.curves)
    assert "madd_munfasil|low|both" not in m.curves     # 20 values: falls back to the rule's pooled curve
    assert m.p_error("madd_munfasil", "too_short", -4.0, both=True) == m.curves["madd_munfasil|low|any"](-4.0)
    assert m.p_error("noon_ikhfa", "too_long", 4.0) is None and m.p_error("noon_ikhfa", "too_short", None) is None
    back = CF.ErrorModel.from_dict(m.to_dict())
    assert back.p_error("noon_ikhfa", "too_short", -3.3, True) == pytest.approx(m.p_error("noon_ikhfa", "too_short", -3.3, True), abs=1e-3)
    pred = CF.cross_validate(rows, folds=5, seed=0)
    assert np.isfinite(pred).all()
    _, _, ece = CF.reliability(pred, [r["err"] for r in rows])
    assert ece < 0.08


# ------------------------------------------------------------------ two detectors, one fault
class _Heard:
    """A phonemes detector that reports the doubled noon of 5:109 as not held."""
    def __init__(self, inst, on=True):
        self.inst, self.on = inst, on

    def judge(self, view, heard, mode):
        from tajweed_assessor.phonemes import PhonemeFinding
        i = self.inst
        return [PhonemeFinding(i.rule_id, i.word, i.char, list(i.phone_idx), "not_geminated", "jali", "tajweed",
                               "نننن", "ن", 4.0, 1.0, [4.0])] if self.on else []


def _ghunnah_report(analyses, quran, seconds, heard_too, kappa_both=N.KAPPA_BOTH):
    import copy
    from types import SimpleNamespace as NS
    from tajweed_assessor.assess import Assessor, Measurement
    rng = np.random.default_rng(0)
    obs = [(f"r{r}", "seconds", "ghunnah_mushaddadah", "", float(np.exp(rng.normal(np.log(0.80), 0.2))), U0)
           for r in range(8) for _ in range(40)]
    nm = N.fit(obs, u0=U0, n_recordings=320, kappa_both=kappa_both)
    an = copy.deepcopy(analyses[(5, 109)])
    inst = next(i for i in an.instances if i.rule_id == "ghunnah_mushaddadah")
    asr = Assessor(lambda *a: [], mode="teacher", quran=quran, abstain=None, norms=nm, phonemes=_Heard(inst, heard_too))
    part = NS(aligned=True, heard="x", judged=(0, len(an.utterance.words)), offset=0, local=list(range(len(an.phones))))
    ms = Measurement(5, 109, an, [], NS(unit=U0, unit_n=30), {inst.key(5, 109): {"seconds": seconds}}, "x", None, [],
                     0.0, "ok", [], parts=[part])
    rep = asr.judge(ms)
    pool = nm.pools["seconds|ghunnah_mushaddadah|"]
    return rep, float(np.exp(pool.q[0])), pool.spreads(N.SPREAD_FLOOR["seconds"])[0]


def test_two_detectors_need_half_the_margin(analyses, quran):
    _, lowest, spread = _ghunnah_report(analyses, quran, 0.8, False)
    between = lowest * float(np.exp(-1.1 * spread))        # beyond the reciters by 1.1 spreads: between the two margins
    tier = lambda rep: ("flag" if rep.errors else "unsure" if rep.unsure else "ok")
    # the length alone: unusual, not an error
    rep, _, _ = _ghunnah_report(analyses, quran, between, False)
    assert tier(rep) == "unsure" and rep.unsure[0].detector == "acoustic"
    # the model also heard a single noon: an error
    rep, _, _ = _ghunnah_report(analyses, quran, between, True)
    assert tier(rep) == "flag" and rep.errors[0].detector == "both"
    assert rep.errors[0].failure == "too_short" and rep.errors[0].ph_failure == "not_geminated"
    # ... unless the shortcut is switched off, or the length is inside what reciters do
    assert tier(_ghunnah_report(analyses, quran, between, True, kappa_both=None)[0]) == "unsure"
    rep, _, _ = _ghunnah_report(analyses, quran, lowest * 1.02, True)
    assert tier(rep) == "unsure" and rep.unsure[0].detector == "both"
    # far beyond the reciters the length alone is enough
    assert tier(_ghunnah_report(analyses, quran, lowest * float(np.exp(-2.0 * spread)), False)[0]) == "flag"


# ------------------------------------------------------------------ a boundary in a blank stretch
def test_a_length_flag_must_hold_wherever_the_loose_boundary_is(munfasil):
    nm = _norms()
    mode = get_mode("teacher")
    st = lambda m, **kw: [(f.failure, f.status) for f in score_norms(munfasil, m, nm, mode, U0, "shatibiyyah", **kw)[0]]
    # too short as measured, and still too short at the longest its loose boundary allows: an error
    assert st({"seconds": 0.33, "seconds_max": 0.40, "seconds_min": 0.33}) == [("too_short_severe", "flag")]
    # as long as reciters make it if the boundary lies later in the blank stretch: unsure
    assert st({"seconds": 0.33, "seconds_max": 0.90, "seconds_min": 0.33}) == [("too_short_severe", "unsure")]
    # too long as measured, as reciters make it if the boundary lies earlier: unsure
    assert st({"seconds": 4.0, "seconds_max": 4.0, "seconds_min": 0.90}) == [("too_long", "unsure")]
    assert st({"seconds": 4.0, "seconds_max": 4.0, "seconds_min": 3.9}) == [("too_long", "flag")]
    # the check can be switched off, and a sound with firm boundaries is judged as before
    assert st({"seconds": 0.33, "seconds_max": 0.90, "seconds_min": 0.33}, loose_boundary=False) == [("too_short_severe", "flag")]
    assert st({"seconds": 0.33}) == [("too_short_severe", "flag")]
    v = score_norms(munfasil, {"seconds": 0.33, "seconds_max": 0.90}, nm, mode, U0, "shatibiyyah")[1]["seconds"]
    assert v.loose and not v.can_flag and v.status == "unsure"


def test_lengths_at_the_ends_of_a_blank_stretch(munfasil):
    from tajweed_assessor.acoustics import SpeakerNorm, measure_instance
    from tajweed_assessor.align import Segment
    from tajweed_assessor.rules import analyse_text
    an = analyse_text("قُلْ هُوَ ٱللَّهُ أَحَدٌ", 112, 1)
    inst = next(i for i in an.instances if "duration" in i.measures)
    k = inst.phone_idx[0]
    surf = [j for j, p in enumerate(an.phones) if not p.deleted]
    segs = [Segment(j, an.phones[j].sym, 0.2 * n, 0.2 * n + 0.2) for n, j in enumerate(surf)]
    y = np.zeros(int(16000 * (0.2 * len(surf) + 0.5)), dtype=np.float32)
    norm = SpeakerNorm(unit=0.15, max_formant=5000.0)
    plain = measure_instance(inst, y, 16000, segs, an.phones, norm)
    assert "seconds_max" not in plain and "seconds_min" not in plain
    n = surf.index(k)
    t1 = segs[n].end
    segs[n].loose_end = (t1 - 0.05, t1 + 0.60)            # this sound ends somewhere in here
    segs[n + 1].loose_start = (t1 - 0.05, t1 + 0.60)
    m = measure_instance(inst, y, 16000, segs, an.phones, norm)
    assert abs(m["seconds"] - plain["seconds"]) < 1e-9
    assert abs(m["seconds_max"] - (plain["seconds"] + 0.60)) < 1e-6
    assert abs(m["seconds_min"] - (plain["seconds"] - 0.05)) < 1e-6
