"""A recording whose first or last word the model did not find is read again with silence added
at both ends (Assessor._edge_retry)."""
import numpy as np

from tajweed_assessor import reading as R
from tajweed_assessor.assess import EDGE_PADS, Assessor

SR = 16000
HOP = 640          # samples per frame of the model output (40 ms)
T = 50             # frames of the recording itself


class Model:
    """Stands in for the aligner: one frame per 640 samples, each frame filled with the number
    of samples of silence found before the recording (0 for the recording as cut)."""

    def __init__(self):
        self.calls = []
        self.last_emission = None

    def emit(self, wav):
        lead = int(np.flatnonzero(wav)[0]) if np.any(wav) else 0
        self.calls.append(lead)
        frames = len(wav) // HOP
        em = np.full((frames, 3), float(lead), dtype=np.float32)
        em[:, 1] = np.arange(frames)                   # frame index in this reading
        self.last_emission = em
        return em


def _plan(found_to, ok=True, last=3):
    """A plan that found words 0 .. found_to - 1 of an ayah of ``last + 1`` words."""
    chunks = [R.Chunk(0.0, 2.0, 0, found_to)] if found_to else []
    return R.Plan(chunks, last + 1, 0.0 if ok else 0.9, found_to / (last + 1), [], 0, last)


def _assessor(pads=EDGE_PADS):
    return Assessor(Model(), abstain=None, norms=None, edge_pads=pads)


def _audio():
    return np.ones(T * HOP, dtype=np.float32)


def test_default_pads():
    assert EDGE_PADS == (0.24, 0.48)
    assert _assessor().edge_pads == (0.24, 0.48)


def test_a_recording_with_its_first_and_last_word_found_is_read_once():
    A, y = _assessor(), _audio()
    em, plan = A.aligner.emit(y), _plan(4)
    A.aligner.calls.clear()
    em2, plan2 = A._edge_retry(y, SR, em, plan, lambda e: 1 / 0)
    assert em2 is em and plan2 is plan and A.aligner.calls == [] and plan.notes == []


def test_a_missing_last_word_is_looked_for_with_silence_added():
    A, y = _assessor(), _audio()
    em = A.aligner.emit(y)
    seen = []

    def plan_for(e):
        seen.append(e)
        return _plan(4)                                 # with the silence every word is found

    em2, plan2 = A._edge_retry(y, SR, em, _plan(3), plan_for)
    n = int(round(0.24 * SR))
    assert A.aligner.calls == [0, n]                    # one more reading, 0.24 s of silence in front
    assert em2 is seen[0] and em2.shape == em.shape
    # the frames kept are the recording's own: the 6 frames of silence in front are cut off
    assert em2[0, 1] == n // HOP and em2[-1, 1] == n // HOP + T - 1
    assert plan2.judged_words().keys() == {0, 1, 2, 3}
    assert any("0.24 s of silence" in note for note in plan2.notes)
    assert A.aligner.last_emission is em2


def test_the_second_length_is_tried_when_the_first_does_not_help():
    A, y = _assessor(), _audio()
    em = A.aligner.emit(y)
    plans = iter([_plan(3), _plan(4)])
    em2, plan2 = A._edge_retry(y, SR, em, _plan(3), lambda e: next(plans))
    assert A.aligner.calls == [0, int(round(0.24 * SR)), int(round(0.48 * SR))]
    assert em2[0, 0] == int(round(0.48 * SR))
    assert any("0.48 s of silence" in note for note in plan2.notes)


def test_nothing_changes_when_no_length_helps():
    A, y = _assessor(), _audio()
    em, first = A.aligner.emit(y), _plan(3)
    em2, plan2 = A._edge_retry(y, SR, em, first, lambda e: _plan(3))
    assert em2 is em and plan2 is first and first.notes == []
    assert len(A.aligner.calls) == 3 and A.aligner.last_emission is em


def test_a_better_first_length_is_kept_when_the_second_is_worse():
    A, y = _assessor(), _audio()
    em = A.aligner.emit(y)
    # the ayah has 6 words; as cut 3 are found, with 0.24 s 5, with 0.48 s 4
    plans = iter([_plan(5, last=5), _plan(4, last=5)])
    em2, plan2 = A._edge_retry(y, SR, em, _plan(3, last=5), lambda e: next(plans))
    assert len(plan2.judged_words()) == 5 and em2[0, 0] == int(round(0.24 * SR))
    assert any("0.24 s of silence" in note for note in plan2.notes)


def test_a_recording_that_could_not_be_followed_is_read_again():
    A, y = _assessor(), _audio()
    em = A.aligner.emit(y)
    em2, plan2 = A._edge_retry(y, SR, em, _plan(4, ok=False), lambda e: _plan(4))
    assert plan2.assessable and em2 is not em


def test_a_reading_that_cannot_be_judged_never_replaces_one_that_can():
    A, y = _assessor(), _audio()
    em, first = A.aligner.emit(y), _plan(3)
    em2, plan2 = A._edge_retry(y, SR, em, first, lambda e: _plan(4, ok=False))
    assert em2 is em and plan2 is first


def test_no_pads_means_every_recording_is_read_once():
    A, y = _assessor(pads=()), _audio()
    em, first = A.aligner.emit(y), _plan(3)
    A.aligner.calls.clear()
    em2, plan2 = A._edge_retry(y, SR, em, first, lambda e: 1 / 0)
    assert em2 is em and plan2 is first and A.aligner.calls == []


def test_breath_groups_keep_their_loose_boundaries_in_recording_time():
    from types import SimpleNamespace as NS
    from tajweed_assessor.align import Segment

    class Al:
        def align(self, wav, sr, phones, emission=None):
            return [Segment(0, "a", 0.10, 0.50, loose_end=(0.30, 0.90)), Segment(1, "l", 0.50, 1.00, loose_start=(0.30, 0.90))]

    A = Assessor(Al(), abstain=None, norms=None)
    an = NS(phones=[NS(sym="x")] * 5 + [NS(sym="a"), NS(sym="l")])
    part = NS(chunk=NS(t0=2.0, t1=4.0), offset=5, local=[0, 1], t0=0.0, t1=0.0, f0=0, f1=0, aligned=True)
    em = np.zeros((200, 3), dtype=np.float32)
    segs = A._align_parts(an, [part], np.zeros(8 * SR, dtype=np.float32), SR, em, 0.04)
    assert [s.phone_index for s in segs] == [5, 6]
    assert abs(segs[0].start - 2.10) < 1e-6 and abs(segs[0].end - 2.50) < 1e-6
    assert all(abs(x - y) < 1e-6 for x, y in zip(segs[0].loose_end, (2.30, 2.90)))
    assert all(abs(x - y) < 1e-6 for x, y in zip(segs[1].loose_start, (2.30, 2.90)))
    assert segs[0].loose_start is None and segs[1].loose_end is None
