"""Reading plan (reading.py): pauses, the closure of a stop inside a word, stops, stray sounds."""
import numpy as np

from tajweed_assessor import reading as R
from tajweed_assessor.rules import analyse
from tajweed_assessor.text.phonemizer import phonemize

FS = 0.04      # seconds per frame of the model output
SR = 16000


def _script(quran, s, a, stops=()):
    return R.expected_chars(analyse(phonemize(quran[(s, a)].text, s, a, pause_after=stops)))


def _reading(chars, silences, step=0.12, tail=0.2):
    """A synthetic reading: the letters of ``chars`` one every ``step`` seconds as noise bursts,
    with a silence of the given length before the letters in ``silences`` ({index: seconds}).
    Returns (audio, heard script with frames)."""
    rng = np.random.default_rng(0)
    t, heard, spans = 0.0, [], []
    for i, (c, _) in enumerate(chars):
        t += silences.get(i, 0.0)
        heard.append((c, int(round(t / FS)), int(round((t + step) / FS)) - 1))
        spans.append((t, t + step))
        t += step
    y = 1e-4 * rng.standard_normal(int((t + tail) * SR)).astype(np.float32)
    for a, b in spans:
        y[int(a * SR):int(b * SR)] += 0.1 * rng.standard_normal(int(b * SR) - int(a * SR)).astype(np.float32)
    return y, heard


def _plan(quran, s, a, chars, silences):
    y, heard = _reading(chars, silences)
    full = _script(quran, s, a)
    n_words = len({w for _, w in full})
    plan = R.plan_reading(y, SR, heard, FS, full, n_words, script_with_stop=lambda w: _script(quran, s, a, [w]))
    return plan, y, heard


def test_pauses_finds_a_silence_and_ignores_a_short_gap():
    y, _ = _reading([("ب", 0)] * 10, {4: 0.5, 7: 0.1})
    got = R.pauses(y, SR)
    assert len(got) == 1
    a, b = got[0]
    assert abs(a - 4 * 0.12) < 0.05 and abs(b - (4 * 0.12 + 0.5)) < 0.05


def test_closure_of_a_doubled_stop_is_not_a_pause(quran):
    # 87:14 قَدْ أَفْلَحَ مَن تَزَكَّىٰ read slowly: half a second of silence inside the doubled kaf
    chars = _script(quran, 87, 14)
    text = "".join(c for c, _ in chars)
    k = text.index("كك") + 1
    plan, y, heard = _plan(quran, 87, 14, chars, {k: 0.5})
    assert [(c.w0, c.w1) for c in plan.chunks] == [(0, 4)]
    assert plan.stops() == [] and plan.notes == []
    # the rest of the word, after the silence, is part of the phrase that gets aligned
    assert plan.chunks[0].t1 >= (heard[-1][2] + 1) * FS - 0.05


def test_closure_is_found_when_the_doubled_letter_is_heard_once(quran):
    chars = _script(quran, 87, 14)
    text = "".join(c for c, _ in chars)
    k = text.index("كك") + 1
    y, heard = _reading(chars, {k: 0.5})
    raw = [(c, f0 * FS) for c, f0, _ in heard]
    cut = [(raw[k - 1][1] + 0.12, raw[k][1])]
    stop = lambda w: _script(quran, 87, 14, [w])
    assert R.stop_closures(cut, raw, chars, stop) == [0]
    assert R.stop_closures(cut, raw[:k] + raw[k + 1:], chars, stop) == [0]       # ... heard only before it
    assert R.stop_closures(cut, raw[:k - 1] + raw[k:], chars, stop) == [0]       # ... or only after it


def test_a_stop_between_words_stays_a_stop(quran):
    # 113:1 with a stop after أَعُوذُ: the word loses its last vowel and the next begins afresh
    chars = _script(quran, 113, 1, [1])
    first = next(i for i, (_, w) in enumerate(chars) if w == 2)
    plan, _, _ = _plan(quran, 113, 1, chars, {first: 0.5})
    assert [(c.w0, c.w1) for c in plan.chunks] == [(0, 2), (2, 4)]
    assert plan.stops() == [1]


def test_a_stop_before_a_word_that_begins_with_the_same_stop_letter():
    # مَلِكْ | كَبِير: the kaf is heard on both sides of a real stop, and this is not a closure
    straight = [(c, 0) for c in "مَلِكُ"] + [(c, 1) for c in "كَبِير"]
    stopped = [(c, 0) for c in "مَلِك"] + [(c, 1) for c in "كَبِير"]
    raw = [(c, 0.1 * i + (0.5 if i >= 5 else 0.0)) for i, (c, _) in enumerate(stopped)]
    assert R.stop_closures([(0.5, 0.95)], raw, straight, lambda w: stopped) == []


def test_one_stray_letter_after_the_ayah_is_not_a_repeat(quran):
    # 78:14: a hum after the last word, heard as one meem, must not be taken for «مِنَ» read again
    chars = _script(quran, 78, 14)
    plan, _, _ = _plan(quran, 78, 14, chars + [("م", -1)], {len(chars): 0.6})
    assert [(c.w0, c.w1) for c in plan.ayah_chunks] == [(0, 5)]
    assert len(plan.chunks) == 2 and not plan.chunks[1].in_ayah
    assert not any("read again" in n for n in plan.notes)
    assert any("not part of the ayah" in n for n in plan.notes)
