"""Input checks that run before any rule is judged.

1. **Span.**  Recordings often hold more than the ayah: the istiʿadha or basmala
   before it, «صدق الله العظيم» after it, or the start of the next ayah.  The
   model's greedy transcript is matched against the expected phonetic script
   with free leading and trailing text (semi-global edit distance), on the consonant
   skeleton only, so tajweed errors themselves do not count against the match.  The audio
   outside the matched span is cut off before alignment.
2. **Recognisability.**  When even the best-matching span differs from the
   expected script by more than ``max_cer`` of its length, the model cannot
   follow this recording (noise, a different ayah, a voice it was not trained
   on).  Nothing in it can be judged, so the report says "unassessable"
   instead of listing errors that are really recognition failures.
3. **Pauses.**  A silent gap between two words means the reciter stopped
   there.  The paused word then takes its waqf form and the next its ibtida
   form, so e.g. «لَنَآ ۖ إِنَّكَ» read with a stop is madd tabii (2), not munfasil.

``max_cer`` and the pause threshold were set on the tuning ayat and tuning
reciters only (``validation/heldout.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_CER = 0.30          # skeleton CER; see validation/heldout.py for the tuning-set distribution
MIN_PAUSE_SEC = 0.25    # silent gap between words that counts as a stop
SILENCE_DB = -35.0      # frame RMS relative to the recording's 95th percentile
CROP_MARGIN = (0.15, 0.30)   # seconds kept before / after the matched span


@dataclass
class Span:
    cer: float                   # edit distance / expected length over the matched span
    start: float                 # seconds
    end: float
    extra_before: int            # heard characters before / after the matched span
    extra_after: int

    @property
    def assessable(self) -> bool:
        return self.cer <= MAX_CER


_DROP = set("َُِ۪اۦۥڇ")


def skeleton(script: str) -> str:
    """Consonant skeleton of a phonetic script: vowels, madd letters and the qalqalah mark
    dropped, the ikhfa nasal read as noon, doubled letters single.  Tajweed errors (a madd
    too short, a missing ghunnah or qalqalah) leave it unchanged, so the span check measures
    whether the model followed the words, not whether the tajweed was right."""
    out = []
    for c in script:
        if c in _DROP or c.isspace():
            continue
        c = "ن" if c == "ں" else c
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def greedy_chars(logp: np.ndarray, inv_vocab: Dict[int, str], blank: int = 0) -> List[Tuple[str, int, int]]:
    """Best-path characters with their first and last frame (spaces dropped)."""
    ids = np.asarray(logp).argmax(-1)
    out: List[Tuple[str, int, int]] = []
    prev = None
    for t, i in enumerate(ids):
        i = int(i)
        if i != blank and i == prev and out:
            c, a, _ = out[-1]
            out[-1] = (c, a, t)
        elif i != blank:
            for c in inv_vocab.get(i, ""):
                if not c.isspace():
                    out.append((c, t, t))
        prev = i if i != blank else None
    return out


def semiglobal(ref: str, hyp: str) -> Tuple[int, int, int]:
    """Edit distance of ``ref`` against the best substring of ``hyp``.
    Returns (distance, hyp_start, hyp_end) with hyp_end exclusive."""
    n, m = len(ref), len(hyp)
    # D[i][j]: cost of ref[:i] ending at hyp[:j]; leading hyp is free (D[0][j] = 0)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    S = np.zeros((n + 1, m + 1), dtype=np.int32)       # start index in hyp
    D[:, 0] = np.arange(n + 1)
    S[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])
            dele = D[i - 1, j] + 1
            ins = D[i, j - 1] + 1
            best = min(sub, dele, ins)
            D[i, j] = best
            S[i, j] = S[i - 1, j - 1] if best == sub else (S[i - 1, j] if best == dele else S[i, j - 1])
    j = int(np.argmin(D[n]))
    return int(D[n, j]), int(S[n, j]), j


def locate_span(logp: np.ndarray, inv_vocab: Dict[int, str], expected: str, duration: float,
                blank: int = 0) -> Span:
    chars = []
    for c, a, b in greedy_chars(logp, inv_vocab, blank):
        sk = skeleton(c)
        if sk and not (chars and chars[-1][0] == sk):
            chars.append((sk, a, b))
        elif sk and chars:
            chars[-1] = (sk, chars[-1][1], b)
    ref = skeleton(expected)
    hyp = "".join(c for c, _, _ in chars)
    if not ref:
        return Span(0.0, 0.0, duration, 0, 0)
    if not hyp:
        return Span(1.0, 0.0, duration, 0, 0)
    dist, a, b = semiglobal(ref, hyp)
    fs = duration / max(1, logp.shape[0])
    t0 = chars[a][1] * fs if a < len(chars) else 0.0
    t1 = (chars[b - 1][2] + 1) * fs if b > 0 else duration
    return Span(dist / len(ref), t0, t1, a, len(hyp) - b)


def needs_crop(span: Span, duration: float, min_extra_chars: int = 4) -> bool:
    return span.extra_before >= min_extra_chars or span.extra_after >= min_extra_chars


def crop_bounds(span: Span, duration: float) -> Tuple[float, float]:
    return max(0.0, span.start - CROP_MARGIN[0]), min(duration, span.end + CROP_MARGIN[1])


def word_pauses(y: np.ndarray, sr: int, segments, phones, min_pause: float = MIN_PAUSE_SEC) -> List[int]:
    """Word indices followed by a silent gap of at least ``min_pause`` seconds.

    The window runs from the start of the word's last aligned phone to the end of
    the next word's first phone, because a CTC aligner often stretches one of
    them over the silence."""
    import librosa
    hop, win = int(0.01 * sr), int(0.025 * sr)
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    if not len(rms):
        return []
    ref = np.percentile(rms, 95) + 1e-12
    silent = 20 * np.log10(rms / ref + 1e-12) < SILENCE_DB
    by_word: Dict[int, list] = {}
    for s in segments:
        by_word.setdefault(phones[s.phone_index].word, []).append(s)
    words = sorted(by_word)
    out = []
    for w, w2 in zip(words, words[1:]):
        t0 = by_word[w][-1].start
        t1 = by_word[w2][0].end
        f0, f1 = int(t0 / 0.01), int(t1 / 0.01) + 1
        best = cur = 0
        for s in silent[f0:f1]:
            cur = cur + 1 if s else 0
            best = max(best, cur)
        if best * 0.01 >= min_pause:
            out.append(w)
    return out


def expected_script(an) -> Optional[str]:
    """Expected Quran phonetic script for the analysis' word span (needs quran-transcript)."""
    try:
        from .phonemes import reference_script
    except Exception:       # pragma: no cover - optional extra
        return None
    live = [p for p in an.phones if not p.deleted]
    if not live:
        return None
    w0 = min(p.word for p in live)
    w1 = max(p.word for p in live) + 1
    try:
        return reference_script(an.utterance.surah, an.utterance.ayah, w0, w1)[1].phonemes
    except Exception:
        return None
