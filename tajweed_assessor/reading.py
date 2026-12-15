"""What the reader actually read: breath groups, stops, repeated phrases and extra speech.

Forced alignment assumes the ayah is read once, straight through.  Certified
reciters do not always do that.  They stop inside an ayah (so the stopped word
takes its waqf form: «لَنَآ» before a stop is a natural madd, not munfasil), they
go back a few words after a breath and repeat them, and their files carry the
istiʿadha or basmala before the ayah.  Each of these used to end up as a false
flag, because the aligner squeezed the unexpected audio into the nearest phone.

This module works out the *reading plan* before anything is aligned:

1. the recording is cut at its silent pauses into breath groups (chunks);
2. each chunk's heard script (the CTC model's best path) is matched against the
   ayah's expected script on the consonant skeleton, which gives the word span
   the chunk covers, or shows that the chunk is not part of the ayah;
3. a pause that falls inside a word (the closure of a doubled stop) is not a
   stop: its two chunks are merged;
4. where a word is read more than once, its last reading is the one judged.

The plan is then turned into one *performed* analysis: every chunk in waqf form
at its end and ibtida form at its start, aligned separately on its own stretch
of audio.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MIN_PAUSE_SEC = 0.30     # pause that may be a stop (checked against the words afterwards)
SILENCE_DB = -35.0       # silence: frame RMS relative to the recording's 95th percentile
PAUSE_DB = -25.0         # pause: a room's echo keeps a stop above SILENCE_DB for most of its length
PAUSE_BRIDGE = 0.05      # a blip this short does not end a pause
TAIL_CHARS = 4           # letters of heard script that show how a word before a pause was ended
FLOOR_MARGIN_DB = 8.0    # ... or this close to the recording's own noise floor (2nd percentile)
FLOOR_CAP_DB = -15.0     # the floor rule never calls anything louder than this silent
MAX_CHUNK_CER = 0.45     # a chunk further than this from every part of the ayah is extra speech
MAX_CER = 0.30           # the ayah chunks together: beyond this the model cannot follow the recording
MIN_COVERAGE = 0.5       # share of the ayah's words that must be found
STOPS = set("ءبتجدطقكض")   # letters made with a closure: a silence is part of the sound
CLOSURE_MAX_COST = 1     # letters by which the script around a closure may differ from the word
CLOSURE_MARGIN = 2       # ... and by how many more it must differ from a stop and a fresh start

_DROP = set("َُِ۪اۦۥڇـ")


def skeleton_chars(chars: Sequence[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """Consonant skeleton with a payload per character (word index or frame): vowels, madd
    letters and the qalqalah mark dropped, the ikhfa nasal read as noon, doubles merged."""
    out: List[Tuple[str, int]] = []
    for c, w in chars:
        if c in _DROP or c.isspace():
            continue
        c = "ن" if c == "ں" else c
        if out and out[-1][0] == c:
            continue
        out.append((c, w))
    return out


def silences(y: np.ndarray, sr: int, min_sil: float = 0.12, db: float = SILENCE_DB) -> List[Tuple[float, float]]:
    """Silent stretches (start, end) in seconds.

    A frame is silent when its RMS is ``db`` below the recording's 95th percentile, or, in a
    recording whose pauses never get that quiet (room echo, a noisy line), within
    ``FLOOR_MARGIN_DB`` of the recording's own noise floor.  The floor rule is capped at
    ``FLOOR_CAP_DB`` so that quiet speech sounds are not taken for silence."""
    hop, win = int(0.01 * sr), int(0.025 * sr)
    if len(y) < win:
        return []
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx].astype(np.float64) ** 2, axis=1))
    level = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12) + 1e-12)
    floor = float(np.percentile(level, 2))
    thr = float(np.clip(floor + FLOOR_MARGIN_DB, db, FLOOR_CAP_DB))
    silent = level < thr
    out, start = [], None
    for i, s in enumerate(list(silent) + [False]):
        if s and start is None:
            start = i
        elif not s and start is not None:
            a, b = start * hop / sr, (i * hop + win - hop) / sr
            if b - a >= min_sil:
                out.append((a, b))
            start = None
    return out


def pauses(y: np.ndarray, sr: int, min_pause: float = MIN_PAUSE_SEC) -> List[Tuple[float, float]]:
    """Pauses long enough to be stops, each as the stretch (start, end) to cut out of the audio.

    A pause is ``min_pause`` or more of audio below ``PAUSE_DB`` (or below the silence threshold
    of :func:`silences`, if that is higher).  In a room with echo the reciter's last sound decays
    through most of a pause, so only its silent core is cut out; a pause with no silent core is
    cut at its quietest point."""
    hop, win = int(0.01 * sr), int(0.025 * sr)
    if len(y) < win:
        return []
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx].astype(np.float64) ** 2, axis=1))
    level = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12) + 1e-12)
    thr = float(np.clip(float(np.percentile(level, 2)) + FLOOR_MARGIN_DB, SILENCE_DB, FLOOR_CAP_DB))
    quiet = level < max(thr, PAUSE_DB)
    bridge = int(round(PAUSE_BRIDGE * sr / hop))
    k = 0
    while k < n:                                   # bridge short blips inside a pause
        if not quiet[k]:
            j = k
            while j < n and not quiet[j]:
                j += 1
            if 0 < k and j < n and j - k <= bridge:
                quiet[k:j] = True
            k = j
        else:
            k += 1
    out, start = [], None
    for i, q in enumerate(list(quiet) + [False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * hop / sr >= min_pause:
                deep = np.flatnonzero(level[start:i] < thr)
                if len(deep):
                    out.append(((start + deep[0]) * hop / sr, ((start + deep[-1]) * hop + win) / sr))
                else:
                    t = (start + int(np.argmin(level[start:i]))) * hop / sr + 0.5 * win / sr
                    out.append((t, t))
            start = None
    return out


def _edit_prefix(ref: str, hyp: str, anchored: bool) -> Tuple[int, int, int]:
    """Edit distance of ``ref`` against a substring of ``hyp`` (free end; free start unless
    ``anchored``, which pins the substring to hyp[0]).  Returns (distance, start, end)."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    S = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    if anchored:
        D[0, :] = np.arange(m + 1)
    else:
        S[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        r = ref[i - 1]
        for j in range(1, m + 1):
            sub = D[i - 1, j - 1] + (r != hyp[j - 1])
            dele = D[i - 1, j] + 1
            ins = D[i, j - 1] + 1
            best = min(sub, dele, ins)
            D[i, j] = best
            S[i, j] = S[i - 1, j - 1] if best == sub else (S[i - 1, j] if best == dele else S[i, j - 1])
    j = int(np.argmin(D[n]))
    return int(D[n, j]), int(S[n, j]), j


RESTART_GAIN = 4          # letters of mismatch a split must remove to count as a restart


def _split_restart(t0: float, t1: float, ids: List[int], hs, E: str, frame_sec: float):
    """A reader who goes back and reads a phrase again without pausing: one breath group whose
    letters fit the ayah badly as one stretch but well as two.  Returns the group, split at the
    restart if there is one."""
    H = "".join(hs[i][0] for i in ids)
    d = _edit_prefix(H, E, anchored=False)[0]
    if d < RESTART_GAIN or len(H) < 2 * RESTART_GAIN:
        return [(t0, t1, ids)]
    best, cut = d, None
    for k in range(RESTART_GAIN, len(H) - RESTART_GAIN + 1):
        c = _edit_prefix(H[:k], E, anchored=False)[0] + _edit_prefix(H[k:], E, anchored=False)[0]
        if c < best:
            best, cut = c, k
    if cut is None or d - best < RESTART_GAIN:
        return [(t0, t1, ids)]
    t = hs[ids[cut]][1] * frame_sec
    return [(t0, t, ids[:cut]), (t, t1, ids[cut:])]


def _dist(a: str, b: str) -> int:
    """Plain edit distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _collapsed(chars) -> List[Tuple[str, int]]:
    """(char, payload) with spaces left out and a repeated letter kept once: the script writes a
    doubled or lengthened sound as a run of one letter, and the model may hear the run or not."""
    out: List[Tuple[str, int]] = []
    for c, w in chars:
        if c.isspace() or (out and out[-1][0] == c):
            continue
        out.append((c, w))
    return out


def _text(chars) -> str:
    return "".join(c for c, _ in chars)


def _stop_forms(expected, script_with_stop) -> Tuple[List[str], List[str]]:
    """How the ayah's words end when the reader stops on them, and how the words after a stop
    begin (the ayah's own end and beginning included)."""
    straight = _text(_collapsed(expected))
    tails, heads = [straight], [straight]
    words = sorted({w for _, w in expected})
    for w in words[:-1]:
        s = script_with_stop(w) if script_with_stop is not None else expected
        tails.append(_text(_collapsed((c, ww) for c, ww in s if ww <= w)))
        heads.append(_text(_collapsed((c, ww) for c, ww in s if ww > w)))
    return tails, heads


def stop_closures(cuts: Sequence[Tuple[float, float]], raw: Sequence[Tuple[str, float]],
                  expected: Sequence[Tuple[str, int]], script_with_stop=None,
                  t0: float = 0.0, t1: float = float("inf")) -> List[int]:
    """Indices of the cuts that are the closure of a stop inside a word, not pauses.

    A slow reader holds the closure of a doubled stop (تَزَكَّىٰ, ثَجَّاجًا) for longer than
    ``MIN_PAUSE_SEC``, and the word goes on after the silence.  The script heard on the two
    sides shows which of the two it is: the inside of one word of the ayah with a stop letter at
    the silence, or a word ended the way a stop ends it followed by a word begun afresh.  A cut
    is a closure only when the first reading fits within ``CLOSURE_MAX_COST`` letters and fits
    better than the second by ``CLOSURE_MARGIN``; anything less clear stays a pause, which the
    later steps check against the words.

    raw: (char, seconds) of the heard script; expected: (char, word) read straight through."""
    X = _collapsed(expected)
    xs, xw = _text(X), [w for _, w in X]
    inside = [p for p in range(1, len(X)) if xw[p - 1] == xw[p] and (xs[p - 1] in STOPS or xs[p] in STOPS)]
    if not inside or not cuts:
        return []
    forms = None
    out: List[int] = []
    for k, (a, b) in enumerate(cuts):
        mid = 0.5 * (a + b)
        left = _text(_collapsed((c, 0) for c, t in raw if t0 <= t < mid))[-TAIL_CHARS:]
        right = _text(_collapsed((c, 0) for c, t in raw if mid <= t <= t1))
        # a doubled letter heard on both sides of its own closure is one letter of the word
        cont = (right[1:] if left and right[:1] == left[-1:] else right)[:TAIL_CHARS]
        right = right[:TAIL_CHARS]
        if len(left) < 2 or not cont:
            continue
        c_in = min(_dist(left, xs[max(0, p - len(left)):p]) + _dist(cont, xs[p:p + len(cont)]) for p in inside)
        if c_in > CLOSURE_MAX_COST:
            continue
        if forms is None:
            forms = _stop_forms(expected, script_with_stop)
        c_stop = (min(_dist(left, t[-len(left):]) for t in forms[0])
                  + min(_dist(right, h[:len(right)]) for h in forms[1]))
        if c_stop >= c_in + CLOSURE_MARGIN:
            out.append(k)
    return out


@dataclass
class Chunk:
    t0: float                 # seconds: the breath group in the audio
    t1: float
    w0: int = -1              # words [w0, w1) of the ayah, or -1 for extra speech
    w1: int = -1
    dist: int = 0             # skeleton edit distance of the chunk to those words
    n: int = 0                # heard skeleton length
    stop_after: bool = True   # a real stop follows (False for the last chunk of the file)

    @property
    def in_ayah(self) -> bool:
        return self.w0 >= 0


@dataclass
class Plan:
    chunks: List[Chunk]
    n_words: int              # words expected (the whole ayah, or the span that was asked for)
    cer: float
    coverage: float
    notes: List[str] = field(default_factory=list)
    first_word: int = 0
    last_word: int = 0

    @property
    def assessable(self) -> bool:
        return self.cer <= MAX_CER and self.coverage >= MIN_COVERAGE

    @property
    def ayah_chunks(self) -> List[Chunk]:
        return [c for c in self.chunks if c.in_ayah]

    def judged_words(self) -> Dict[int, int]:
        """word -> index (in ayah_chunks) of the chunk holding its last reading."""
        out: Dict[int, int] = {}
        for k, c in enumerate(self.ayah_chunks):
            for w in range(c.w0, c.w1):
                out[w] = k
        return out

    def stops(self) -> List[int]:
        """Words after which the reader stopped inside the ayah."""
        return sorted({c.w1 - 1 for c in self.ayah_chunks if c.w1 - 1 < self.last_word})


def _heard_skeleton(heard: Sequence[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    for c, f0, f1 in heard:
        if c in _DROP or c.isspace():
            continue
        c = "ن" if c == "ں" else c
        if out and out[-1][0] == c:
            out[-1] = (c, out[-1][1], f1)
        else:
            out.append((c, f0, f1))
    return out


def plan_reading(y: np.ndarray, sr: int, heard: Sequence[Tuple[str, int, int]], frame_sec: float,
                 expected: Sequence[Tuple[str, int]], n_words: int,
                 min_pause: float = MIN_PAUSE_SEC, margin: Tuple[float, float] = (0.15, 0.30),
                 script_with_stop=None) -> Plan:
    """heard: (char, first_frame, last_frame) of the model's best path; expected: (char, word)
    of the ayah's script read straight through; script_with_stop(word) -> the same with a stop
    after that word (used to tell a stop from a pause taken on a word's vowel)."""
    dur = len(y) / sr
    exp = skeleton_chars(expected)
    E = "".join(c for c, _ in exp)
    ew = [w for _, w in exp]
    words = sorted(set(ew))
    hs = _heard_skeleton(heard)
    if not E or not hs:
        return Plan([], n_words, 1.0, 0.0, ["nothing recognisable was heard"])
    first_word, last_word = words[0], words[-1]
    notes: List[str] = []
    # 0. speech before and after the ayah (istiʿadha, basmala, the next ayah): the ayah as a
    #    whole is located in what was heard, and the rest is left out
    T0, T1 = 0.0, dur
    d_all, a_all, b_all = _edit_prefix(E, "".join(c for c, _, _ in hs), anchored=False)

    def foreign(part) -> bool:
        """At least 4 letters that are not themselves a stretch of the ayah (a stretch of the ayah
        before or after its best match is a repeat, which stays in and is planned below)."""
        if len(part) < 4:
            return False
        P = "".join(c for c, _, _ in part)
        return _edit_prefix(P, E, anchored=False)[0] / len(P) > MAX_CHUNK_CER

    if b_all > a_all and d_all / len(E) <= 0.6:
        head, tail = foreign(hs[:a_all]), foreign(hs[b_all:])
        if head:
            T0 = max(0.0, hs[a_all][1] * frame_sec - margin[0])
        if tail:
            T1 = min(dur, (hs[b_all - 1][2] + 1) * frame_sec + margin[1])
        if head or tail:
            hs = hs[a_all if head else 0:b_all if tail else len(hs)]
            notes.append(f"judged only {T0:.2f}-{T1:.2f}s: extra speech before/after the ayah was left out")
    ht = [f * frame_sec for _, f, _ in hs]
    # 1. cut at silences
    #    (a silence that is the closure of a stop inside a word is not a cut)
    raw = [(c, f * frame_sec) for c, f, _ in heard if not c.isspace()]
    cuts = [(a, b) for a, b in pauses(y, sr, min_pause) if a > T0 and b < T1]
    closures = set(stop_closures(cuts, raw, expected, script_with_stop, T0, T1))
    cuts = [ab for k, ab in enumerate(cuts) if k not in closures]
    bounds = [T0 - 1.0] + [0.5 * (a + b) for a, b in cuts] + [T1 + 1.0]
    edges = [T0] + [x for ab in cuts for x in ab] + [T1]
    groups: List[Tuple[float, float, List[int]]] = []
    for k in range(len(bounds) - 1):
        ids = [i for i, t in enumerate(ht) if bounds[k] <= t < bounds[k + 1]]
        if ids:
            groups += _split_restart(edges[2 * k], edges[2 * k + 1], ids, hs, E, frame_sec)
    # 2. match every group to the ayah; continue from the previous group's end when that fits
    chunks: List[Chunk] = []
    spans: List[Tuple[int, int]] = []            # expected skeleton char spans
    prev_end = 0
    for t0, t1, ids in groups:
        H = "".join(hs[i][0] for i in ids)
        d_free, a_free, b_free = _edit_prefix(H, E, anchored=False)
        best = (d_free, a_free, b_free)
        if prev_end < len(E):
            d_anc, _, b_anc = _edit_prefix(H, E[prev_end:], anchored=True)
            if d_anc <= d_free + 1:
                best = (d_anc, prev_end, prev_end + b_anc)
        d, a, b = best
        # (one letter is no evidence of a word read again, unless that letter is the whole word)
        stray = len(H) == 1 and b > a and a < prev_end and ew.count(ew[a]) > 1
        if b <= a or d / max(1, len(H)) > MAX_CHUNK_CER or stray:
            chunks.append(Chunk(t0, t1, n=len(H), dist=d))
            spans.append((-1, -1))
            continue
        chunks.append(Chunk(t0, t1, 0, 0, d, len(H)))
        spans.append((a, b))
        prev_end = b
    # 3. a cut inside a word is not a stop: merge the two groups
    k = 0
    while k + 1 < len(chunks):
        (a0, b0), (a1, b1) = spans[k], spans[k + 1]
        if a0 >= 0 and a1 >= 0 and a1 == b0 and 0 < b0 < len(E) and ew[b0 - 1] == ew[b0]:
            c0, c1 = chunks[k], chunks[k + 1]
            chunks[k] = Chunk(c0.t0, c1.t1, 0, 0, c0.dist + c1.dist, c0.n + c1.n)
            spans[k] = (a0, b1)
            del chunks[k + 1], spans[k + 1]
        else:
            k += 1
    # 4. word spans (a word belongs to the chunk that holds most of its skeleton)
    count = {w: ew.count(w) for w in words}
    for c, (a, b) in zip(chunks, spans):
        if a < 0:
            continue
        w0, w1 = ew[a], ew[b - 1] + 1
        if a > 0 and ew[a - 1] == w0 and ew[a:b].count(w0) * 2 < count[w0] and w0 + 1 < w1:
            w0 += 1
        last = w1 - 1
        # (a tie goes to the next chunk: the letter a stopped word ends on is written with the next
        # word when the two merge, رَبِّهِم مِّن)
        if b < len(E) and ew[b] == last and ew[a:b].count(last) * 2 <= count[last] and w0 < last:
            w1 -= 1
        c.w0, c.w1 = w0, w1
    # 5. a pause is a stop only if the words around it were said as a stop makes them.
    #    (a) A reader who says the word's last vowel (or tanween) and then pauses has not stopped
    #        on it.  (b) If speech picks up again with the rest of the same word, the pause was
    #        the closure of a doubled stop (حَتّـ ... ـىٰ).  Either way the two chunks are one
    #        phrase with a silence inside.
    if script_with_stop is not None:
        vowels = _DROP
        k = 0
        while k + 1 < len(chunks):
            c, nx = chunks[k], chunks[k + 1]
            if c.in_ayah and nx.in_ayah and nx.w0 == c.w1 and c.w1 - 1 >= first_word:
                w = c.w1 - 1
                stopped = script_with_stop(w)
                got = "".join(ch for ch, t in raw if c.t0 - 0.02 <= t < c.t1 + 0.02)[-TAIL_CHARS:]
                wasl = "".join(ch for ch, ww in expected if ww <= w)[-TAIL_CHARS:]
                waqf = "".join(ch for ch, ww in stopped if ww <= w)[-TAIL_CHARS:]
                on_vowel = wasl != waqf and bool(got) and _dist(got, wasl) < _dist(got, waqf)
                head = "".join(ch for ch, t in raw if nx.t0 - 0.02 <= t < nx.t1 + 0.02)[:TAIL_CHARS]
                fresh = "".join(ch for ch, ww in stopped if ww > w)[:TAIL_CHARS]
                own = [ch for ch, ww in expected if ww == w]
                last_c = max((i for i, ch in enumerate(own) if ch not in vowels), default=None)
                inside = False
                if last_c is not None and len(own) - last_c > 1:      # the word goes on after its last consonant
                    rest = ("".join(own[last_c:]) + "".join(ch for ch, ww in expected if ww > w))[:TAIL_CHARS]
                    inside = bool(head) and _dist(head, rest) < _dist(head, fresh)
                if on_vowel or inside:
                    chunks[k] = Chunk(c.t0, nx.t1, c.w0, nx.w1, c.dist + nx.dist, c.n + nx.n)
                    del chunks[k + 1]
                    if on_vowel:
                        notes.append(f"paused after word {w + 1} without stopping on it (its last vowel was said): "
                                     "read on as one phrase")
                    continue
            k += 1
    ay = [c for c in chunks if c.in_ayah]
    covered = set(w for c in ay for w in range(c.w0, c.w1))
    cer = sum(c.dist for c in ay) / max(1, sum(c.n for c in ay)) if ay else 1.0
    cov = len(covered & set(words)) / max(1, len(words))
    extra = [c for c in chunks if not c.in_ayah]
    if extra:
        notes.append(f"{len(extra)} stretch(es) of speech that are not part of the ayah were left out ("
                     + ", ".join(f"{c.t0:.1f}-{c.t1:.1f}s" for c in extra) + ")")
    seen: set = set()
    for c in ay:
        rep = [w for w in range(c.w0, c.w1) if w in seen]
        if rep:
            notes.append(f"words {rep[0] + 1}-{rep[-1] + 1} were read again from {c.t0:.1f}s; the last reading is judged")
        seen |= set(range(c.w0, c.w1))
    missing = sorted(set(words) - covered)
    if missing and ay:
        notes.append("not found in the recording: words " + ", ".join(str(w + 1) for w in missing))
    return Plan(chunks, n_words, cer, cov, notes, first_word, last_word)


# ------------------------------------------------------------------ expected / heard script
def expected_chars(an) -> List[Tuple[str, int]]:
    """(character, word) of the analysis' surface phones in the Quran phonetic script."""
    from .phonemes import _module_script
    text, words = _module_script(an)
    return list(zip(text, words))


def heard_chars(logp: np.ndarray, inv_vocab: Dict[int, str], blank: int = 0) -> List[Tuple[str, int, int]]:
    """Best-path characters of the CTC posteriors with their first and last frame."""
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


# ------------------------------------------------------------------ performed analysis
@dataclass
class Part:
    """One breath group of the reading."""
    chunk: Chunk
    an: object                    # the ayah analysed with this chunk's stops (its own phone list)
    local: List[int]              # indices into an.phones of the chunk's phones
    offset: int                   # index of the chunk's first phone in the performed phone list
    judged: Tuple[int, int]       # words [j0, j1) whose last reading is in this chunk
    t0: float = 0.0               # audio stretch that was aligned
    t1: float = 0.0
    aligned: bool = True
    f0: int = 0                   # the same stretch in frames of the model output
    f1: int = 0
    heard: str = ""               # heard script of the whole breath group


def perform(plan: Plan, analyse_with_stops, first_word: int, last_word: int):
    """The reading as performed: one phone list in reading order (repeats included), every chunk
    in ibtida form at its start and waqf form at its end, with the rule instances of each word's
    last reading.  ``analyse_with_stops(stops)`` returns the ayah's Analysis with those stops."""
    from dataclasses import replace as _replace
    from .rules import Analysis
    judged = plan.judged_words()
    phones: list = []
    instances: list = []
    parts: List[Part] = []
    utt = None
    for k, c in enumerate(plan.ayah_chunks):
        stops = set()
        if c.w1 - 1 < last_word:
            stops.add(c.w1 - 1)
        if c.w0 > first_word:
            stops.add(c.w0 - 1)
        an = analyse_with_stops(sorted(stops))
        utt = utt or an.utterance
        local = [i for i, p in enumerate(an.phones) if c.w0 <= p.word < c.w1]
        remap = {i: len(phones) + n for n, i in enumerate(local)}
        jw = [w for w in range(c.w0, c.w1) if judged.get(w) == k]
        for inst in an.instances:
            if inst.word in jw and all(i in remap for i in inst.phone_idx):
                instances.append(_replace(inst, phone_idx=[remap[i] for i in inst.phone_idx]))
        parts.append(Part(c, an, local, len(phones), (min(jw), max(jw) + 1) if jw else (c.w0, c.w0)))
        phones += [copy.copy(an.phones[i]) for i in local]
    return Analysis(utt, phones, instances), parts
