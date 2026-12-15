"""Acoustic measurements taken from the sound itself.

All functions take a mono float waveform ``y`` at ``sr`` Hz and a time span.
They return raw physical quantities; tempo and speaker normalisation is done
in :func:`measure_instance` so that learners are compared with reciters on the
same scale.

Measures
--------
duration       segment length in harakat (seconds / harakah unit)
nasal_duration length of the nasal stretch (ghunnah) in harakat
nasalisation   nasal murmur index: low-band (<= 400 Hz) energy share in dB, and
               A1-P0 (Chen 1997) for nasalised vowels -- lower A1-P0 = more nasal
f2             second formant (Burg LPC via Praat) of the vowel next to the
               consonant, as a speaker-normalised z score; tafkhim lowers F2
burst          qalqalah: closure followed by an abrupt broadband release (dB
               jump in 2 ms frames) and a short voiced echo
gemination     consonant length in harakat
pause          silence after a word (sakt) and whether it contains breath noise
glottal_closure  energy dip depth in a hamza (absent/shallow for tashil)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..align import Segment
from ..text.phonemizer import Phone

try:
    import parselmouth
except ImportError:  # pragma: no cover
    parselmouth = None


MIN_DECODE_SEC = 0.25


def _ffmpeg_decode(path, sr: int) -> Optional[np.ndarray]:
    """Mono float32 audio decoded by the ffmpeg program, or None when it is absent or fails."""
    import shutil
    import subprocess
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                            "-ar", str(sr), "-"], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


ANTIPHASE = -0.5      # correlation of two channels below which their mean is not the voice


def antiphase(y: np.ndarray) -> bool:
    """True when the first two channels of a (samples, channels) array carry the same sound in
    opposite phase, so that their mean is close to silence."""
    if y.ndim != 2 or y.shape[1] < 2 or not len(y):
        return False
    a, b = y[:, 0].astype(np.float64), y[:, 1].astype(np.float64)
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return den > 0 and float((a * b).sum()) / den < ANTIPHASE


def mix_down(y: np.ndarray) -> np.ndarray:
    """One channel from a (samples, channels) array: the mean of the channels, or half the
    difference of the first two when they are in opposite phase (:func:`antiphase`).  One
    EveryAyah reciter's whole set is published like that, and its plain mono mix is noise."""
    if y.ndim == 1:
        return y
    if antiphase(y):
        return ((y[:, 0].astype(np.float64) - y[:, 1].astype(np.float64)) / 2).astype(y.dtype)
    return y.mean(axis=1).astype(y.dtype)


def _antiphase_mix(path, sr: int) -> Optional[np.ndarray]:
    """The difference mix of a file whose two channels are in opposite phase, at ``sr``; None for
    any other file (and for one that cannot be read channel by channel)."""
    try:
        import soundfile as sf
        y, sr0 = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return None
    if not antiphase(y):
        return None
    m = mix_down(y)
    if sr0 == sr:
        return m
    import librosa
    return librosa.resample(m, orig_sr=sr0, target_sr=sr).astype(np.float32)


def load_audio(path, sr: int = 16000) -> np.ndarray:
    """Mono float32 audio at ``sr``.

    One of the 1,919 EveryAyah mp3 files used in validation makes libmpg123 stop
    after its first frame (16 ms out of 4.2 s).  A decode shorter than
    ``MIN_DECODE_SEC`` is therefore tried again with ffmpeg when it is installed,
    and the longer result is kept.  A stereo file with its channels in opposite
    phase is mixed as their difference (see :func:`mix_down`).
    """
    import librosa
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        y = y.astype(np.float32)
    except Exception:
        y = None
    if y is None or len(y) < MIN_DECODE_SEC * sr:
        z = _ffmpeg_decode(path, sr)
        if z is not None and (y is None or len(z) > len(y)):
            y = z
    if y is None:
        raise ValueError(f"could not decode audio: {path}")
    z = _antiphase_mix(path, sr)
    if z is not None and len(z) >= 0.9 * len(y):     # every other file keeps the plain mono mix
        y = z
    return y


def _clip(y, sr, t0, t1):
    a, b = max(0, int(t0 * sr)), min(len(y), int(t1 * sr))
    return y[a:b]


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


# ------------------------------------------------------------ tempo unit
def harakah_unit(segments: Sequence[Segment], phones: Sequence[Phone]) -> float:
    """Seconds per harakah, from the reciter's own short vowels.

    The median short-vowel duration is robust to a handful of mis-measured
    vowels and does not depend on how the reciter treats madd (which is what
    is being assessed).  Vowels before a pause are excluded (final lengthening).
    """
    d = short_vowel_durations(segments, phones)
    if not d:
        return 0.12
    return float(np.clip(np.median(d), 0.05, 0.40))


def short_vowel_durations(segments: Sequence[Segment], phones: Sequence[Phone]) -> List[float]:
    """Durations of the short vowels that are not before a pause (all of them if fewer than 3)."""
    d = [s.dur for k, s in enumerate(segments)
         if phones[s.phone_index].kind == "V" and not phones[s.phone_index].is_long
         and k + 1 < len(segments) and (segments[k + 1].start - s.end) < 0.05]
    if len(d) < 3:
        d = [s.dur for s in segments if phones[s.phone_index].kind == "V"
             and not phones[s.phone_index].is_long]
    return d


# ------------------------------------------------------------ nasality
def nasal_murmur_index(y, sr, t0, t1) -> float:
    """dB share of 0-400 Hz energy within 0-4000 Hz (nasal murmur is low-pass)."""
    x = _clip(y, sr, t0, t1)
    if len(x) < int(0.02 * sr):
        return float("nan")
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    low = spec[(f >= 50) & (f <= 400)].sum()
    tot = spec[(f >= 50) & (f <= 4000)].sum()
    return float(_db(low / max(tot, 1e-12)))


def a1_p0(y, sr, t0, t1, max_formant: float = 5000.0) -> float:
    """A1-P0 in dB at the segment midpoint (lower = more nasal)."""
    if parselmouth is None:
        raise ImportError("praat-parselmouth is required for A1-P0")
    x = _clip(y, sr, t0, t1)
    if len(x) < int(0.03 * sr):
        return float("nan")
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=max(60.0, 3.0 / snd.duration + 1.0), pitch_ceiling=500)
    f0s = pitch.selected_array["frequency"]
    f0s = f0s[f0s > 0]
    if len(f0s) == 0:
        return float("nan")
    f0 = float(np.median(f0s))
    fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant)
    mid = snd.duration / 2
    f1 = fm.get_value_at_time(1, mid)
    if not np.isfinite(f1):
        return float("nan")
    win = np.hanning(len(x))
    spec = _db(np.abs(np.fft.rfft(x * win)) ** 2)
    f = np.fft.rfftfreq(len(x), 1 / sr)

    def harmonic_amp(target):
        h = max(1, round(target / f0))
        band = (f > h * f0 - f0 / 2) & (f < h * f0 + f0 / 2)
        return float(spec[band].max()) if band.any() else float("nan")

    a1 = harmonic_amp(f1)
    # P0: the low nasal peak, taken as the stronger of the harmonics nearest 250 Hz
    p0 = max(harmonic_amp(250.0), harmonic_amp(max(f0, 250.0 - f0)))
    return a1 - p0


# ------------------------------------------------------------ formants
def f2_hz(y, sr, t0, t1, max_formant: float = 5000.0) -> float:
    """Median F2 over the middle 60 % of a vowel."""
    if parselmouth is None:
        raise ImportError("praat-parselmouth is required for F2")
    x = _clip(y, sr, t0, t1)
    if len(x) < int(0.025 * sr):
        return float("nan")
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5, maximum_formant=max_formant)
    d = snd.duration
    ts = np.linspace(0.2 * d, 0.8 * d, 9)
    vals = [fm.get_value_at_time(2, t) for t in ts]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.median(vals)) if vals else float("nan")


# ------------------------------------------------------------ qalqalah
@dataclass
class Burst:
    jump_db: float          # largest rise of high-band energy in 4 ms after the closure
    closure_db: float       # depth of the closure relative to segment peak
    echo_ms: float          # voiced release after the burst
    prominence_db: float = 0.0   # burst peak above the level 10-30 ms later (transient, not an onset)

    @property
    def present(self) -> bool:
        return self.jump_db >= 12.0 and self.closure_db >= 10.0 and self.prominence_db >= 4.0


def burst(y, sr, t0, t1, tail: float = 0.03) -> Burst:
    from scipy.signal import butter, sosfilt
    x = _clip(y, sr, t0, t1 + tail)
    if len(x) < int(0.02 * sr):
        return Burst(float("nan"), float("nan"), float("nan"), float("nan"))
    sos = butter(4, 500, btype="high", fs=sr, output="sos")
    hx = sosfilt(sos, x)
    hop = int(0.002 * sr)
    n = len(hx) // hop
    e = _db(np.array([np.mean(hx[i * hop:(i + 1) * hop] ** 2) for i in range(n)]))
    seg_n = max(3, int((t1 - t0) / 0.002))
    closure_i = int(np.argmin(e[: max(3, int(seg_n * 0.9))]))
    after = e[closure_i:]
    if len(after) < 3:
        return Burst(0.0, 0.0, 0.0, 0.0)
    jumps = after[2:] - after[:-2]
    jump = float(jumps.max()) if len(jumps) else 0.0
    closure_depth = float(e.max() - e[closure_i])
    bi = closure_i + int(np.argmax(jumps)) + 2 if len(jumps) else closure_i
    later = e[bi + 5: bi + 15]
    prominence = float(e[bi] - np.median(later)) if len(later) else float(e[bi] - e[-1])
    echo = 0.0
    if parselmouth is not None:
        rel = x[bi * hop:]
        if len(rel) > int(0.03 * sr):
            snd = parselmouth.Sound(rel.astype(np.float64), sampling_frequency=sr)
            floor = max(60.0, 3.0 / snd.duration + 1.0)
            pf = snd.to_pitch(time_step=0.005, pitch_floor=floor, pitch_ceiling=500).selected_array["frequency"]
            voiced = np.flatnonzero(pf > 0)
            if len(voiced):
                # contiguous voicing from the burst onwards
                run = 1
                for a, b in zip(voiced, voiced[1:]):
                    if b - a == 1:
                        run += 1
                    else:
                        break
                echo = run * 5.0
    return Burst(jump, closure_depth, echo, prominence)


# ------------------------------------------------------------ pauses
def pause_after(y, sr, t_end, max_gap: float = 1.0, floor_db: float = -45.0):
    """(silence seconds, breath_detected) right after ``t_end``."""
    x = _clip(y, sr, t_end, t_end + max_gap)
    if len(x) == 0:
        return 0.0, False
    hop = int(0.01 * sr)
    ref = _db(np.mean(y ** 2) + 1e-12)
    e = np.array([_db(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)]) - ref
    silent = e < floor_db + 25
    gap = 0
    for s in silent:
        if not s:
            break
        gap += 1
    seg = e[:gap]
    breath = bool(gap > 15 and np.mean(seg > -30) > 0.5)
    return gap * 0.01, breath


def glottal_dip_db(y, sr, t0, t1) -> float:
    x = _clip(y, sr, t0 - 0.03, t1 + 0.03)
    hop = int(0.004 * sr)
    if len(x) < 3 * hop:
        return float("nan")
    e = _db(np.array([np.mean(x[i:i + hop] ** 2) for i in range(0, len(x) - hop, hop)]))
    return float(np.median(e) - e.min())


# ------------------------------------------------------------ context of a sound
PAUSE_GAP = 0.05      # seconds between two segments that count as a pause
FADE_DB = 8.0         # a held sound whose level falls this much from its start to its end runs into a pause
CUT_TAIL = 0.05       # the recording is "cut" if its last CUT_TAIL seconds are still sounding


def _level_db(y, sr, t0, t1) -> float:
    x = _clip(y, sr, t0, t1)
    if len(x) < int(0.01 * sr):
        return float("nan")
    return float(_db(np.mean(x.astype(np.float64) ** 2)))


def edge_cuts(y, sr, floor_db: float = -20.0) -> Tuple[bool, bool]:
    """(the recording starts, ends) while the reader is sounding, so the first / last sound is
    incomplete.  Per-ayah reciter files are often cut like this.  The end also counts as cut when
    full-level sound drops straight into digital silence (a file trimmed in an editor)."""
    n = int(0.02 * sr)
    if len(y) < 10 * n:
        return False, False
    x = y.astype(np.float64)
    fr = _db(np.array([np.mean(x[i:i + n] ** 2) for i in range(0, len(x) - n + 1, n)]))
    top = float(np.percentile(fr, 95))
    start = bool(_level_db(y, sr, 0.0, CUT_TAIL) > top + floor_db)
    end = bool(_level_db(y, sr, len(y) / sr - CUT_TAIL, len(y) / sr) > top + floor_db)
    if not end:
        loud = np.flatnonzero(fr > top - 25.0)
        if len(loud):
            k = int(loud[-1])
            after = fr[k + 1:k + 3]
            # no voice in a room dies by 35 dB in 20 ms and 55 dB in 40 ms
            end = bool(len(after) == 2 and after[0] < top - 35.0 and after[1] < top - 55.0
                       and fr[max(0, k - 2):k + 1].min() > top - 25.0)
    return start, end


def _fades(y, sr, seg: Segment, edge: float = 0.06) -> bool:
    """A sound of 0.2 s or more that is FADE_DB quieter at its end than at its start: it dies away
    into a pause that the segmentation did not split off (typical of reverberant recordings)."""
    if seg.end - seg.start < 0.2:
        return False
    a, b = _level_db(y, sr, seg.start, seg.start + edge), _level_db(y, sr, seg.end - edge, seg.end)
    return bool(np.isfinite(a) and np.isfinite(b) and a - b >= FADE_DB)


def pre_pausal(y, sr, segments: Sequence[Segment], phones: Sequence[Phone], k: int) -> Tuple[bool, bool]:
    """(no vowel follows segment k before the next pause, that pause is the end of the
    recording): the sound is in the last syllable before a stop, where reciters lengthen.
    A pause is a gap between segments, or a sound that fades out."""
    j = k
    while True:
        if j + 1 >= len(segments):
            return True, True
        if segments[j + 1].start - segments[j].end >= PAUSE_GAP or _fades(y, sr, segments[j]):
            return True, False
        j += 1
        if phones[segments[j].phone_index].kind == "V":
            return False, False


def word_final(phones: Sequence[Phone], i: int) -> bool:
    """Phone i is in the last syllable of its word as it is said when stopping on it (the final
    short vowel or tanween dropped).  A stop is permitted after any word and reciters linger
    there, so a long sound in this position is never a confident error."""
    w = phones[i].word
    rest = []
    k = i + 1
    while k < len(phones) and phones[k].word == w:
        if not phones[k].deleted:
            rest.append(phones[k])
        k += 1
    if rest and rest[-1].sym == "n" and "tanween" in rest[-1].tags:
        rest = rest[:-1]
    if rest and rest[-1].kind == "V" and not rest[-1].is_long:
        rest = rest[:-1]
    return not any(p.kind == "V" for p in rest)


# ------------------------------------------------------------ per instance
@dataclass
class SpeakerNorm:
    """Per-recording normalisation constants."""
    unit: float                                        # seconds per harakah
    f2_ref: Dict[str, tuple] = field(default_factory=dict)  # vowel quality -> (mean, sd) over light contexts
    max_formant: float = 5000.0
    # nominal harakat = a * (duration / unit) ** b.  Reciters hold long madd far longer than
    # "n short vowels" (madd lazim is ~20 short-vowel lengths, not 6), so a linear unit
    # over-measures; (a, b) is fitted per aligner on tuning ayat (see validation/calibrate.py).
    calibration: Tuple[float, float] = (1.0, 1.0)
    unit_n: int = 0                                    # short vowels the unit was taken from (0: given)
    cut_start: bool = False                            # the recording starts / stops while the
    cut_end: bool = False                              # reader is sounding (edge_cuts)

    def harakat(self, seconds: float) -> float:
        a, b = self.calibration
        return a * (max(seconds, 0.0) / self.unit) ** b


def speaker_norm(y, sr, segments, phones, max_formant: float = 5000.0,
                 calibration: Tuple[float, float] = (1.0, 1.0), unit: Optional[float] = None) -> SpeakerNorm:
    """``unit``: seconds per harakah to use instead of this recording's own estimate (e.g. the
    median over a whole session of the same reciter, which is steadier on short ayat)."""
    unit_n = 0 if unit else len(short_vowel_durations(segments, phones))
    unit = unit or harakah_unit(segments, phones)
    by_q: Dict[str, List[float]] = {}
    for k, s in enumerate(segments):
        p = phones[s.phone_index]
        if p.kind != "V":
            continue
        prev_c = phones[segments[k - 1].phone_index] if k else None
        if prev_c is not None and (prev_c.heavy or prev_c.sym in ("r", "l")):
            continue  # reference = vowels after light consonants
        v = f2_hz(y, sr, s.start, s.end, max_formant)
        if np.isfinite(v):
            by_q.setdefault(p.sym[0], []).append(v)
    ref = {q: (float(np.mean(v)), float(max(np.std(v), 80.0))) for q, v in by_q.items() if len(v) >= 2}
    return SpeakerNorm(unit, ref, max_formant, tuple(calibration), unit_n, *edge_cuts(y, sr))


def _vowel_next_to(segments, k, phones):
    """Segment index of the vowel that carries the colouring of consonant k."""
    if k + 1 < len(segments) and phones[segments[k + 1].phone_index].kind == "V":
        return k + 1
    if k - 1 >= 0 and phones[segments[k - 1].phone_index].kind == "V":
        return k - 1
    return None


def measure_instance(inst, y, sr, segments: List[Segment], phones: Sequence[Phone],
                     norm: SpeakerNorm) -> Dict[str, float]:
    """Compute every measure the rule instance asks for."""
    pos = {s.phone_index: k for k, s in enumerate(segments)}
    ks = [pos[i] for i in inst.phone_idx if i in pos]
    out: Dict[str, float] = {}
    if not ks:
        return out
    t0 = segments[ks[0]].start
    t1 = segments[ks[-1]].end
    pp, at_end = pre_pausal(y, sr, segments, phones, ks[-1])
    first_word = phones[segments[0].phone_index].word
    in_first_word = all(phones[segments[k].phone_index].word == first_word for k in range(ks[0] + 1))
    if (at_end and norm.cut_end) or (in_first_word and norm.cut_start):
        out["cut"] = 1.0                     # the file starts / ends inside this stretch: not measurable
    lp = phones[inst.phone_idx[-1]]
    rest = [p for p in phones[inst.phone_idx[-1] + 1:inst.phone_idx[-1] + 3] if p.word == lp.word and not p.deleted]
    if (lp.kind == "V" and not lp.is_long and (not rest or (len(rest) == 1 and "tanween" in rest[0].tags))) \
            or ("tanween" in lp.tags and not rest):
        out["waqf_dropped"] = 1.0            # a word's last short vowel / tanween: not said when stopping on it
    if {"duration", "nasal_duration", "gemination"} & set(inst.measures):
        # plain seconds (judged against the reciters' pooled norms, norms.py), whether the sound is
        # in the last syllable before a pause or dies away into one (its own context), and whether
        # it is in the last syllable of its word
        out["seconds"] = t1 - t0
        # the longest and shortest this stretch can be when one of its boundaries lies in a
        # stretch the model left blank (Segment.loose_start / loose_end)
        ls = getattr(segments[ks[0]], "loose_start", None)
        le = getattr(segments[ks[-1]], "loose_end", None)
        if ls or le:
            t0a, t0b = (min(t0, ls[0]), max(t0, ls[1])) if ls else (t0, t0)
            t1a, t1b = (min(t1, le[0]), max(t1, le[1])) if le else (t1, t1)
            out["seconds_max"] = t1b - t0a
            out["seconds_min"] = max(0.0, t1a - t0b)
        out["before_pause"] = 1.0 if pp else 0.0
        if word_final(phones, inst.phone_idx[-1]):
            out["word_final"] = 1.0
    for m in inst.measures:
        if m == "duration":
            out["harakat"] = norm.harakat(t1 - t0)
        elif m == "nasal_duration":
            out["nasal_harakat"] = norm.harakat(t1 - t0)
        elif m == "nasalisation":
            out["murmur_db"] = nasal_murmur_index(y, sr, t0, t1)
            vk = _vowel_next_to(segments, ks[0], phones)
            if vk is not None and vk < ks[0]:
                s = segments[vk]
                out["a1_p0_db"] = a1_p0(y, sr, s.start, s.end, norm.max_formant)
        elif m == "f2":
            vk = _vowel_next_to(segments, ks[0], phones)
            if vk is None:
                continue
            s = segments[vk]
            q = phones[s.phone_index].sym[0]
            hz = f2_hz(y, sr, s.start, s.end, norm.max_formant)
            out["f2_hz"] = hz
            if q in norm.f2_ref:
                mu, sd = norm.f2_ref[q]
                out["f2_z"] = (hz - mu) / sd
        elif m == "burst":
            b = burst(y, sr, t0, t1)
            out.update(burst_jump_db=b.jump_db, closure_db=b.closure_db, echo_ms=b.echo_ms,
                       burst_prominence_db=b.prominence_db)
        elif m == "gemination":
            out["cons_harakat"] = (t1 - t0) / norm.unit
        elif m == "pause":
            g, br = pause_after(y, sr, t1)
            out.update(pause_harakat=g / norm.unit, breath=float(br))
        elif m == "glottal_closure":
            out["glottal_dip_db"] = glottal_dip_db(y, sr, t0, t1)
        elif m == "phone_identity":
            gops = [segments[k].gop for k in ks if segments[k].gop is not None]
            if gops:
                out["gop"] = float(min(gops))
            peaks = [segments[k].peak for k in ks if getattr(segments[k], "peak", None) is not None]
            if peaks:
                out["gop_peak"] = float(min(peaks))
    return out
