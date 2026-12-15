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


def load_audio(path, sr: int = 16000) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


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
    return SpeakerNorm(unit, ref, max_formant, tuple(calibration), unit_n)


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
    if {"duration", "nasal_duration", "gemination"} & set(inst.measures):
        # plain seconds (judged against the reciters' pooled norms, norms.py) and whether the
        # sound is followed by a pause (a sound held into a stop is its own context)
        out["seconds"] = t1 - t0
        nxt_start = segments[ks[-1] + 1].start if ks[-1] + 1 < len(segments) else None
        out["before_pause"] = 1.0 if (nxt_start is None or nxt_start - t1 >= 0.05) else 0.0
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
    return out
