"""Test 2: cut a site's surah recording into ayah clips.  The aligner and the model are not used here:
a cut is placed with the site's own ayah times and the sound level only."""
import json, os, subprocess, tempfile

import numpy as np
import soundfile as sf

import paths as P

AYAT = {1: list(range(1, 8)), 2: list(range(1, 6)), 5: [109], 112: list(range(1, 5)), 113: list(range(1, 6)), 114: list(range(1, 7))}
MARGIN = 20.0          # seconds decoded around the ayat that are needed
PAUSE_DB = -25.0       # the package's own level for a pause, relative to the 95th percentile of frame RMS
HOP, WIN = 0.01, 0.025


def timing(read, surah):
    t = json.load(open(f'{P.API}/timing_{read}_{surah}.json'))
    return {a['ayah']: (a['start_time'] / 1000.0, a['end_time'] / 1000.0) for a in t}


def decode_region(path, t0, t1):
    """(samples x channels float32, sample rate, start time) of the file between t0 and t1, in the file's own
    sample rate and channels.  ffmpeg decodes from the start of the file, so the times are the file's times."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'seg.wav')
        cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', path, '-ss', f'{max(0.0, t0):.3f}', '-to', f'{t1:.3f}',
               '-map', '0:a:0', '-c:a', 'pcm_s16le', out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f'ffmpeg failed on {path}: {r.stderr.strip()[:300]}')
        y, sr = sf.read(out, dtype='float32', always_2d=True)
    return y, sr, max(0.0, t0)


def mono(y):
    from tajweed_assessor.acoustics import mix_down
    return np.asarray(mix_down(y), dtype=np.float32)


def level(m, sr):
    """Frame level in dB relative to the 95th percentile of the frame RMS (the package's reference level)."""
    hop, win = int(HOP * sr), int(WIN * sr)
    n = 1 + (len(m) - win) // hop
    c = np.concatenate([[0.0], np.cumsum(m.astype(np.float64) ** 2)])
    a = hop * np.arange(n)
    rms = np.sqrt((c[a + win] - c[a]) / win)
    return 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12) + 1e-12)


def pause_level(lv):
    """The package's level for a pause (reading.pauses): PAUSE_DB, or the recording's own noise floor
    (2nd percentile) plus 8 dB when that is higher, never above -15 dB."""
    return max(float(np.clip(float(np.percentile(lv, 2)) + 8.0, -35.0, -15.0)), PAUSE_DB)


def quiet_runs(lv, thr=None):
    """(first frame, last frame + 1) of every run of frames below thr."""
    thr = pause_level(lv) if thr is None else thr
    q = np.concatenate([[False], lv < thr, [False]])
    d = np.diff(q.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ---------------------------------------------------------------- the cut rule (frozen before the test)
GAP_LEVELS = (-40.0, -35.0, -30.0, -25.0, -20.0, -15.0, -10.0)   # dB below the reference level, deepest first
GAP_MIN = 0.15         # a gap: frames below one of these levels for at least this long
GAP_CLEAR = 0.30       # a clear pause (the stricter subset reported next to the main result)
CLEAR_DB = -20.0       # a clear pause: quieter than this for GAP_CLEAR or more
SEARCH = 0.5           # the gap must touch the site's ayah time within this many seconds
KEEP = 0.5             # at most this much of a pause is kept at either end of a clip
EDGE = 0.3             # a site time this close to the start or end of the file is the start or end of the file


def gap_near(lv, t, off):
    """The pause at the site's ayah time t: the deepest level at which the recording stays quiet for
    GAP_MIN or more within SEARCH seconds of t, and there the quiet stretch nearest to t.  (A quiet held
    sound, such as the last nasal of an ayah, is above that level and stays with its ayah.)
    Returns (gap start, gap end, level) in file time, or None when there is no such stretch."""
    for thr in GAP_LEVELS:
        best = None
        for a, b in quiet_runs(lv, thr):
            if (b - a) * HOP < GAP_MIN:
                continue
            g0, g1 = off + a * HOP, off + (b - 1) * HOP + WIN
            d = 0.0 if g0 <= t <= g1 else (g0 - t if t < g0 else t - g1)
            if d <= SEARCH and (best is None or d < best[0] or (d == best[0] and g1 - g0 > best[2] - best[1])):
                best = (d, g0, g1)
        if best is not None:
            return best[1], best[2], thr
    return None


def boundary(lv, t, off, dur, side):
    """Where to cut for a site time t.  side: 'start' or 'end' of the clip.
    Returns (cut time, gap length or None at a file edge, what, level, clear) with what in 'file', 'gap', 'none'."""
    if side == 'start' and t <= EDGE:
        return 0.0, None, 'file', None, True
    if side == 'end' and t >= dur - EDGE:
        return dur, None, 'file', None, True
    g = gap_near(lv, t, off)
    if g is None:
        return t, 0.0, 'none', None, False
    g0, g1, thr = g
    mid = 0.5 * (g0 + g1)
    cut = max(mid, g1 - KEEP) if side == 'start' else min(mid, g0 + KEEP)
    # the stretch below CLEAR_DB that holds this gap
    clear = False
    if thr <= CLEAR_DB:
        for a, b in quiet_runs(lv, CLEAR_DB):
            q0, q1 = off + a * HOP, off + (b - 1) * HOP + WIN
            if q0 <= g0 + 1e-6 and q1 >= g1 - 1e-6:
                clear = (q1 - q0) >= GAP_CLEAR
                break
    return cut, g1 - g0, 'gap', thr, clear
