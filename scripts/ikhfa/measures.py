"""Acoustic measures of the word «أَنتَ» from four boundaries (Parselmouth and numpy).

    measure(wav, v0, n0, n1, t1, max_formant) -> dict

v0: start of the vowel, n0: start of the nasal, n1: end of the nasal (start of the ta's closure),
t1: end of the ta (start of the next vowel).  Times in seconds within ``wav`` (16 kHz).

Groups of measures (names start with the group):
  dur_    lengths of vowel, nasal, ta
  anti_   the nasal's anti-resonance: frequency and depth of the deepest dip of its average spectrum
          between 600 and 3,000 Hz; band levels against the murmur below 500 Hz; centroid
  form_   formant movement into the nasal (F1, F2, F3 at the vowel's middle and end, slopes over its
          last 50 ms) and into the ta (F2 in the nasal's middle and end, its slope over the last 50 ms)
  abr_    how abruptly the vowel gives way: level drop across the boundary, largest spectral change
          near it, time the 1-4 kHz band takes to fall from 80% to 20% of its drop
  nas_    how early nasality starts: A1-P0 at 25, 50, 75 and 90% of the vowel, its fall, and the
          point of the vowel at which it has fallen halfway to its value in the nasal
  stab_   how steady the nasal is: spread of level, mean spectral change, harmonics-to-noise ratio
  ref_    the nasal against the same reader's doubled noon in «إِنَّكَ» just before (r0, r1), a clear
          noon with ghunnah by rule: differences of band levels and centroid, distance between the two
          average spectra and between their mean cepstra.  Small = the nasal sounds like that noon.
"""
import numpy as np
import parselmouth
from scipy import signal

from tajweed_assessor.acoustics import a1_p0, nasal_murmur_index

SR = 16000
NAN = float("nan")


def _bands(wav, step=0.005, win=0.020, nb=24, fmax=5000.0):
    """Log energies in ``nb`` equal bands up to fmax, one row per ``step``."""
    n, h = int(win * SR), int(step * SR)
    f, t, S = signal.spectrogram(wav, SR, window="hann", nperseg=n, noverlap=n - h, nfft=512, mode="psd")
    edges = np.linspace(0, fmax, nb + 1)
    B = np.stack([S[(f >= a) & (f < b)].sum(0) for a, b in zip(edges[:-1], edges[1:])], 1)
    return t, 10 * np.log10(B + 1e-12), f, S


def _mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else NAN


def _slope(t, v):
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(v)
    return float(np.polyfit(t[ok], v[ok], 1)[0]) if ok.sum() >= 3 else NAN


def measure(wav, v0, n0, n1, t1, max_formant=5000.0, r0=None, r1=None):
    wav = np.asarray(wav, dtype=np.float64)
    snd = parselmouth.Sound(wav, sampling_frequency=SR)
    out = dict(dur_vowel=n0 - v0, dur_nasal=n1 - n0, dur_ta=t1 - n1)
    dv, dn = n0 - v0, n1 - n0

    # ---- level
    it = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    ti, vi = it.xs(), it.values[0]
    lev = lambda a, b: _mean(vi[(ti >= a) & (ti <= b)])
    out["abr_level_drop"] = lev(n0 - 0.04, n0 - 0.005) - lev(n0 + 0.005, n0 + 0.04)
    out["stab_level_nasal_minus_vowel"] = lev(n0 + 0.2 * dn, n1 - 0.2 * dn) - lev(v0 + 0.25 * dv, n0 - 0.25 * dv)
    m = (ti >= n0 + 0.1 * dn) & (ti <= n1 - 0.1 * dn)
    out["stab_level_sd"] = float(np.std(vi[m])) if m.sum() > 2 else NAN
    out["stab_level_slope"] = _slope(ti[m], vi[m])

    # ---- the nasal's average spectrum (middle 60%)
    a, b = int((n0 + 0.2 * dn) * SR), int((n1 - 0.2 * dn) * SR)
    x = wav[a:b]
    if len(x) >= int(0.04 * SR):
        f, P = signal.welch(x, SR, window="hann", nperseg=min(len(x), 512), noverlap=min(len(x), 512) // 2, nfft=1024)
        db = 10 * np.log10(P + 1e-14)
        band = lambda lo, hi: float(10 * np.log10(P[(f >= lo) & (f < hi)].sum() + 1e-14))
        low = band(50, 500)
        out["anti_band_500_1500"] = band(500, 1500) - low
        out["anti_band_1500_3000"] = band(1500, 3000) - low
        out["anti_band_3000_5000"] = band(3000, 5000) - low
        sel = (f >= 50) & (f <= 5000)
        out["anti_centroid"] = float((f[sel] * P[sel]).sum() / P[sel].sum())
        k = max(1, int(round(150 / (f[1] - f[0]))))                       # 150 Hz smoothing
        sm = np.convolve(db, np.ones(k) / k, mode="same")
        rng = (f >= 600) & (f <= 3000)
        idx, pr = signal.find_peaks(-sm[rng], prominence=0)
        if len(idx):
            j = int(np.argmax(pr["prominences"]))
            out["anti_dip_hz"] = float(f[rng][idx[j]])
            out["anti_dip_depth"] = float(pr["prominences"][j])
        else:
            out["anti_dip_hz"], out["anti_dip_depth"] = NAN, 0.0
        out["anti_murmur_index"] = nasal_murmur_index(wav, SR, n0 + 0.2 * dn, n1 - 0.2 * dn)
    else:                                                                  # a nasal under about 70 ms: no spectrum
        out.update({k: NAN for k in ("anti_band_500_1500", "anti_band_1500_3000", "anti_band_3000_5000", "anti_centroid",
                                     "anti_dip_hz", "anti_dip_depth", "anti_murmur_index")})

    # ---- formants
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5, maximum_formant=max_formant, window_length=0.025)
    F = lambda k, t: fm.get_value_at_time(k, t)
    for k in (1, 2, 3):
        out[f"form_f{k}_vowel_mid"] = F(k, v0 + 0.5 * dv)
        out[f"form_f{k}_vowel_end"] = _mean([F(k, n0 - d) for d in (0.010, 0.015, 0.020)])
    ts = np.arange(max(v0, n0 - 0.05), n0 - 0.004, 0.005)
    for k in (1, 2):
        out[f"form_f{k}_slope_into_nasal"] = _slope(ts, [F(k, t) for t in ts])
    out["form_f2_nasal_start"] = _mean([F(2, n0 + d) for d in (0.02, 0.03, 0.04)])
    out["form_f2_nasal_mid"] = _mean([F(2, n0 + q * dn) for q in (0.4, 0.5, 0.6)])
    out["form_f1_nasal_mid"] = _mean([F(1, n0 + q * dn) for q in (0.4, 0.5, 0.6)])
    out["form_f2_nasal_end"] = _mean([F(2, n1 - d) for d in (0.010, 0.015, 0.020)])
    ts = np.arange(max(n0, n1 - 0.05), n1 - 0.004, 0.005)
    out["form_f2_slope_into_ta"] = _slope(ts, [F(2, t) for t in ts])
    out["form_f2_after_ta"] = _mean([F(2, t1 + d) for d in (0.015, 0.02, 0.025)])
    out["form_f2_vowel_to_nasal"] = out["form_f2_nasal_mid"] - out["form_f2_vowel_mid"]

    # ---- abruptness of the vowel-to-nasal change
    tb, B, f, S = _bands(wav)
    w = 4                                                                  # 20 ms either side
    best = NAN
    for i in np.where((tb >= n0 - 0.04) & (tb <= n0 + 0.04))[0]:
        if i - w >= 0 and i + w < len(tb):
            d = float(np.sqrt(((B[i:i + w].mean(0) - B[i - w:i].mean(0)) ** 2).mean()))
            best = d if not np.isfinite(best) else max(best, d)
    out["abr_spectral_change"] = best
    hi = 10 * np.log10(S[(f >= 1000) & (f <= 4000)].sum(0) + 1e-14)
    top, bot = _mean(hi[(tb >= v0 + 0.3 * dv) & (tb <= n0 - 0.03)]), _mean(hi[(tb >= n0 + 0.04) & (tb <= n0 + 0.10)])
    out["abr_high_band_drop"] = top - bot
    seg = (tb >= n0 - 0.08) & (tb <= n0 + 0.10)
    if np.isfinite(top) and np.isfinite(bot) and top - bot > 3 and seg.sum() > 5:
        hs = np.convolve(hi, np.ones(3) / 3, mode="same")[seg]
        tt = tb[seg]
        below80 = np.where(hs < top - 0.2 * (top - bot))[0]
        below20 = np.where(hs < top - 0.8 * (top - bot))[0]
        out["abr_fall_time"] = float(tt[below20[0]] - tt[below80[0]]) if len(below80) and len(below20) else NAN
    else:
        out["abr_fall_time"] = NAN
    i1 = np.where((tb >= n1 - 0.03) & (tb <= n1 + 0.03))[0]
    out["abr_change_into_ta"] = max((float(np.sqrt(((B[i:i + w].mean(0) - B[i - w:i].mean(0)) ** 2).mean()))
                                     for i in i1 if i - w >= 0 and i + w < len(tb)), default=NAN)

    # ---- how early nasality starts (A1-P0 through the vowel; lower = more nasal)
    half = 0.02
    pts = {q: a1_p0(wav, SR, v0 + q * dv - half, v0 + q * dv + half, max_formant) for q in (0.25, 0.5, 0.75, 0.9)}
    for q, v in pts.items():
        out[f"nas_a1p0_{int(q * 100)}"] = v
    nasal_val = a1_p0(wav, SR, n0 + 0.3 * dn, n0 + 0.3 * dn + 0.04, max_formant)
    out["nas_a1p0_nasal"] = nasal_val
    out["nas_a1p0_fall"] = pts[0.25] - pts[0.9]
    grid = np.linspace(0.1, 1.0, 10)
    tr = np.array([a1_p0(wav, SR, v0 + q * dv - half, v0 + q * dv + half, max_formant) for q in grid])
    if np.isfinite(tr[0]) and np.isfinite(nasal_val) and tr[0] - nasal_val > 2:
        cut = np.where(tr < (tr[0] + nasal_val) / 2)[0]
        out["nas_onset_point"] = float(grid[cut[0]]) if len(cut) else 1.0
    else:
        out["nas_onset_point"] = NAN

    # ---- steadiness of the nasal
    m = (tb >= n0 + 0.1 * dn) & (tb <= n1 - 0.1 * dn)
    out["stab_spectral_change"] = float(np.sqrt((np.diff(B[m], axis=0) ** 2).mean())) if m.sum() > 3 else NAN
    try:
        hn = snd.extract_part(n0 + 0.1 * dn, n1 - 0.1 * dn).to_harmonicity_cc(time_step=0.01, minimum_pitch=100)
        hv = hn.values[0]
        out["stab_hnr"] = _mean(hv[hv > -100])
    except Exception:                                                      # noqa: BLE001 (too short for a pitch frame)
        out["stab_hnr"] = NAN
    # ---- against the reader's own doubled noon
    names = ("ref_band_500_1500", "ref_band_1500_3000", "ref_band_3000_5000", "ref_centroid", "ref_level",
             "ref_spectrum_distance", "ref_cepstrum_distance")
    out.update({k: NAN for k in names})
    if r0 is not None and np.isfinite(r0) and r1 - r0 >= 0.08 and dn >= 0.08:
        def spec(a, b):
            x = wav[int((a + 0.2 * (b - a)) * SR):int((b - 0.2 * (b - a)) * SR)]
            f, P = signal.welch(x, SR, window="hann", nperseg=min(len(x), 512), noverlap=min(len(x), 512) // 2, nfft=1024)
            return f, P
        f, Pn = spec(n0, n1)
        _, Pr = spec(r0, r1)
        band = lambda P, lo, hi: float(10 * np.log10(P[(f >= lo) & (f < hi)].sum() + 1e-14))
        for lo, hi in ((500, 1500), (1500, 3000), (3000, 5000)):
            out[f"ref_band_{lo}_{hi}"] = (band(Pn, lo, hi) - band(Pn, 50, 500)) - (band(Pr, lo, hi) - band(Pr, 50, 500))
        sel = (f >= 50) & (f <= 5000)
        out["ref_centroid"] = float((f[sel] * Pn[sel]).sum() / Pn[sel].sum() - (f[sel] * Pr[sel]).sum() / Pr[sel].sum())
        out["ref_level"] = band(Pn, 50, 5000) - band(Pr, 50, 5000)
        k = max(1, int(round(150 / (f[1] - f[0]))))
        sm = lambda P: np.convolve(10 * np.log10(P + 1e-14), np.ones(k) / k, mode="same")[(f >= 100) & (f <= 4000)]
        a, b = sm(Pn), sm(Pr)
        out["ref_spectrum_distance"] = float(np.sqrt((((a - a.mean()) - (b - b.mean())) ** 2).mean()))
        edges = np.linspace(0, 5000, 25)
        logb = lambda P: np.log(np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]) + 1e-14)
        from scipy.fft import dct
        ca, cb = dct(logb(Pn), norm="ortho")[1:13], dct(logb(Pr), norm="ortho")[1:13]
        out["ref_cepstrum_distance"] = float(np.sqrt(((ca - cb) ** 2).sum()))
    return {k: (float(v) if v is not None and np.isfinite(v) else NAN) for k, v in out.items()}
