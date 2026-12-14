"""Synthetic speech for testing the measurement and scoring machinery.

This is NOT a stand-in for real validation: it only checks that each acoustic
measure responds to the property it is meant to measure, and that the
pipeline wiring (alignment -> measures -> reference -> flags) is correct.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from tajweed_assessor.align import Segment

SR = 16000


def _reson(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    th = 2 * np.pi * f / SR
    a = [1, -2 * r * np.cos(th), r * r]
    b = [1 - r]
    return lfilter(b, a, x)


def pulses(dur, f0=120.0):
    n = int(dur * SR)
    x = np.zeros(n)
    x[:: int(SR / f0)] = 1.0
    return x


def vowel(dur, f1=700, f2=1500, f3=2500, f0=120.0, nasal=False):
    x = pulses(dur, f0)
    y = _reson(_reson(_reson(x, f1, 90), f2, 110), f3, 150)
    y = _reson(_reson(y, 3500, 250), 4300, 300)   # F4, F5 as in real voices
    if nasal:
        y = 0.5 * y + 3.0 * _reson(x, 250, 60)
    return _norm(y, 0.3)


def nasal_murmur(dur, f0=120.0):
    x = pulses(dur, f0)
    y = _reson(_reson(x, 250, 50), 250, 80) + 0.05 * _reson(x, 2200, 200)
    return _norm(y, 0.2)


def oral_sonorant(dur, f0=120.0):
    """A non-nasal voiced consonant (energy spread to higher formants)."""
    x = pulses(dur, f0)
    return _norm(_reson(_reson(x, 500, 100), 1300, 150), 0.2)


def fricative(dur, seed=0):
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(int(dur * SR))
    return _norm(n - np.concatenate([[0], n[:-1]]), 0.08)


def stop(dur, burst=True, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = rng.standard_normal(n) * 1e-4
    if burst:
        b = int(0.006 * SR)
        y[-b:] += rng.standard_normal(b) * 0.4
    else:
        y += 0.15 * _reson(pulses(dur), 400, 200)  # voiced, no closure, no release
    return y


def _norm(y, peak):
    m = np.max(np.abs(y)) or 1.0
    return y / m * peak


HEAVY = {"sˤ", "dˤ", "tˤ", "ðˤ", "x", "ɣ", "q"}
STOPS = {"b", "t", "d", "k", "q", "tˤ", "dˤ", "ʔ", "ʒ"}
NASALS = {"m", "n", "ŋ"}


def render(phones, unit=0.11, harakat_override=None, seed=0, no_nasal=(), no_burst=(),
           light=(), jitter=0.0):
    """Render surface phones; returns (wave, segments).

    harakat_override: phone index -> harakat (vowels/ghunnah)
    no_nasal / no_burst / light: phone indices where the property is removed.
    """
    rng = np.random.default_rng(seed)
    harakat_override = harakat_override or {}
    parts, segs, t = [], [], 0.0
    prev_heavy = False
    for i, p in enumerate(phones):
        if p.deleted:
            continue
        j = 1 + rng.uniform(-jitter, jitter)
        if p.kind == "V":
            h = harakat_override.get(i, p.harakat or (2 if p.is_long else 1))
            d = h * unit * j
            heavy = prev_heavy and i not in light
            f2 = 1050 if heavy else (2100 if p.sym.startswith("i") else 1500)
            y = vowel(d, f2=f2, nasal=False)
        else:
            base = 0.07 * (2 if p.geminate else 1) * j
            if p.nasal and p.harakat:
                d = harakat_override.get(i, p.harakat) * unit * j
            else:
                d = base
            if p.sym in NASALS or (p.nasal and p.sym in ("j", "w")):
                y = oral_sonorant(d) if i in no_nasal else nasal_murmur(d)
            elif p.sym in STOPS:
                y = stop(d, burst=i not in no_burst, seed=seed + i)
            elif p.sym in ("l", "r", "j", "w"):
                y = oral_sonorant(d)
            else:
                y = fricative(d, seed + i)
            prev_heavy = (p.sym in HEAVY) or bool(p.heavy)
        segs.append(Segment(i, p.sym, t, t + len(y) / SR))
        parts.append(y)
        t += len(y) / SR
    tail = np.zeros(int(0.3 * SR))
    return np.concatenate(parts + [tail]).astype(np.float32), segs


class OracleAligner:
    """Returns the segment times the synthesiser used."""

    def __init__(self):
        self.table = {}

    def register(self, wav, segs):
        self.table[id(wav)] = segs

    def __call__(self, an, y, sr):
        return self.table[id(y)]
