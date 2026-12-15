"""Aligner boundary error against hand-corrected phone boundaries (gold set).

Workflow (needs a person with Praat and some phonetics training):

1. ``tajweed export-gold --audio <recordings> --aligner muaalem --out gold/ --n 200``
   writes, per recording, ``<id>.wav`` and ``<id>.TextGrid`` with two interval
   tiers, ``words`` and ``phones``, pre-filled with the aligner's boundaries, plus
   ``GOLD_PROTOCOL.md``.  The aligner's own copy goes to ``gold/_aligner/`` and is
   never shown to the annotator as such.
2. The annotator opens each pair in Praat, moves every phone boundary to where it
   belongs on the spectrogram and waveform (labels stay as they are), and saves.
3. ``tajweed boundary-error --gold gold/ --pred gold/_aligner/`` reports, per
   phone class and overall, the median and 90th percentile absolute boundary
   error in ms and the share within 20 ms (the usual forced-alignment yardstick).

The TextGrid reader/writer here handles the long text format Praat saves by default.
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

GOLD_PROTOCOL = """# Gold phone boundaries: annotation protocol

Each `<id>.TextGrid` opens with `<id>.wav` in Praat (select both > View & Edit).
Tier `phones` holds this tool's guesses; tier `words` is for orientation only.

1. Do not add, delete or relabel intervals. Only move boundaries.
2. Put each boundary where the spectrogram and waveform show the change:
   - vowel onset/offset: start/end of clear F2 and periodicity;
   - stops (incl. qalqalah letters): closure starts at the drop in energy, the
     burst belongs to the stop; a qalqalah echo belongs to the stop as well;
   - nasals and ghunnah: the whole nasal murmur, including the ghunnah of a
     mushaddad noon/meem or of ikhfa/idgham;
   - madd: the full held vowel, up to the start of the next consonant;
   - silence between words belongs to no phone; leave it inside the interval
     where it already is and note the recording id in `notes.csv`.
3. If a phone is not there at all (e.g. the reciter skipped it), squeeze its
   interval to ~10 ms at the place it should be and note it.
4. Save with File > Save as text file, keeping the name.

Budget about 5-8 minutes per ayah. Two annotators on 20 shared files lets us
measure how far two people disagree (the floor for any aligner).
"""


# ------------------------------------------------------------------ TextGrid I/O
def write_textgrid(path, duration: float, tiers: Dict[str, List[Tuple[float, float, str]]]):
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0",
             f"xmax = {duration:.4f}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for n, (name, ivs) in enumerate(tiers.items(), 1):
        ivs = _fill(ivs, duration)
        lines += [f"    item [{n}]:", '        class = "IntervalTier"', f'        name = "{name}"',
                  "        xmin = 0", f"        xmax = {duration:.4f}", f"        intervals: size = {len(ivs)}"]
        for k, (a, b, t) in enumerate(ivs, 1):
            t = t.replace('"', '""')
            lines += [f"        intervals [{k}]:", f"            xmin = {a:.4f}", f"            xmax = {b:.4f}",
                      f'            text = "{t}"']
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fill(ivs, duration):
    """Praat needs contiguous intervals: fill gaps with empty ones."""
    out, t = [], 0.0
    for a, b, lab in sorted(ivs):
        a, b = max(a, t), max(b, a)
        if a > t + 1e-4:
            out.append((t, a, ""))
        if b > a:
            out.append((a, b, lab))
            t = b
    if duration > t + 1e-4:
        out.append((t, duration, ""))
    return out


def read_textgrid(path) -> Dict[str, List[Tuple[float, float, str]]]:
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    tiers: Dict[str, List[Tuple[float, float, str]]] = {}
    for m in re.finditer(r'name = "([^"]*)"(.*?)(?=item \[\d+\]:|\Z)', txt, re.S):
        ivs = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"', m.group(2))
        tiers[m.group(1)] = [(float(a), float(b), t.replace('""', '"')) for a, b, t in ivs]
    return tiers


# ------------------------------------------------------------------ export
def export_gold(items, out_dir, n: int = 200, seed: int = 0) -> int:
    """items: iterable of (rec_id, y, sr, an, segments).  Picks ``n`` at random (seeded)."""
    import soundfile as sf
    out = Path(out_dir)
    (out / "_aligner").mkdir(parents=True, exist_ok=True)
    items = list(items)
    random.Random(seed).shuffle(items)
    rows = []
    for rec_id, y, sr, an, segs in items[:n]:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", rec_id)
        dur = len(y) / sr
        phones = [(s.start, s.end, an.phones[s.phone_index].sym) for s in segs]
        words: Dict[int, List[float]] = {}
        for s in segs:
            w = an.phones[s.phone_index].word
            words.setdefault(w, [s.start, s.end])
            words[w][1] = s.end
        wtier = [(a, b, an.utterance.words[w]) for w, (a, b) in sorted(words.items())]
        tiers = {"words": wtier, "phones": phones}
        sf.write(out / f"{safe}.wav", y, sr)
        write_textgrid(out / f"{safe}.TextGrid", dur, tiers)
        write_textgrid(out / "_aligner" / f"{safe}.TextGrid", dur, tiers)
        rows.append((safe, rec_id, f"{dur:.2f}", len(phones)))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "recording", "seconds", "phones"])
        w.writerows(rows)
    (out / "GOLD_PROTOCOL.md").write_text(GOLD_PROTOCOL, encoding="utf-8")
    (out / "notes.csv").write_text("file,note\n", encoding="utf-8")
    return len(rows)


# ------------------------------------------------------------------ scoring
VOWELS = set("aiue")


def phone_class(sym: str) -> str:
    if not sym:
        return "other"
    if sym.endswith("ː"):
        return "madd"
    if sym in VOWELS:
        return "short_vowel"
    if sym in ("n", "m", "ŋ"):
        return "nasal"
    if sym in ("b", "t", "d", "tˤ", "dˤ", "k", "q", "ʔ", "ʒ"):
        return "stop"
    return "other_consonant"


@dataclass
class BoundaryReport:
    n_files: int
    n_boundaries: int
    by_class: Dict[str, Dict[str, float]]

    def format(self) -> str:
        lines = [f"{self.n_boundaries} boundaries in {self.n_files} files (absolute error, ms)"]
        for c, d in sorted(self.by_class.items(), key=lambda x: -x[1]["n"]):
            lines.append(f"  {c:16s} n={int(d['n']):5d}  median={d['median']:6.1f}  p90={d['p90']:6.1f}  "
                         f"within20ms={d['within20']:.0%}")
        return "\n".join(lines)


def boundary_error(gold_dir, pred_dir, tier: str = "phones") -> BoundaryReport:
    """Compare boundaries interval by interval (labels must match one-to-one; empty gap
    intervals are ignored).  Each phone contributes its start and end."""
    errs: Dict[str, List[float]] = {}
    n_files = 0
    for g in sorted(Path(gold_dir).glob("*.TextGrid")):
        p = Path(pred_dir) / g.name
        if not p.exists():
            continue
        gi = [x for x in read_textgrid(g).get(tier, []) if x[2]]
        pi = [x for x in read_textgrid(p).get(tier, []) if x[2]]
        if len(gi) != len(pi) or any(a[2] != b[2] for a, b in zip(gi, pi)):
            raise ValueError(f"{g.name}: phone labels differ between gold and prediction (do not relabel)")
        n_files += 1
        for (ga, gb, lab), (pa, pb, _) in zip(gi, pi):
            c = phone_class(lab)
            errs.setdefault(c, []).extend([abs(ga - pa) * 1000, abs(gb - pb) * 1000])
    allv = [v for vs in errs.values() for v in vs]
    if allv:
        errs["ALL"] = allv
    by = {c: {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
              "within20": float(np.mean(np.asarray(v) <= 20))} for c, v in errs.items()}
    return BoundaryReport(n_files, len(allv), by)
