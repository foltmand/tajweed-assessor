"""Precision/recall on QDAT (Al-Maʾida 109, three labelled rules).

QDAT (Harere & Jallad) as mirrored on Hugging Face (obadx/qdat, MIT) has 1,505
recordings of «قَالُوا۟ لَا عِلْمَ لَنَآ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ» with three binary labels:

  separate_tide   1 = madd munfasil present (in لَنَآ إِنَّكَ)
  the_tight_noon  1 = ghunnah of the mushaddad noon present (إِنَّكَ)
  concealment     1 = ikhfa of the noon present (أَنتَ)

The positive class here is *error* (label 0), because that is what the system
flags.  QDAT recordings start mid-ayah at «قالوا», so the assessor is run on
words 8-15 of 5:109 (``WORD_SPAN``) with ibtida at «قالوا».  Word indices and
character offsets are shifted back to full-ayah positions, so the reference
built from reciters' full recordings of 5:109 applies unchanged.

Run with local parquet files (download once from huggingface.co/datasets/obadx/qdat).
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SURAH, AYAH = 5, 109
WORD_SPAN = (7, 15)        # «قالوا» .. «الغيوب» (0-based, end exclusive)
LABELS = {
    # QDAT column -> (rule_id, word skeleton)
    "separate_tide": ("madd_munfasil", "لنا"),
    "the_tight_noon": ("ghunnah_mushaddadah", "انك"),
    "concealment": ("noon_ikhfa", "انت"),
}


@dataclass
class PR:
    rule: str
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else float("nan")


def iter_parquet(root):
    import pyarrow.parquet as pq
    for f in sorted(Path(root).rglob("*.parquet")):
        t = pq.read_table(f)
        for row in t.to_pylist():
            yield row


def decode_audio(audio) -> tuple:
    import soundfile as sf
    if isinstance(audio, dict) and audio.get("bytes"):
        y, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    elif isinstance(audio, dict) and audio.get("path"):
        y, sr = sf.read(audio["path"], dtype="float32")
    else:
        raise ValueError("unrecognised audio field")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    return y, 16000


def span_analysis(quran, pause_after=()):
    """Analysis of the QDAT span with word/char positions of the full ayah.
    ``pause_after``: full-ayah word indices where the speaker stopped (see gate.word_pauses)."""
    from ..rules import analyse
    from ..text.phonemizer import Utterance, phonemize

    full = quran[(SURAH, AYAH)].text
    words = full.split(" ")
    prefix = " ".join(words[:WORD_SPAN[0]]) + " "
    text = " ".join(words[WORD_SPAN[0]:WORD_SPAN[1]])
    u = phonemize(text, SURAH, AYAH, pause_after=[w - WORD_SPAN[0] for w in pause_after])
    for p in u.phones:
        p.word += WORD_SPAN[0]
        p.char += len(prefix)
    return analyse(Utterance(SURAH, AYAH, full, words, u.phones))


def evaluate(root, assessor, limit: Optional[int] = None, on_row=None) -> Dict[str, PR]:
    """Run the assessor on every QDAT row and tally per-rule confusion counts."""
    from ..align import AlignmentError
    from ..rules.variants import skeleton

    an = span_analysis(assessor.quran)
    words = an.utterance.words
    targets = {col: next(i for i, w in enumerate(words) if skeleton(w) == sk and i >= WORD_SPAN[0])
               for col, (_, sk) in LABELS.items()}
    counts = {col: PR(LABELS[col][0], 0, 0, 0, 0) for col in LABELS}
    orig = assessor.analysis
    base_formant = assessor.max_formant
    skipped: List[str] = []
    assessor.analysis = lambda s, a, pause_after=(): span_analysis(assessor.quran, pause_after)
    try:
        for n, row in enumerate(iter_parquet(root)):
            if limit and n >= limit:
                break
            y, sr = decode_audio(row["audio"])
            # QDAT gender: 0 male, 1 female -> formant ceiling for the F2 / A1-P0 measures
            assessor.max_formant = 5500.0 if row.get("gender") == 1 else base_formant
            try:
                rep = assessor.assess(y, SURAH, AYAH, sr=sr)
            except AlignmentError:
                skipped.append(row.get("id"))
                continue
            if on_row is not None:
                on_row(row, rep)
            for col, (rule_id, _) in LABELS.items():
                lab = row.get(col)
                if lab is None or (isinstance(lab, float) and np.isnan(lab)):
                    continue
                truth_error = int(lab) == 0
                flagged = any(e.rule_id == rule_id and e.word_index == targets[col] for e in rep.errors)
                c = counts[col]
                if truth_error and flagged:
                    c.tp += 1
                elif truth_error:
                    c.fn += 1
                elif flagged:
                    c.fp += 1
                else:
                    c.tn += 1
    finally:
        assessor.analysis = orig
        assessor.max_formant = base_formant
    evaluate.skipped = skipped          # rows that could not be aligned (clipped / far too short)
    return counts


def format_results(counts: Dict[str, PR], mode: str) -> str:
    lines = [f"QDAT precision/recall (positive = error), mode={mode}"]
    for col, c in counts.items():
        lines.append(f"  {col:15s} {c.rule:20s} P={c.precision:.3f} R={c.recall:.3f} F1={c.f1:.3f} "
                     f"(tp={c.tp} fp={c.fp} fn={c.fn} tn={c.tn})")
    return "\n".join(lines)
