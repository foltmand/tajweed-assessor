"""Precision/recall on QDAT (Al-Maʾida 109, three labelled rules).

QDAT (Osman, Mustafa and Faisal, 2021) as mirrored on Hugging Face (obadx/qdat, MIT) has 1,505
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
# QDAT's gender code.  Checked on 16 Dec 2026 against voice pitch (one clip per speaker: median 223 Hz
# for code 0, 149 Hz for code 1) and against the names in obadx/qdat_bench.  Before that this module
# read it the other way round.
GENDER_NAMES = {0: "female", 1: "male"}
FEMALE_MAX_FORMANT = 5500.0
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


def formant_ceiling(row: Dict, base: float) -> float:
    """Formant ceiling for the F2 / A1-P0 measures of one QDAT clip: higher for a woman's voice."""
    return FEMALE_MAX_FORMANT if GENDER_NAMES.get(row.get("gender")) == "female" else base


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
        from ..acoustics import mix_down
        y = mix_down(y)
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
            assessor.max_formant = formant_ceiling(row, base_formant)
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


# ------------------------------------------------------------------ pooled-norms path
# With pooled norms (norms.py) a finding is a flag or an "unsure" note, so QDAT is scored on
# both tiers, speaker by speaker, and its labels calibrate the confidence of a finding.
def targets(quran) -> Dict[str, tuple]:
    """QDAT column -> (rule_id, full-ayah word index)."""
    from ..rules.variants import skeleton
    words = span_analysis(quran).utterance.words
    return {col: (rule, next(i for i, w in enumerate(words) if skeleton(w) == sk and i >= WORD_SPAN[0]))
            for col, (rule, sk) in LABELS.items()}


def speaker_of(meta: Dict) -> str:
    """QDAT's original ids are "s<speaker>_<take>"."""
    return str(meta.get("original_id") or meta.get("id")).split("_")[0]


def measure_clip(row: Dict, assessor):
    """(row without its audio, Measurement) of one QDAT clip, measured on the QDAT span."""
    orig, base = assessor.analysis, assessor.max_formant
    y, sr = decode_audio(row["audio"])
    assessor.analysis = lambda s, a, pause_after=(): span_analysis(assessor.quran, pause_after)
    assessor.max_formant = formant_ceiling(row, base)
    try:
        return {k: v for k, v in row.items() if k != "audio"}, assessor.measure(y, SURAH, AYAH, sr)
    finally:
        assessor.analysis, assessor.max_formant = orig, base


def measure_clips(root, assessor, limit: Optional[int] = None, on_error=None) -> List[tuple]:
    out = []
    for n, row in enumerate(iter_parquet(root)):
        if limit and n >= limit:
            break
        try:
            out.append(measure_clip(row, assessor))
        except Exception as e:                    # reported by the caller, not hidden
            if on_error is not None:
                on_error(row.get("id"), e)
    return out


def tier_table(clips, assessor) -> List[Dict]:
    """One row per clip and labelled rule: the teacher's label (``err``), the tier the assessor
    put the instance in ("flag", "unsure", "ok", or "unassessable" for a clip it could not
    follow), which detector found it, and the pool z of the measured length (the input of the
    confidence curves, with ``both`` = the phonemes detector reports the rule there)."""
    from ..scoring import score_norms
    tg = targets(assessor.quran)
    rows: List[Dict] = []
    for meta, ms in clips:
        labels = {col: meta.get(col) for col in tg}
        labels = {c: int(v) == 0 for c, v in labels.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}
        base = dict(clip=meta.get("id"), speaker=speaker_of(meta), gender=meta.get("gender"))
        if ms.status != "ok":
            rows += [dict(base, rule=tg[c][0], err=e, tier="unassessable", detector=None, failure=None, both=False,
                          z=None, seconds=None, confidence=None) for c, e in labels.items()]
            continue
        rep = assessor.judge(ms)
        unit = assessor.reader_unit(ms)
        found = {}
        for tier, lst in (("flag", rep.errors), ("unsure", rep.unsure)):
            for e in lst:
                found.setdefault((e.rule_id, e.word_index), (tier, e))
        for col, err in labels.items():
            rule, w = tg[col]
            inst = next((i for i in ms.an.instances if i.rule_id == rule and i.word == w), None)
            z = sec = None
            m = ms.measured.get(inst.key(SURAH, AYAH), {}) if inst is not None else {}
            if m:
                v = score_norms(inst, m, assessor.norms, assessor.mode, unit, assessor.route)[1].get("seconds")
                z = None if v is None else v.z
                sec = m.get("seconds")
            tier, e = found.get((rule, w), ("ok", None))
            both = bool(e is not None and e.detector in ("phonemes", "both"))
            rows.append(dict(base, rule=rule, err=err, tier=tier, detector=None if e is None else e.detector,
                             failure=None if e is None else e.failure, both=both, z=z, seconds=sec,
                             confidence=assessor.norms.p_error(rule, "low", z, both)))
    return rows


def tier_results(rows: List[Dict]) -> Dict[str, Dict]:
    """Per rule: precision and recall of the flags alone and of flags plus unsure notes.
    An unassessable clip finds nothing (its errors count as missed)."""
    out: Dict[str, Dict] = {}
    for rule in dict.fromkeys(r["rule"] for r in rows):
        R = [r for r in rows if r["rule"] == rule]
        errors = sum(r["err"] for r in R)
        d = dict(n=len(R), errors=errors, unassessable=sum(r["tier"] == "unassessable" for r in R))
        for name, tiers in (("flags", ("flag",)), ("flags_unsure", ("flag", "unsure"))):
            tp = sum(r["err"] and r["tier"] in tiers for r in R)
            fp = sum((not r["err"]) and r["tier"] in tiers for r in R)
            d[name] = dict(tp=tp, fp=fp, precision=tp / (tp + fp) if tp + fp else float("nan"),
                           recall=tp / errors if errors else float("nan"))
        out[rule] = d
    return out


def format_tiers(res: Dict[str, Dict], label: str = "") -> str:
    lines = [f"QDAT (positive = error){' ' + label if label else ''}"]
    for rule, d in res.items():
        f, u = d["flags"], d["flags_unsure"]
        lines.append(f"  {rule:22s} clips {d['n']:4d} errors {d['errors']:4d} | flags: P {f['precision']:.3f} R {f['recall']:.3f} "
                     f"(tp {f['tp']} fp {f['fp']}) | flags + unsure: P {u['precision']:.3f} R {u['recall']:.3f} "
                     f"(tp {u['tp']} fp {u['fp']})")
    return "\n".join(lines)


def by_speaker(rows: List[Dict]) -> List[Dict]:
    """Per rule and speaker: clips, errors, how many errors a flag found and how many a flag or
    an unsure note found, and how many correct clips got a flag or an unsure note."""
    keys = dict.fromkeys((r["rule"], r["speaker"]) for r in rows)
    out = []
    for rule, sp in keys:
        R = [r for r in rows if r["rule"] == rule and r["speaker"] == sp]
        errors = sum(r["err"] for r in R)
        tp_f = sum(r["err"] and r["tier"] == "flag" for r in R)
        tp_u = sum(r["err"] and r["tier"] in ("flag", "unsure") for r in R)
        out.append(dict(rule=rule, speaker=sp, gender=R[0]["gender"], clips=len(R), errors=errors,
                        found_by_flag=tp_f, found_by_flag_or_unsure=tp_u,
                        recall_flag=tp_f / errors if errors else None,
                        recall_flag_or_unsure=tp_u / errors if errors else None,
                        false_flags=sum((not r["err"]) and r["tier"] == "flag" for r in R),
                        false_unsure=sum((not r["err"]) and r["tier"] == "unsure" for r in R)))
    return out


def format_speakers(table: List[Dict]) -> str:
    """Per rule: how recall is spread over the speakers who made the error."""
    lines = []
    for rule in dict.fromkeys(t["rule"] for t in table):
        T = [t for t in table if t["rule"] == rule]
        E = [t for t in T if t["errors"]]
        line = (f"  {rule:22s} speakers {len(T)}, with errors {len(E)} ({sum(t['errors'] for t in E)} errors), "
                f"with a false flag {sum(t['false_flags'] > 0 for t in T)}")
        lines.append(line)
        for name, key in (("flags", "recall_flag"), ("flags + unsure", "recall_flag_or_unsure")):
            r = np.array([t[key] for t in E], dtype=float)
            if not len(r):
                continue
            lines.append(f"      {name:15s} recall per speaker: mean {r.mean():.3f} median {np.median(r):.3f}; "
                         f"none found {int((r == 0).sum())}, at least half {int((r >= 0.5).sum())}, all {int((r == 1).sum())}")
            for g, gname in sorted(GENDER_NAMES.items()):
                rg = np.array([t[key] for t in E if t["gender"] == g], dtype=float)
                if len(rg):
                    lines.append(f"          {gname:6s} speakers {len(rg):3d} mean {rg.mean():.3f}")
    return "\n".join(lines)


def confidence_rows(rows: List[Dict]) -> List[Dict]:
    """The rows the confidence curves are fitted on: assessable clips with a measured length."""
    return [r for r in rows if r["tier"] != "unassessable" and r["z"] is not None and np.isfinite(r["z"])]


def reliability_report(rows: List[Dict], folds: int = 5, seed: int = 0) -> str:
    """Reliability of the confidence curves on speakers left out of the fit (``folds`` groups of
    whole speakers): predicted probability against the teachers' labels."""
    from .. import confidence as CF
    R = confidence_rows(rows)
    pred = CF.cross_validate(R, folds, seed)
    err = np.array([r["err"] for r in R])
    lines = [f"Confidence = P(a teacher marks the instance wrong); {len(R)} instances, "
             f"{len({r['speaker'] for r in R})} speakers, {folds} folds of whole speakers"]
    for rule in list(CF.LABELLED) + ["all three"]:
        sel = np.array([rule == "all three" or r["rule"] == rule for r in R])
        if not sel.any():
            continue
        table, brier, ece = CF.reliability(pred[sel], err[sel])
        base = float(err[sel].mean())
        lines.append(f"  {rule}: n {int(sel.sum())}, error rate {base:.3f}, Brier {brier:.4f} "
                     f"(always saying the error rate: {base * (1 - base):.4f}), mean gap {ece:.4f}")
        if rule == "all three":
            lines += [f"      predicted {lo:.2f}-{hi:.2f}  n {n:4d}  mean predicted {mp:.3f}  observed {ob:.3f}"
                      for lo, hi, n, mp, ob in table]
    for rule in CF.LABELLED:
        for tier in ("flag", "unsure", "ok"):
            sel = np.array([r["rule"] == rule and r["tier"] == tier for r in R])
            if sel.any():
                lines.append(f"  {rule:22s} {tier:7s} n {int(sel.sum()):4d}  mean confidence {np.nanmean(pred[sel]):.3f}  "
                             f"observed error rate {err[sel].mean():.3f}")
    return "\n".join(lines)

