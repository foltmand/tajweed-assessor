"""End-to-end assessment of one recitation of one ayah (or ayah span)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acoustics import load_audio, measure_instance, speaker_norm
from .align import Segment
from .config import Mode, get_mode
from .rules import REGISTRY, Analysis, analyse
from .scoring import Finding, Reference, score_instance
from .text.loader import load_quran
from .text.phonemizer import phonemize


@dataclass
class LahnError:
    lahn: str                    # "jali" | "khafi"
    rule_id: str
    rule_en: str
    rule_ar: str
    failure: str
    surah: int
    ayah: int
    word_index: int              # 0-based word in the ayah
    word: str                    # the Uthmani word
    char_offset: int             # offset of the letter in the ayah text
    letter: str
    start: float                 # seconds in the audio
    end: float
    measure: str
    value: float
    ref_median: Optional[float]
    ref_range: Optional[List[float]]
    n_reciters: int
    z: Optional[float]
    calibrated: bool
    variant: Optional[str] = None
    # which detector found it: "acoustic" (measured against reciters), "phonemes" (what the
    # model heard differs from the expected phonetic script) or "both"
    detector: str = "acoustic"
    heard: Optional[str] = None          # phonemes detector: heard / expected phonetic script
    expected_ph: Optional[str] = None


@dataclass
class Report:
    surah: int
    ayah: int
    mode: str
    text: str
    harakah_sec: float
    errors: List[LahnError]
    unscored: List[str] = field(default_factory=list)       # instance keys with no measurement
    consistency: List[str] = field(default_factory=list)    # cross-instance notes (khafi)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    def summary(self) -> str:
        lines = [f"{self.surah}:{self.ayah} [{self.mode}] {len(self.errors)} error(s)"]
        for e in self.errors:
            tag = "" if e.detector == "acoustic" else f" [{e.detector}]"
            lines.append(f"  {e.lahn:5s} {e.rule_en} ({e.failure}){tag} word {e.word_index + 1} «{e.word}» "
                         f"@ {e.start:.2f}-{e.end:.2f}s  {e.measure}={e.value:.2f}"
                         + (f" ref {e.ref_median:.2f} [{e.ref_range[0]:.2f},{e.ref_range[1]:.2f}] n={e.n_reciters}"
                            if e.ref_median is not None else " (uncalibrated)"))
        lines += [f"  note: {c}" for c in self.consistency]
        return "\n".join(lines)


def measure_all(an: Analysis, y: np.ndarray, sr: int, segments: List[Segment], max_formant: float = 5000.0,
                calibration: Optional[Tuple[float, float]] = None):
    """calibration: (a, b) duration->harakat mapping fitted for the aligner (default identity)."""
    norm = speaker_norm(y, sr, segments, an.phones, max_formant, calibration or (1.0, 1.0))
    out = {}
    for inst in an.instances:
        out[inst.key(an.utterance.surah, an.utterance.ayah)] = measure_instance(
            inst, y, sr, segments, an.phones, norm)
    return norm, out


def _consistency(an: Analysis, measured: Dict[str, Dict[str, float]]) -> List[str]:
    """Shatibiyyah consistency: munfasil must not exceed muttasil; ʿarid lengths consistent."""
    s, a = an.utterance.surah, an.utterance.ayah
    by = {}
    for inst in an.instances:
        h = measured.get(inst.key(s, a), {}).get("harakat")
        if h is not None and np.isfinite(h):
            by.setdefault(inst.rule_id, []).append(h)
    notes = []
    if by.get("madd_munfasil") and by.get("madd_muttasil"):
        if np.median(by["madd_munfasil"]) > np.median(by["madd_muttasil"]) + 0.75:
            notes.append("munfasil held longer than muttasil (not permitted: muttasil >= munfasil)")
    for r in ("madd_munfasil", "madd_muttasil", "madd_arid"):
        v = by.get(r, [])
        if len(v) >= 2 and (max(v) - min(v)) > 1.5:
            notes.append(f"{r} lengths inconsistent within the recitation ({min(v):.1f}-{max(v):.1f} harakat)")
    return notes


# How the two detectors combine, per rule (default "union": either detector may report).
# "phonemes": the acoustic finding is reported only if the phonemes detector also finds it.
# Ghunnah mushaddadah: on QDAT, picked on half of the speakers and tested on the other half
# (3 random splits x 2 folds, all 6 picked "phonemes"; test F1 0.86-0.94 vs 0.70-0.84 for the
# union), because the acoustic nasal-duration measure adds many false alarms there.
RULE_POLICY: Dict[str, str] = {"ghunnah_mushaddadah": "phonemes"}


class Assessor:
    """``phonemes``: optional :class:`~tajweed_assessor.phonemes.PhonemeDetector`.  It needs a CTC
    aligner that exposes its log-posteriors and vocabulary (``--aligner muaalem``).  Its findings
    are merged with the acoustic ones: one error per rule and word, marked with the detector(s)
    that found it.  ``detectors`` selects which detectors report ("acoustic", "phonemes");
    ``policy`` overrides :data:`RULE_POLICY` (rule id -> "union" | "phonemes")."""

    def __init__(self, aligner, reference: Optional[Reference] = None, mode="learner",
                 quran=None, max_formant: float = 5000.0, phonemes=None,
                 detectors: Sequence[str] = ("acoustic", "phonemes"),
                 policy: Optional[Dict[str, str]] = None):
        self.aligner = aligner
        self.policy = dict(RULE_POLICY if policy is None else policy)
        self.phonemes = phonemes
        self.detectors = tuple(detectors)
        self.reference = reference or Reference()
        self.mode: Mode = get_mode(mode)
        tol = getattr(aligner, "harakat_rel_tol", None)
        if tol and self.mode.harakat_rel_tol is None and self.mode.name in tol:
            self.mode = get_mode(self.mode, harakat_rel_tol=tol[self.mode.name])
        self.quran = quran or load_quran()
        self.max_formant = max_formant   # 5000 for adult male voices, 5500 for female/child

    def analysis(self, surah: int, ayah: int, pause_after: Sequence[int] = ()) -> Analysis:
        return analyse(phonemize(self.quran[(surah, ayah)].text, surah, ayah, pause_after=pause_after))

    def align(self, an: Analysis, y, sr, wav_path=None) -> List[Segment]:
        if hasattr(self.aligner, "acoustic_model"):           # MFA works from files
            return self.aligner.align(wav_path, an.phones)
        if callable(self.aligner) and not hasattr(self.aligner, "align"):
            return self.aligner(an, y, sr)
        return self.aligner.align(y, sr, an.phones)

    def assess(self, wav, surah: int, ayah: int, sr: int = 16000, pause_after: Sequence[int] = (),
               exclude_reciter: Optional[str] = None) -> Report:
        wav_path = wav if isinstance(wav, (str, bytes)) or hasattr(wav, "__fspath__") else None
        y = load_audio(wav, sr) if wav_path is not None else np.asarray(wav, dtype=np.float32)
        an = self.analysis(surah, ayah, pause_after)
        segs = self.align(an, y, sr, wav_path)
        norm, measured = measure_all(an, y, sr, segs, self.max_formant, getattr(self.aligner, "harakat_calibration", None))
        pos = {sg.phone_index: sg for sg in segs}
        words = an.utterance.words
        errors: List[LahnError] = []
        unscored = []
        for inst in an.instances:
            key = inst.key(surah, ayah)
            m = measured.get(key, {})
            if not m:
                unscored.append(key)
                continue
            ref = self.reference.get(key, exclude=exclude_reciter)
            for f in score_instance(inst, m, ref, self.mode):
                if not f.reported:
                    continue
                rule = REGISTRY[inst.rule_id]
                sgs = [pos[i] for i in inst.phone_idx if i in pos]
                p0 = an.phones[inst.phone_idx[0]]
                errors.append(LahnError(
                    f.lahn, inst.rule_id, rule.name_en, rule.name_ar, f.failure, surah, ayah, inst.word,
                    words[inst.word] if inst.word < len(words) else "", inst.char, p0.letter,
                    sgs[0].start if sgs else float("nan"), sgs[-1].end if sgs else float("nan"),
                    f.measure, f.value, f.ref_median, [f.ref_min, f.ref_max] if f.ref_min is not None else None,
                    f.n_ref, f.z, f.calibrated, inst.variant_id))
        if "acoustic" not in self.detectors:
            errors = []
        if self.phonemes is not None and "phonemes" in self.detectors:
            errors = self._merge_phonemes(an, segs, errors, surah, ayah, len(y) / sr)
        notes = _consistency(an, measured) if "khafi" in self.mode.report else []
        errors.sort(key=lambda e: (e.start, e.lahn))
        return Report(surah, ayah, self.mode.name, an.utterance.text, norm.unit, errors, unscored, notes)


    def _merge_phonemes(self, an: Analysis, segs: List[Segment], errors: List[LahnError],
                        surah: int, ayah: int, duration: float = 0.0) -> List[LahnError]:
        em = getattr(self.aligner, "last_emission", None)
        inv = getattr(self.aligner, "inv_vocab", None)
        if em is None or inv is None:
            raise RuntimeError("the phonemes detector needs a CTC aligner with a vocabulary (--aligner muaalem)")
        heard = self.phonemes.heard(em, inv, getattr(self.aligner, "blank", 0))
        pos = {sg.phone_index: sg for sg in segs}
        words = an.utterance.words
        found = self.phonemes.judge(an, heard, self.mode.name)
        if not self.phonemes.strict:
            have_ph = {(f.rule_id, f.word) for f in found}
            found += [f for f in self.phonemes.ikhfa_findings(an, segs, em, inv, duration, self.mode.name)
                      if (f.rule_id, f.word) not in have_ph]
        ph_keys = {(f.rule_id, f.word) for f in found if f.lahn in self.mode.report}
        errors = [e for e in errors if self.policy.get(e.rule_id, "union") != "phonemes"
                  or (e.rule_id, e.word_index) in ph_keys]
        have = {(e.rule_id, e.word_index): e for e in errors}
        for f in found:
            if f.lahn not in self.mode.report:
                continue
            e = have.get((f.rule_id, f.word))
            if e is not None:
                e.detector = "both"
                e.heard, e.expected_ph = f.heard_ph, f.expected_ph
                if f.lahn == "jali":
                    e.lahn = "jali"
                continue
            rule = REGISTRY[f.rule_id]
            sgs = [pos[i] for i in f.phone_idx if i in pos]
            if not sgs:
                sgs = [pos[i] for i, p in enumerate(an.phones) if p.word == f.word and i in pos]
            letter = an.phones[f.phone_idx[0]].letter if f.phone_idx else ""
            e = LahnError(
                f.lahn, f.rule_id, rule.name_en, rule.name_ar, f.failure, surah, ayah, f.word,
                words[f.word] if f.word < len(words) else "", f.char, letter,
                sgs[0].start if sgs else float("nan"), sgs[-1].end if sgs else float("nan"),
                ("plain_noon_share" if f.error_type == "posterior" else
                 "phoneme_count" if f.heard_len is not None else "phonemes"),
                f.heard_len if f.heard_len is not None else float("nan"), None,
                [min(f.permitted), max(f.permitted)] if f.permitted else None, 0, None, False, None,
                detector="phonemes", heard=f.heard_ph, expected_ph=f.expected_ph)
            errors.append(e)
            have[(f.rule_id, f.word)] = e
        return errors


def build_reference(recordings, aligner, quran=None, reference: Optional[Reference] = None,
                    max_formant: float = 5000.0, sr: int = 16000) -> Reference:
    """recordings: iterable of (reciter_id, surah, ayah, wav_path)."""
    quran = quran or load_quran()
    ref = reference or Reference()
    helper = Assessor(aligner, ref, "teacher", quran, max_formant)
    for reciter, s, a, path in recordings:
        y = load_audio(path, sr)
        an = helper.analysis(s, a)
        segs = helper.align(an, y, sr, path)
        _, measured = measure_all(an, y, sr, segs, max_formant, getattr(aligner, "harakat_calibration", None))
        for key, m in measured.items():
            ref.add(key, reciter, m)
    return ref
