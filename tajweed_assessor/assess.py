"""End-to-end assessment of one recitation of one ayah (or ayah span)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acoustics import load_audio, measure_instance, speaker_norm
from .align import Segment
from . import gate as gate_mod
from . import reading
from .abstain import Abstain, group_of, rule_group
from .confidence import LABELLED, side_of
from .config import Mode, get_mode
from .rules import REGISTRY, Analysis, analyse
from .rules.variants import ROUTE_LENGTHS
from .scoring import QASR_RULES, Finding, Reference, score_instance, score_norms
from .text.loader import load_quran
from .text.phonemizer import phonemize


# Seconds of silence tried, in this order, around a recording whose first or last word the
# model did not find (see Assessor._edge_retry)
EDGE_PADS = (0.24, 0.48)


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
    # how far past the acceptance boundary the value lies (norms path: past the flag bound, in spreads)
    excursion: Optional[float] = None
    # norms path: the probability that a teacher marks this wrong, for the rules with labelled
    # learner recordings (confidence.py), else None.  Per-instance reference path (abstain.py):
    # 1 - p-value against what certified reciters also do.
    confidence: Optional[float] = None
    ph_failure: Optional[str] = None     # phonemes detector's own failure, count and excursion
    ph_len: Optional[float] = None
    ph_excursion: Optional[float] = None
    ph_group: Optional[str] = None
    # norms path: share of certified-reciter values at least as extreme as this one, and the
    # pool it was judged against (e.g. "seconds|ghunnah_mushaddadah|")
    p_reciters: Optional[float] = None
    group: Optional[str] = None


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
    # findings a human should check: unusual, but certified reciters produce values as unusual
    unsure: List[LahnError] = field(default_factory=list)
    # "ok", or "unassessable" when the model cannot follow the recording (see gate.py)
    status: str = "ok"
    notes: List[str] = field(default_factory=list)          # crop, pauses, route

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    def summary(self) -> str:
        if self.status != "ok":
            return f"{self.surah}:{self.ayah} [{self.mode}] {self.status}: " + "; ".join(self.notes)
        lines = [f"{self.surah}:{self.ayah} [{self.mode}] {len(self.errors)} error(s), {len(self.unsure)} unsure"]
        for e in self.errors:
            tag = "" if e.detector == "acoustic" else f" [{e.detector}]"
            lines.append(f"  {e.lahn:5s} {e.rule_en} ({e.failure}){tag} word {e.word_index + 1} «{e.word}» "
                         f"@ {e.start:.2f}-{e.end:.2f}s  {e.measure}={e.value:.2f}"
                         + (f" ref {e.ref_median:.2f} [{e.ref_range[0]:.2f},{e.ref_range[1]:.2f}] n={e.n_reciters}"
                            if e.ref_median is not None
                            else f" limit {e.ref_range[1]:.3g}" if e.measure == "plain_noon_share" and e.ref_range
                            else " (uncalibrated)")
                         + (f"  P(teacher marks it wrong)={e.confidence:.2f}"
                            if e.confidence is not None and e.p_reciters is not None else ""))
        for e in self.unsure:
            how = []
            if e.p_reciters is not None:
                how.append(f"{100 * e.p_reciters:.1f}% of certified-reciter values are as extreme")
            if e.confidence is not None:
                how.append(f"P(teacher marks it wrong)={e.confidence:.2f}")
            lines.append(f"  unsure {e.lahn:5s} {e.rule_en} ({e.failure}) word {e.word_index + 1} «{e.word}» "
                         f"@ {e.start:.2f}-{e.end:.2f}s  {e.measure}={e.value:.2f}" + ("  " + "; ".join(how) if how else ""))
        lines += [f"  note: {c}" for c in self.consistency + self.notes]
        return "\n".join(lines)


def measure_all(an: Analysis, y: np.ndarray, sr: int, segments: List[Segment], max_formant: float = 5000.0,
                calibration: Optional[Tuple[float, float]] = None, unit: Optional[float] = None):
    """calibration: (a, b) duration->harakat mapping fitted for the aligner (default identity).
    unit: seconds per harakah to use instead of the recording's own estimate."""
    norm = speaker_norm(y, sr, segments, an.phones, max_formant, calibration or (1.0, 1.0), unit)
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
                 policy: Optional[Dict[str, str]] = None, abstain="default", route: str = "shatibiyyah",
                 gate: bool = True, detect_pauses: bool = True, norms="auto",
                 edge_pads: Sequence[float] = EDGE_PADS, loose_boundary: bool = True):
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
        # abstain: Abstain table, None (flag every finding, as before) or "default" (bundled table)
        self.abstain: Optional[Abstain] = Abstain.load() if abstain == "default" else abstain
        if route not in ROUTE_LENGTHS:
            raise ValueError(f"route must be one of {sorted(ROUTE_LENGTHS)}")
        self.route = route
        self.gate = gate                 # crop extra speech, refuse recordings the model cannot follow
        self.detect_pauses = detect_pauses
        # edge_pads: lengths of silence to try around a recording whose first or last word was
        # not found; () reads every recording once, as cut
        self.edge_pads = tuple(edge_pads or ())
        # loose_boundary: a length flag whose boundary lies in a stretch the model left blank is
        # given as unsure unless it holds wherever in that stretch the boundary is
        self.loose_boundary = loose_boundary
        # norms: pooled norms of certified reciters fitted for this aligner (norms.py).  "auto"
        # takes the aligner's own (the Quran Muʿallim aligner carries the bundled table); None
        # scores against the per-instance reference as before.
        self.norms = getattr(aligner, "norms", None) if isinstance(norms, str) and norms == "auto" else norms

    def analysis(self, surah: int, ayah: int, pause_after: Sequence[int] = ()) -> Analysis:
        return analyse(phonemize(self.quran[(surah, ayah)].text, surah, ayah, pause_after=pause_after))

    def _routed(self, an: Analysis) -> Analysis:
        extra = ROUTE_LENGTHS[self.route]
        if extra:
            for inst in an.instances:
                if inst.rule_id in extra and "harakat" in inst.expected:
                    inst.expected = dict(inst.expected,
                                         harakat=sorted(set(inst.expected["harakat"]) | set(extra[inst.rule_id])))
        return an

    def align(self, an: Analysis, y, sr, wav_path=None) -> List[Segment]:
        if hasattr(self.aligner, "acoustic_model"):           # MFA works from files
            return self.aligner.align(wav_path, an.phones)
        if callable(self.aligner) and not hasattr(self.aligner, "align"):
            return self.aligner(an, y, sr)
        return self.aligner.align(y, sr, an.phones)

    def measure(self, wav, surah: int, ayah: int, sr: int = 16000, pause_after: Sequence[int] = (),
                harakah_unit: Optional[float] = None) -> "Measurement":
        """Everything that does not depend on the mode or the reference: what was actually read
        (stops, repeats, extra speech; see reading.py), alignment of each breath group, acoustic
        measures and the heard phonetic script.
        ``harakah_unit``: the reader's seconds per harakah over a session (see session_unit)."""
        wav_path = wav if isinstance(wav, (str, bytes)) or hasattr(wav, "__fspath__") else None
        y = load_audio(wav, sr) if wav_path is not None else np.asarray(wav, dtype=np.float32)
        full = self.analysis(surah, ayah, pause_after)
        notes: List[str] = []
        inv = getattr(self.aligner, "inv_vocab", None)
        plan, parts, em = None, [], None
        if self.gate and inv is not None and hasattr(self.aligner, "emit"):
            em = self.aligner.emit(y)
            blank = getattr(self.aligner, "blank", 0)
            fs = len(y) / sr / max(1, em.shape[0])

            def plan_for(e: np.ndarray) -> reading.Plan:
                return reading.plan_reading(y, sr, reading.heard_chars(e, inv, blank), fs,
                                            reading.expected_chars(full), len(full.utterance.words),
                                            min_pause=reading.MIN_PAUSE_SEC if self.detect_pauses else 1e9,
                                            script_with_stop=lambda w: reading.expected_chars(
                                                self.analysis(surah, ayah, sorted(set(pause_after) | {w}))))

            plan = plan_for(em)
            em, plan = self._edge_retry(y, sr, em, plan, plan_for)
            if not plan.assessable:
                why = (f"heard script differs from the ayah by {plan.cer:.0%}" if plan.cer > reading.MAX_CER
                       else f"only {plan.coverage:.0%} of the ayah's words were found")
                return Measurement(surah, ayah, full, [], None, {}, None, plan, [], 0.0, "unassessable",
                                   [f"the model could not follow this recording ({why}); nothing was judged"]
                                   + plan.notes)
            an, parts = reading.perform(
                plan, lambda stops: self.analysis(surah, ayah, sorted(set(pause_after) | set(stops))),
                plan.first_word, plan.last_word)
            segs = self._align_parts(an, parts, y, sr, em, fs)
            notes += plan.notes
            words = an.utterance.words
            if plan.stops():
                notes.append("stopped after " + ", ".join(f"«{words[w]}»" for w in plan.stops())
                             + ": judged in waqf/ibtida form")
        else:
            an = full
            segs = self.align(an, y, sr, wav_path)
            em = getattr(self.aligner, "last_emission", None)
        pauses = plan.stops() if plan is not None else []
        an = self._routed(an)
        norm, measured = measure_all(an, y, sr, segs, self.max_formant, getattr(self.aligner, "harakat_calibration", None),
                                     harakah_unit)
        heard = None
        if self.phonemes is not None and em is not None and inv is not None:
            blank = getattr(self.aligner, "blank", 0)
            if parts:
                for part in parts:
                    part.heard = self.phonemes.heard(em[part.f0:part.f1], inv, blank) if part.f1 > part.f0 else ""
                heard = " ".join(part.heard for part in parts)
            else:
                heard = self.phonemes.heard(em, inv, blank)
        return Measurement(surah, ayah, an, segs, norm, measured, heard, plan, pauses, 0.0, "ok", notes,
                           em, len(y) / sr, parts)

    def _edge_retry(self, y: np.ndarray, sr: int, em: np.ndarray, plan, plan_for):
        """The model output and reading plan to go on with.

        The model does not hear the first or last word of a recording that is cut right at the
        speech: with no silence before the first sound or after the last one, it writes that
        word incompletely or not at all, and the reading plan then leaves the word out ("not
        found in the recording").  When that happens, or the recording could not be followed
        at all, the recording is read again with silence added at both ends (``edge_pads``, in
        that order).  The model output of such a reading, cut back to the recording's own
        frames, replaces the first one if its plan can be judged and finds more of the ayah's
        words.  A recording whose first and last words were found is never read twice, so its
        result is the same with and without this step."""

        def lacking(p) -> Tuple[int, bool]:
            found = set(p.judged_words())
            missing = sum(1 for w in range(p.first_word, p.last_word + 1) if w not in found)
            return missing, (not p.assessable) or p.first_word not in found or p.last_word not in found

        missing, again = lacking(plan)
        if not again or not self.edge_pads:
            return em, plan
        T = em.shape[0]
        used = None
        for pad in self.edge_pads:
            n = int(round(pad * sr))
            if n <= 0:
                continue
            silence = np.zeros(n, dtype=np.float32)
            wide = self.aligner.emit(np.concatenate([silence, np.asarray(y, dtype=np.float32), silence]))
            j0 = int(round(n / (len(y) + 2 * n) * wide.shape[0]))
            cut = wide[j0:j0 + T]
            if cut.shape[0] != T:
                continue
            p2 = plan_for(cut)
            m2, a2 = lacking(p2)
            if p2.assessable and (not plan.assessable or m2 < missing):
                em, plan, missing, again, used = cut, p2, m2, a2, pad
            if not again:
                break
        if hasattr(self.aligner, "last_emission"):
            self.aligner.last_emission = em
        if used is not None:
            plan.notes.append(f"read with {used:.2f} s of silence added at both ends: without it the model "
                              "missed a word at the start or end of the recording")
        return em, plan

    def _align_parts(self, an: Analysis, parts, y: np.ndarray, sr: int, em: np.ndarray, fs: float) -> List[Segment]:
        """Align every breath group on its own stretch of audio and model output."""
        from .align import AlignmentError
        segs: List[Segment] = []
        T = em.shape[0]
        for k, part in enumerate(parts):
            c = part.chunk
            f0 = max(0, int(np.floor(c.t0 / fs)))
            f1 = min(T, int(np.ceil(c.t1 / fs)))
            a, b = int(round(f0 * fs * sr)), min(len(y), int(round(f1 * fs * sr)))
            sub = an.phones[part.offset: part.offset + len(part.local)]
            part.t0, part.t1, part.f0, part.f1 = a / sr, b / sr, f0, f1
            try:
                got = self.aligner.align(y[a:b], sr, sub, emission=em[f0:f1])
            except AlignmentError:
                part.aligned = False
                continue
            for g in got:
                g.phone_index += part.offset
                g.start += a / sr
                g.end += a / sr
                for side in ("loose_start", "loose_end"):
                    rng = getattr(g, side, None)
                    if rng is not None:
                        setattr(g, side, (rng[0] + a / sr, rng[1] + a / sr))
            segs += got
        return segs

    def assess(self, wav, surah: int, ayah: int, sr: int = 16000, pause_after: Sequence[int] = (),
               exclude_reciter: Optional[str] = None) -> Report:
        return self.judge(self.measure(wav, surah, ayah, sr, pause_after), exclude_reciter)

    def judge(self, ms: "Measurement", exclude_reciter: Optional[str] = None) -> Report:
        surah, ayah, an, segs = ms.surah, ms.ayah, ms.an, ms.segs
        if ms.status != "ok":
            return Report(surah, ayah, self.mode.name, an.utterance.text, float("nan"), [], [], [], [],
                          ms.status, list(ms.notes))
        if self.norms is not None:
            return self._judge_norms(ms)
        measured = ms.measured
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
                    f.n_ref, f.z, f.calibrated, inst.variant_id, excursion=f.excursion))
        if "acoustic" not in self.detectors:
            errors = []
        if self.phonemes is not None and "phonemes" in self.detectors:
            errors = self._merge_phonemes(an, segs, errors, surah, ayah, ms.duration,
                                          heard=ms.heard, emission=ms.emission, parts=ms.parts)
        self._mark_contradicted(an, measured, errors, surah, ayah)
        for e in errors:
            e.start += ms.offset
            e.end += ms.offset
        notes = _consistency(an, measured) if "khafi" in self.mode.report else []
        errors.sort(key=lambda e: (e.start, e.lahn))
        unsure: List[LahnError] = []
        if self.abstain is not None:
            keep = []
            for e in errors:
                verdict = self._verdict(e)
                (keep if verdict == "flag" else unsure).append(e)
            errors = keep
        return Report(surah, ayah, self.mode.name, an.utterance.text, ms.norm.unit, errors, unscored, notes,
                      unsure, "ok", list(ms.notes))

    # a phonemes-detector length that the measured length contradicts by this much is dropped:
    # the model's letter count collapses on long held vowels, the measured seconds do not
    CONTRADICTED_Z = 1.0

    def reader_unit(self, ms: "Measurement") -> float:
        """The reader's seconds per short vowel as the norms use it (shrunk towards the reciters'
        median when the recording has few short vowels; a given session unit is trusted)."""
        n = getattr(ms.norm, "unit_n", 0)
        return self.norms.unit(ms.norm.unit, n if n else 1e9)

    def _judge_norms(self, ms: "Measurement") -> Report:
        """Judge against the pooled norms of certified reciters (norms.py): a finding is a flag
        only beyond anything they produce, by a margin; the outer 2.5 % of what they do is unsure."""
        surah, ayah, an, segs = ms.surah, ms.ayah, ms.an, ms.segs
        pos = {sg.phone_index: sg for sg in segs}
        words = an.utterance.words
        unit = self.reader_unit(ms)
        errors: List[LahnError] = []
        unsure: List[LahnError] = []
        unscored: List[str] = []
        route_notes: List[str] = []
        length_verdict = {}
        for inst in an.instances:
            key = inst.key(surah, ayah)
            m = ms.measured.get(key, {})
            if not m:
                unscored.append(key)
                continue
            fs, vs = score_norms(inst, m, self.norms, self.mode, unit, self.route, self.loose_boundary)
            if "seconds" in vs:
                length_verdict[(inst.rule_id, inst.word)] = vs["seconds"]
                if vs["seconds"].loose and any(f.measure == "seconds" and f.reported for f in fs):
                    route_notes.append(
                        f"word {inst.word + 1}: where this sound ends is not clear in the recording (a long held "
                        "sound runs into the next one), so its length is listed as unsure")
            if "acoustic" not in self.detectors:
                continue
            for f in fs:
                if not f.reported:
                    continue
                rule = REGISTRY[inst.rule_id]
                sgs = [pos[i] for i in inst.phone_idx if i in pos]
                p0 = an.phones[inst.phone_idx[0]]
                e = LahnError(
                    f.lahn, inst.rule_id, rule.name_en, rule.name_ar, f.failure, surah, ayah, inst.word,
                    words[inst.word] if inst.word < len(words) else "", inst.char, p0.letter,
                    sgs[0].start if sgs else float("nan"), sgs[-1].end if sgs else float("nan"),
                    f.measure, f.value, f.ref_median, [f.ref_min, f.ref_max] if f.ref_min is not None else None,
                    f.n_ref, f.z, True, inst.variant_id, excursion=f.excursion,
                    p_reciters=f.p, group=f.group)
                if (self.route == "unknown" and inst.rule_id in QASR_RULES and f.measure == "seconds"
                        and f.failure.startswith("too_short")):
                    e.variant = "qasr_munfasil"
                    route_notes.append(
                        f"word {inst.word + 1}: the separated madd is short.  That is correct by the routes of Hafs "
                        "that shorten it (qasr al-munfasil, Tayyibah) and too short by the Shatibiyyah; the route "
                        "was not declared, so it is listed as unsure")
                (errors if f.status == "flag" else unsure).append(e)
        if self.phonemes is not None and "phonemes" in self.detectors and ms.parts:
            have = {(e.rule_id, e.word_index): e for e in errors + unsure}
            for part in ms.parts:
                if not (part.aligned and part.heard and part.judged[1] > part.judged[0]):
                    continue
                for f in self.phonemes.judge(self._part_view(an, part), part.heard, self.mode.name):
                    if not (part.judged[0] <= f.word < part.judged[1]) or f.lahn not in self.mode.report:
                        continue
                    e = have.get((f.rule_id, f.word))
                    if e is not None:
                        e.detector = "both"
                        e.heard, e.expected_ph = f.heard_ph, f.expected_ph
                        e.ph_failure, e.ph_len = f.failure, f.heard_len
                        continue
                    v = length_verdict.get((f.rule_id, f.word))
                    if f.heard_len is not None and v is not None and v.z is not None:
                        short = f.failure.startswith("too_short") or f.failure == "not_geminated"
                        if (short and v.z > -self.CONTRADICTED_Z) or (not short and v.z < self.CONTRADICTED_Z):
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
                        "phoneme_count" if f.heard_len is not None else "phonemes",
                        f.heard_len if f.heard_len is not None else float("nan"), None,
                        [min(f.permitted), max(f.permitted)] if f.permitted else None, 0, None, False, None,
                        detector="phonemes", heard=f.heard_ph, expected_ph=f.expected_ph,
                        ph_failure=f.failure, ph_len=f.heard_len)
                    if v is not None and f.failure not in ("too_long", "extra_nasal"):
                        # the sound was not heard as the rule makes it (too short, no nasal, another
                        # letter), at a length the acoustic path did not report: the confidence curve
                        # of "the phonemes detector reports it", at that length
                        e.confidence = self.norms.p_error(f.rule_id, "low", v.z, True)
                    unsure.append(e)
                    have[(f.rule_id, f.word)] = e
        if self.norms.kappa_both is not None:
            # Two detectors, one fault.  For the rules with teacher-labelled learner recordings, a
            # length shorter than every certified reciter's that the model also did not hear as the
            # rule makes it was a real error 95 to 99.7 % of the time (QDAT), so it needs a smaller
            # margin beyond the reciters than a length standing alone.
            for e in list(unsure):
                v = length_verdict.get((e.rule_id, e.word_index))
                if (e.detector == "both" and e.measure == "seconds" and LABELLED.get(e.rule_id) == "low"
                        and side_of(e.failure) == "low" and e.ph_failure not in ("too_long", "extra_nasal")
                        and v is not None and v.status == "unsure" and v.can_flag and v.z is not None
                        and v.z < -self.norms.z_flag and v.beyond >= self.norms.kappa_both
                        and not (self.route != "shatibiyyah" and e.rule_id in QASR_RULES)):
                    unsure.remove(e)
                    errors.append(e)
        for e in errors + unsure:
            e.start += ms.offset
            e.end += ms.offset
            if e.measure == "seconds":
                e.confidence = self.norms.p_error(e.rule_id, e.failure, e.z, e.detector == "both")
        notes = _consistency(an, ms.measured) if "khafi" in self.mode.report else []
        self._plain_noon(ms, errors, unsure)
        errors.sort(key=lambda e: (e.start, e.lahn))
        unsure.sort(key=lambda e: (e.start, e.lahn))
        return Report(surah, ayah, self.mode.name, an.utterance.text, ms.norm.unit, errors, unscored, notes,
                      unsure, "ok", list(ms.notes) + route_notes)

    def _plain_noon(self, ms: "Measurement", errors: List[LahnError], unsure: List[LahnError]) -> None:
        """An ikhfa read as a clear noon, by the model's own output, at the places that have a limit
        (phonemes.IKHFA_PLAIN_NOON_AT).  Where the plain-noon share over the nasal is above the
        place's limit, the ikhfa there is a flag: an unsure note about it becomes the flag, and
        where nothing was listed a finding is added.  Nothing else changes.  Called at the end of
        the norms path, when the times of ``errors`` and ``unsure`` already hold ``ms.offset``."""
        at = getattr(self.phonemes, "ikhfa_at", None)
        inv = getattr(self.aligner, "inv_vocab", None)
        rule = REGISTRY["noon_ikhfa"]
        lahn = rule.severity.get("no_nasal", "khafi")
        if (not at or inv is None or ms.emission is None or lahn not in self.mode.report
                or "phonemes" not in self.detectors):
            return
        from .phonemes import NASAL_CHAR
        pos = {sg.phone_index: sg for sg in ms.segs}
        words = ms.an.utterance.words
        shares = self.phonemes.ikhfa_posterior(ms.an, ms.segs, ms.emission, inv, ms.duration)
        for k, share in sorted(shares.items()):
            inst = ms.an.instances[k]
            limit = at.get((ms.surah, ms.ayah, inst.word))
            key = (inst.rule_id, inst.word)
            if limit is None or share <= limit or any((e.rule_id, e.word_index) == key for e in errors):
                continue
            e = next((e for e in unsure if (e.rule_id, e.word_index) == key), None)
            if e is not None:
                unsure.remove(e)
                if e.detector == "acoustic":
                    e.detector = "both"
            else:
                sg = pos[inst.phone_idx[0]]
                e = LahnError(lahn, inst.rule_id, rule.name_en, rule.name_ar, "no_nasal", ms.surah, ms.ayah, inst.word,
                              words[inst.word] if inst.word < len(words) else "", inst.char,
                              ms.an.phones[inst.phone_idx[0]].letter, sg.start + ms.offset, sg.end + ms.offset,
                              "plain_noon_share", float(share), None, [0.0, limit], 0, None, False, None,
                              detector="phonemes", heard="ن", expected_ph=NASAL_CHAR * 3)
            e.ph_failure, e.ph_group = "no_nasal", "phonemes:plain_noon_share"
            e.ph_excursion = float(np.log10(max(share, 1e-12) / limit))
            errors.append(e)

    def _mark_contradicted(self, an: Analysis, measured, errors: List[LahnError], surah: int, ayah: int):
        """A madd length that only the phonemes detector reports, at a madd whose calibrated
        duration was measured and judged acceptable, is contradicted: on certified reciters
        the CTC madd-letter count collapses on long held vowels (e.g. a 2.3 s munfasil heard
        as 2), while the duration measure does not.  Such a finding goes to its own abstain
        group, so it is reported as unsure and does not inflate the null of real findings."""
        for e in errors:
            if e.detector != "phonemes" or e.ph_len is None or not e.rule_id.startswith("madd_"):
                continue
            inst = next((i for i in an.instances if i.rule_id == e.rule_id and i.word == e.word_index), None)
            if inst is not None and "harakat" in measured.get(inst.key(surah, ayah), {}):
                e.ph_group = "phonemes:contradicted"

    def _verdict(self, e: LahnError) -> str:
        """flag | unsure.  A finding both detectors report is flagged if either is confident."""
        mode = self.mode.name
        verdicts = []
        if e.detector in ("acoustic", "both"):
            verdicts.append(self.abstain.decide(mode, rule_group(group_of("acoustic", e.measure), e.rule_id),
                                                e.excursion))
        if e.detector in ("phonemes", "both"):
            g = e.ph_group or group_of("phonemes", "phonemes", e.rule_id, e.ph_failure or e.failure)
            verdicts.append(self.abstain.decide(mode, rule_group(g, e.rule_id), e.ph_excursion))
        e.confidence = max(c for _, c in verdicts)
        return "flag" if any(v == "flag" for v, _ in verdicts) else "unsure"

    def _ph_excursion(self, f):
        """(excursion, abstain group) of a phonemes finding: relative distance of a heard count
        from the permitted range, log10 of the plain-noon share over its limit, or 1.0 for a
        heard / missing symbol."""
        if f.error_type == "posterior":
            lim = getattr(self.phonemes, "ikhfa_max", {}).get(self.mode.name) or 1e-5
            return float(np.log10(max(f.heard_len, 1e-12) / lim)), "phonemes:plain_noon_share"
        grp = group_of("phonemes", "phoneme_count" if f.heard_len is not None else "phonemes", f.rule_id, f.failure)
        if f.heard_len is None or not f.permitted:
            return 1.0, grp
        lo, hi = min(f.permitted), max(f.permitted)
        if f.heard_len < lo:
            return (lo - f.heard_len) / lo, grp
        if f.heard_len > hi:
            return (f.heard_len - hi) / hi, grp
        return 0.0, grp

    @staticmethod
    def _part_view(an: Analysis, part) -> Analysis:
        """The performed analysis with only one breath group's phones left in."""
        import copy
        phones = [copy.copy(p) for p in an.phones]
        lo, hi = part.offset, part.offset + len(part.local)
        for i, p in enumerate(phones):
            if not lo <= i < hi:
                p.deleted = True
                p.word = -1
        return Analysis(an.utterance, phones, an.instances)

    def _merge_phonemes(self, an: Analysis, segs: List[Segment], errors: List[LahnError],
                        surah: int, ayah: int, duration: float = 0.0, heard: Optional[str] = None,
                        emission=None, parts=None) -> List[LahnError]:
        em = getattr(self.aligner, "last_emission", None) if emission is None else emission
        inv = getattr(self.aligner, "inv_vocab", None)
        if heard is None:
            if em is None or inv is None:
                raise RuntimeError("the phonemes detector needs a CTC aligner with a vocabulary (--aligner muaalem)")
            heard = self.phonemes.heard(em, inv, getattr(self.aligner, "blank", 0))
        pos = {sg.phone_index: sg for sg in segs}
        words = an.utterance.words
        if parts:
            # every breath group is compared with its own expected script (waqf form at its end)
            found = []
            # (the whole group, so that its last word is expected in waqf form only where the
            # reader really stopped); findings count for the words whose last reading it holds
            for part in parts:
                if part.aligned and part.heard and part.judged[1] > part.judged[0]:
                    found += [f for f in self.phonemes.judge(self._part_view(an, part), part.heard, self.mode.name)
                              if part.judged[0] <= f.word < part.judged[1]]
        else:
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
                e.ph_failure, e.ph_len = f.failure, f.heard_len
                e.ph_excursion, e.ph_group = self._ph_excursion(f)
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
                detector="phonemes", heard=f.heard_ph, expected_ph=f.expected_ph,
                ph_failure=f.failure, ph_len=f.heard_len)
            e.ph_excursion, e.ph_group = self._ph_excursion(f)
            errors.append(e)
            have[(f.rule_id, f.word)] = e
        return errors


@dataclass
class Measurement:
    """Output of :meth:`Assessor.measure`: independent of the mode and the reference."""
    surah: int
    ayah: int
    an: Analysis
    segs: List[Segment]
    norm: object
    measured: Dict[str, Dict[str, float]]
    heard: Optional[str]
    span: object
    pauses: List[int]
    offset: float
    status: str
    notes: List[str]
    emission: Optional[np.ndarray] = None
    duration: float = 0.0
    parts: List[object] = field(default_factory=list)     # breath groups (reading.Part)


def build_reference(recordings, aligner, quran=None, reference: Optional[Reference] = None,
                    max_formant: float = 5000.0, sr: int = 16000) -> Reference:
    """recordings: iterable of (reciter_id, surah, ayah, wav_path).  Each recording goes through
    the same span check, crop and pause handling as a learner's (:meth:`Assessor.measure`)."""
    quran = quran or load_quran()
    ref = reference or Reference()
    helper = Assessor(aligner, ref, "teacher", quran, max_formant, abstain=None)
    for reciter, s, a, path in recordings:
        ms = helper.measure(path, s, a, sr)
        for key, m in ms.measured.items():
            ref.add(key, reciter, m)
    return ref
