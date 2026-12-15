"""Forced alignment of audio to the expected (surface) phone sequence.

Two back-ends share one output type, :class:`Segment`:

* :class:`CTCAligner` -- any CTC acoustic model (e.g. a wav2vec2/w2v-BERT model
  fine-tuned on Quran recitation).  Alignment uses Viterbi forced alignment
  (``torchaudio.functional.forced_align``) and also yields a goodness-of-
  pronunciation score per phone, used to detect letter/vowel substitution.
* :class:`MFAAligner` -- Montreal Forced Aligner.  Writes the corpus and a
  pronunciation dictionary in this module's phone set, runs ``mfa align`` and
  reads the TextGrids back.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..text.phonemizer import Phone


@dataclass
class Segment:
    phone_index: int        # index into Analysis.phones (surface phones only are aligned)
    label: str
    start: float            # seconds
    end: float
    gop: Optional[float] = None   # log P(expected) - max log P(competitor), per frame mean
    # the same margin at the frame where the expected token is strongest.  CTC posteriors are
    # peaky (one frame per token, blanks around it), so the mean over a segment mostly measures
    # the blank frames; the peak says whether the model ever heard the expected sound there.
    peak: Optional[float] = None
    # (earliest, latest) time of this segment's start / end when that boundary was placed inside
    # a long stretch in which the model wrote nothing (see CTCAligner.align); None otherwise.
    # A length that is only wrong for some boundary in that stretch is not a confident error.
    loose_start: Optional[Tuple[float, float]] = None
    loose_end: Optional[Tuple[float, float]] = None

    @property
    def dur(self) -> float:
        return self.end - self.start


class AlignmentError(RuntimeError):
    """The audio cannot be aligned to the expected text (e.g. clipped or far too short)."""


def surface_indices(phones: Sequence[Phone]) -> List[int]:
    return [i for i, p in enumerate(phones) if not p.deleted]


# Surface symbol used for alignment (geminates and nasal marks fold into the base phone)
def align_symbol(p: Phone) -> str:
    s = p.sym
    if s == "ŋ":
        return "ŋ"
    return s


def _voiced_until(wav: np.ndarray, sr: int, t0: float, t1: float, floor_db: float = -35.0,
                  min_sil: float = 0.06, hop: float = 0.01) -> float:
    """End of the voiced stretch starting at t0 (stops at >= min_sil of audio floor_db below the peak)."""
    peak = float(np.max(np.abs(wav))) + 1e-9
    n, h = int(0.02 * sr), int(hop * sr)
    t, sil = t0, 0.0
    while t < t1:
        i = int(t * sr)
        fr = wav[i:i + n]
        if len(fr) == 0:
            break
        db = 20 * np.log10(np.sqrt(np.mean(fr.astype(np.float64) ** 2)) / peak + 1e-12)
        if db < floor_db:
            sil += hop
            if sil >= min_sil:
                return max(t0, t - sil + hop)
        else:
            sil = 0.0
        t += hop
    return t1


def spectral_change_point(wav: np.ndarray, sr: int, t0: float, t1: float, win: float = 0.06,
                          hop: float = 0.01, n_mels: int = 40) -> float:
    """Time in (t0, t1) where the mean log-mel spectrum of the window before differs most from the one after."""
    import librosa
    pad = win
    a, b = max(0, int((t0 - pad) * sr)), min(len(wav), int((t1 + pad) * sr))
    x = wav[a:b].astype(np.float32)
    h = int(hop * sr)
    if len(x) < 4 * h:
        return t1
    S = np.log(librosa.feature.melspectrogram(y=x, sr=sr, n_fft=int(0.025 * sr), hop_length=h,
                                              n_mels=n_mels, fmax=min(8000, sr // 2)) + 1e-8).T
    w = max(2, int(round(win / hop)))
    times = a / sr + np.arange(len(S)) * hop
    best, best_t = -1.0, t1
    for i in range(w, len(S) - w):
        t = times[i]
        if t <= t0 + hop or t >= t1 - hop:
            continue
        d = float(np.linalg.norm(S[i - w:i].mean(0) - S[i:i + w].mean(0)))
        if d > best:
            best, best_t = d, t
    return best_t


# ------------------------------------------------------------------- CTC
class CTCAligner:
    """Forced alignment with a CTC model.

    ``emission_fn(waveform_16k: np.ndarray) -> np.ndarray[T, V]`` returns
    log-posteriors.  ``phone_map`` maps each phone symbol of this module to one
    or more token ids of the model (a list maps one phone to a token sequence,
    e.g. a long vowel written as two tokens).  ``frame_shift`` is seconds per
    emission frame (20 ms for wav2vec2-style models).
    """

    def __init__(self, emission_fn: Callable[[np.ndarray], np.ndarray], phone_map: Dict[str, List[int]],
                 blank: int = 0, frame_shift: Optional[float] = 0.02,
                 expand: Optional[Callable[[Sequence[Phone], int, List[int]], List[int]]] = None,
                 refine: bool = False, refine_win: float = 0.06, boundary_params: Optional[Dict] = None):
        self.emission_fn = emission_fn
        self.refine = refine            # move late CTC boundaries to the spectral change point
        self.refine_win = refine_win
        # refine.py: per class pair, how every boundary is moved to the acoustic landmark
        # (None: boundaries stay on the model's frame grid)
        self.boundary_params = boundary_params
        self.expand = expand      # optional: (phones, k, tokens) -> tokens, e.g. madd as repeated tokens
        self.phone_map = phone_map
        self.blank = blank
        self.frame_shift = frame_shift

    def emit(self, wav: np.ndarray) -> np.ndarray:
        """Log-posteriors of the whole recording (kept in ``last_emission``)."""
        em = np.asarray(self.emission_fn(wav), dtype=np.float32)
        self.last_emission = em          # reused by the phoneme-mismatch detector
        return em

    def align(self, wav: np.ndarray, sr: int, phones: Sequence[Phone],
              emission: Optional[np.ndarray] = None) -> List[Segment]:
        """``emission``: log-posteriors for exactly this stretch of audio (a slice of the whole
        recording's), so a breath group can be aligned on its own without a second model pass."""
        import torch
        import torchaudio.functional as F

        if sr != 16000:
            raise ValueError("resample to 16 kHz first")
        idx = surface_indices(phones)
        if not idx:
            return []
        em = self.emit(wav) if emission is None else np.asarray(emission, dtype=np.float32)

        def targets(expand):
            tokens: List[int] = []
            owner: List[int] = []
            for k in idx:
                sym = align_symbol(phones[k])
                if sym not in self.phone_map:
                    raise KeyError(f"phone {sym!r} missing from the CTC phone map")
                toks = list(self.phone_map[sym])
                if expand is not None:
                    toks = expand(phones, k, toks)
                for t in toks:
                    tokens.append(t)
                    owner.append(k)
            return tokens, owner

        def fits(tokens):
            repeats = sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)
            return len(tokens) + repeats <= em.shape[0]

        tokens, owner = targets(self.expand)
        if self.expand is not None and not fits(tokens):
            tokens, owner = targets(None)        # very fast or clipped audio: minimal targets
        if not fits(tokens):
            raise AlignmentError(f"audio too short for the text ({em.shape[0]} frames, {len(tokens)} tokens)")
        shift = self.frame_shift or (len(wav) / sr / em.shape[0])
        emission = torch.from_numpy(em).unsqueeze(0)
        targets = torch.tensor([tokens], dtype=torch.int32)
        labels, scores = F.forced_align(emission, targets, blank=self.blank)
        labels = labels[0].numpy()
        spans = F.merge_tokens(torch.from_numpy(labels), torch.from_numpy(scores[0].exp().numpy()),
                               blank=self.blank)
        if len(spans) != len(tokens):
            raise RuntimeError("alignment lost tokens (repeated identical tokens need a blank between)")
        segs: Dict[int, Segment] = {}
        for span, k, t in zip(spans, owner, tokens):
            st, en = span.start * shift, span.end * shift
            frames = em[span.start:span.end]
            comp = np.delete(frames, [t, self.blank], axis=1).max(axis=1)
            gop = float(np.mean(frames[:, t] - comp))
            peak = float(np.max(frames[:, t] - comp))
            if k in segs:
                s = segs[k]
                s.end = en
                s.gop = min(s.gop, gop) if s.gop is not None else gop
                s.peak = min(s.peak, peak) if s.peak is not None else peak
            else:
                segs[k] = Segment(k, phones[k].sym, st, en, gop, peak)
        # extend each segment to the start of the next (CTC spikes are narrow)
        out = [segs[k] for k in idx]
        wrote = np.flatnonzero(em.argmax(-1) != self.blank)     # frames where the model itself wrote a letter
        for a, b in zip(out, out[1:]):
            gap = b.start - a.end
            marks = (a.end, b.start)                            # last mark of a, first mark of b
            if 0 < gap < 0.25:
                a.end = b.start
                if self.refine:
                    # b's mark was forced onto a frame where the model wrote nothing (it did not
                    # hear b as written): b really starts somewhere before the next letter the
                    # model did write.  If the voice holds until then, the boundary is loose.
                    k = int(np.searchsorted(wrote, int(round(marks[1] / shift))))
                    nxt = wrote[k] * shift if k < len(wrote) else None
                    if nxt is not None and nxt > marks[1] + 0.5 * shift and nxt - marks[0] >= 0.25 \
                            and _voiced_until(wav, sr, marks[0], nxt) >= nxt - 0.02:
                        a.loose_end = b.loose_start = (marks[0], nxt)
            elif gap > 0:
                # CTC models emit blanks through a held sound (a long madd or ghunnah):
                # extend through the voiced part of the gap, stop at the first silence
                v_end = _voiced_until(wav, sr, a.end, b.start)
                if self.refine and v_end >= b.start - 0.02:
                    # voiced all the way: the next phone's spike comes late (e.g. a final
                    # nasal), so put the boundary at the largest spectral change instead.
                    # On a very long vowel the model writes its madd letters within the first
                    # second and nothing after, so this stretch can be a second or two long and
                    # its largest change need not be the boundary: the stretch is kept with both
                    # segments, and a length flag has to hold wherever in it the boundary is.
                    stretch = (a.end, b.start)
                    cut = spectral_change_point(wav, sr, a.end, b.start, win=self.refine_win)
                    a.end = b.start = cut
                    a.loose_end = b.loose_start = stretch
                else:
                    a.end = v_end
        if out:
            # the last sound runs on until the silence (CTC marks only where it starts)
            last = out[-1]
            last.end = max(last.end, _voiced_until(wav, sr, last.end, len(wav) / sr))
        self.raw_bounds = [(s.start, s.end) for s in out]     # before the landmark correction
        if out and self.boundary_params is not None:
            from .refine import change_curve, logmel, phone_class, reclaim_tails, refine_segments
            ps = [phones[s.phone_index] for s in out]
            L = logmel(wav, sr)
            moved = reclaim_tails(wav, sr, out, [p.kind for p in ps], [p.sym for p in ps],
                                  [bool(p.geminate or p.sym == "ŋ" or (p.nasal and p.harakat)) for p in ps], L)
            self.reclaimed = moved
            refine_segments(wav, sr, out, [phone_class(p.sym, p.kind) for p in ps], self.boundary_params,
                            curve=change_curve(wav, sr, L), acoustic=moved)
        return out

    @classmethod
    def from_pretrained(cls, model_id: str, phone_map_path: os.PathLike, device: str = "cpu"):
        """Load a Hugging Face CTC model (needs ``transformers``).

        ``phone_map_path`` is a JSON file mapping this module's phone symbols to
        strings of the model's vocabulary, e.g. ``{"aː": "اا", "ŋ": "ں"}``.
        """
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForCTC.from_pretrained(model_id).to(device).eval()
        vocab = proc.tokenizer.get_vocab()
        raw = json.loads(Path(phone_map_path).read_text(encoding="utf-8"))
        pm = {k: [vocab[c] for c in (v if isinstance(v, list) else list(v))] for k, v in raw.items()}

        def emit(wav):
            inp = proc(wav, sampling_rate=16000, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inp).logits[0]
            return torch.log_softmax(logits, -1).cpu().numpy()

        blank = proc.tokenizer.pad_token_id or 0
        return cls(emit, pm, blank=blank, frame_shift=0.02)


# ------------------------------------------------------------------- MFA
MFA_PHONE = {"ʔ": "Q", "θ": "TH", "ʒ": "J", "ħ": "H", "x": "X", "ð": "DH", "ʃ": "SH", "sˤ": "S",
             "dˤ": "D", "tˤ": "T", "ðˤ": "Z", "ʕ": "E", "ɣ": "G", "ŋ": "NG", "aː": "AA", "iː": "II",
             "uː": "UU", "eː": "EE"}


def mfa_symbol(p: Phone) -> str:
    s = MFA_PHONE.get(p.sym, p.sym)
    return s + ("_G" if p.geminate else "") + ("_N" if p.nasal and p.kind == "V" else "")


def parse_textgrid(path: os.PathLike, tier: str = "phones") -> List[tuple]:
    """Minimal TextGrid reader returning (start, end, label) for one tier."""
    txt = Path(path).read_text(encoding="utf-8")
    m = re.search(r'name = "%s"(.*?)(?:item \[\d+\]:|\Z)' % re.escape(tier), txt, re.S)
    if not m:
        raise ValueError(f"tier {tier!r} not in {path}")
    out = []
    for x0, x1, lab in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', m.group(1)):
        out.append((float(x0), float(x1), lab))
    return out


class MFAAligner:
    """Run Montreal Forced Aligner with an acoustic model trained on this phone set.

    Train once with ``mfa train corpus_dir dict.txt model.zip`` on reciter audio
    whose dictionary comes from :meth:`write_corpus`; then align learners.
    """

    def __init__(self, acoustic_model: str, mfa_bin: str = "mfa"):
        self.acoustic_model = acoustic_model
        self.mfa_bin = mfa_bin

    @staticmethod
    def write_corpus(items, out_dir: os.PathLike) -> Path:
        """items: iterable of (utt_id, wav_path, phones).  Each utt is one 'word'
        whose pronunciation is its full phone string, so MFA aligns phones exactly."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        lex = {}
        for uid, wav, phones in items:
            shutil.copy(wav, out / f"{uid}{Path(wav).suffix}")
            (out / f"{uid}.lab").write_text(uid, encoding="utf-8")
            lex[uid] = " ".join(mfa_symbol(p) for p in phones if not p.deleted)
        d = out / "dictionary.txt"
        d.write_text("".join(f"{k}\t{v}\n" for k, v in lex.items()), encoding="utf-8")
        return d

    def align(self, wav_path: os.PathLike, phones: Sequence[Phone]) -> List[Segment]:
        if shutil.which(self.mfa_bin) is None:
            raise RuntimeError("Montreal Forced Aligner (mfa) is not installed")
        idx = surface_indices(phones)
        with tempfile.TemporaryDirectory() as td:
            corpus, outd = Path(td) / "c", Path(td) / "o"
            d = self.write_corpus([("utt", wav_path, phones)], corpus)
            subprocess.run([self.mfa_bin, "align", "--clean", "--single_speaker", str(corpus), str(d),
                            self.acoustic_model, str(outd)], check=True, capture_output=True)
            rows = [r for r in parse_textgrid(outd / "utt.TextGrid") if r[2] not in ("", "sil", "sp")]
        if len(rows) != len(idx):
            raise RuntimeError(f"MFA returned {len(rows)} phones, expected {len(idx)}")
        return [Segment(k, phones[k].sym, a, b) for k, (a, b, _) in zip(idx, rows)]


def segments_from_textgrid(path: os.PathLike, phones: Sequence[Phone], tier: str = "phones") -> List[Segment]:
    """Use a hand-corrected TextGrid as the alignment (for gold-standard checks)."""
    idx = surface_indices(phones)
    rows = [r for r in parse_textgrid(path, tier) if r[2] not in ("", "sil", "sp")]
    if len(rows) != len(idx):
        raise ValueError(f"{path}: {len(rows)} labelled intervals, expected {len(idx)}")
    return [Segment(k, phones[k].sym, a, b) for k, (a, b, _) in zip(idx, rows)]
