"""CTC aligner backed by the Quran Muʿallim phoneme model (obadx/muaalem-model-v3_2).

The model is a w2v-BERT 2.0 encoder fine-tuned on Quran recitation with several
CTC heads; only the ``phonemes`` head is used here.  Its vocabulary is the
"Quran phonetic script" of the quran-transcript project: Arabic letters, the
three short vowels, madd written as the madd letter repeated once per harakah
(ا / ۦ / ۥ), gemination as a doubled letter, ں for the ikhfa nasal and ڇ for the
qalqalah release.  Licence: Quran Muaalem License v1 (Apache-2.0 plus
conditions, including an AI advisory notice shown to end users).

Only ``transformers`` and ``safetensors`` are needed (not the quran-muaalem
package), because the head is a plain linear layer over the encoder.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import CTCAligner
from ..text.phonemizer import Phone

DEFAULT_MODEL = "obadx/muaalem-model-v3_2"

# The Quran Muaalem License (QML) v1 requires this notice to be shown to end users of any
# application that uses the model.  Show it wherever results reach a user.
AI_ADVISORY_NOTICE = (
    "This Quranic Teacher is an artificial-intelligence model that may make mistakes. It is intended "
    "for assistance only and must not be relied upon. It is not a replacement for a proficient, "
    "authorized teacher, because the Quran is only received through oral transmission (mushafahah).\n"
    "هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن "
    "معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة."
)

# this module's phone symbols -> Quran phonetic script characters
PHONE_MAP: Dict[str, str] = {
    "ʔ": "ء", "b": "ب", "t": "ت", "θ": "ث", "ʒ": "ج", "ħ": "ح", "x": "خ", "d": "د", "ð": "ذ",
    "r": "ر", "z": "ز", "s": "س", "ʃ": "ش", "sˤ": "ص", "dˤ": "ض", "tˤ": "ط", "ðˤ": "ظ", "ʕ": "ع",
    "ɣ": "غ", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
    "j": "ي", "ŋ": "ں",
    "a": "َ", "i": "ِ", "u": "ُ", "e": "۪",
    "aː": "َا", "iː": "ِۦ", "uː": "ُۥ", "eː": "۪ـ",
}
MADD_CHAR = {"aː": "ا", "iː": "ۦ", "uː": "ۥ", "eː": "ـ"}
QALQALAH = {"q", "tˤ", "b", "ʒ", "d"}      # the sounds themselves (a tanween noon written on a
                                            # qalqalah letter is not one of them)


def _expander(vocab: Dict[str, int]):
    madd_ids = {k: vocab[c] for k, c in MADD_CHAR.items()}
    qalq = vocab["ڇ"]
    nasal_n = vocab["ں"]

    def expand(phones: Sequence[Phone], k: int, toks: List[int]) -> List[int]:
        p = phones[k]
        if p.sym in madd_ids:                       # vowel mark + madd letter x harakat
            n = int(round(p.harakat)) if p.harakat else 2
            return toks[:-1] + [madd_ids[p.sym]] * max(2, min(n, 6))
        if p.sym == "ŋ":                            # ikhfa / iqlab nasal, held ~2 harakat
            return [nasal_n] * 3
        if p.kind == "C":
            out = list(toks)
            if p.geminate:
                out = out * (4 if p.nasal else 2)   # shadda (+ ghunnah on noon/meem)
            nxt = next((q for q in phones[k + 1:] if not q.deleted), None)
            if p.sym in QALQALAH and (nxt is None or nxt.kind != "V"):
                out.append(qalq)
            return out
        return toks
    return expand


class MuaalemCTC:
    """``cache_dir``: optional folder of saved log-posteriors keyed by a hash of the audio, so
    repeated validation runs (and both detectors) need only one model pass per recording."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cpu", cache_dir: Optional[str] = None):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoFeatureExtractor, Wav2Vec2BertConfig, Wav2Vec2BertModel

        d = Path(model) if os.path.isdir(model) else Path(snapshot_download(model))
        cfg = json.loads((d / "config.json").read_text())
        c = Wav2Vec2BertConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type", "auto_map")})
        self.enc = Wav2Vec2BertModel(c)
        sd = load_file(str(d / "model.safetensors"))
        self.enc.load_state_dict({k[len("wav2vec2_bert."):]: v for k, v in sd.items()
                                  if k.startswith("wav2vec2_bert.")}, strict=False)
        w, b = sd["level_to_lm_head.phonemes.weight"], sd["level_to_lm_head.phonemes.bias"]
        self.head = torch.nn.Linear(w.shape[1], w.shape[0])
        self.head.load_state_dict({"weight": w, "bias": b})
        self.enc.to(device).eval(); self.head.to(device).eval()
        self.fe = AutoFeatureExtractor.from_pretrained(str(d))
        self.vocab: Dict[str, int] = json.loads((d / "vocab.json").read_text())["phonemes"]
        self.device = device
        self.inv_vocab: Dict[int, str] = {i: c for c, i in self.vocab.items()}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        import hashlib
        key = hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()
        if getattr(self, "_memo", (None,))[0] == key:      # re-alignment of the same audio (pauses)
            return self._memo[1]
        out = self._cached(wav, key)
        self._memo = (key, out)
        return out

    def _cached(self, wav: np.ndarray, key: str) -> np.ndarray:
        if self.cache_dir is None:
            return self._run(wav)
        f = self.cache_dir / f"{key}.npy"
        if f.exists():
            return np.load(f)
        out = self._run(wav)
        tmp = f.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, out)
        os.replace(tmp, f)                  # atomic: parallel runs never read a half-written file
        return out

    def _run(self, wav: np.ndarray) -> np.ndarray:
        import torch
        inp = self.fe(wav, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            h = self.enc(inp["input_features"], attention_mask=inp.get("attention_mask")).last_hidden_state
            return torch.log_softmax(self.head(h)[0], -1).cpu().numpy()


# duration -> harakat calibration for this aligner: harakat = a * (duration / short-vowel unit) ** b.
# Fitted with validation/calibrate.py on 8 EveryAyah reciters x 12 TUNING ayat (1:1-7, 2:1-5)
# only; the evaluation ayat (5:109, 112-114) and QDAT were not used.
HARAKAT_CALIBRATION = (1.2891, 0.5155)
# measurement noise on the same tuning ayat: mean over fixed-length madd types of the 90th
# (teacher) and 95th (learner) percentile of |measured - nominal| / nominal
HARAKAT_REL_TOL = {"teacher": 0.164, "learner": 0.196}


def _bundled(name: str):
    from importlib import resources
    try:
        return json.loads(resources.files("tajweed_assessor").joinpath(f"data/{name}").read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError):
        return None


def configure(al: CTCAligner, corrected: bool = True) -> CTCAligner:
    """Attach what was fitted for this aligner: the boundary correction (align/refine.py, fitted on
    hand-marked boundaries) and the pooled norms of certified reciters (norms.py), which were
    measured with that correction.  ``corrected=False`` leaves the aligner as in rounds 1-4."""
    al.harakat_calibration = HARAKAT_CALIBRATION
    al.harakat_rel_tol = HARAKAT_REL_TOL
    if corrected:
        from ..norms import Norms
        from .refine import params_from_json
        bp, nm = _bundled("muaalem_boundaries.json"), _bundled("muaalem_norms.json")
        if bp:
            al.boundary_params = params_from_json(bp)
        if bp and nm:
            al.norms = Norms.from_dict(nm)
    return al


def muaalem_aligner(model: str = DEFAULT_MODEL, device: str = "cpu", refine: bool = True,
                    cache_dir: Optional[str] = None, corrected: bool = True) -> CTCAligner:
    m = MuaalemCTC(model, device, cache_dir)
    pm = {k: [m.vocab[c] for c in v] for k, v in PHONE_MAP.items()}
    al = CTCAligner(m, pm, blank=0, frame_shift=None, expand=_expander(m.vocab), refine=refine)
    al.inv_vocab = m.inv_vocab           # for the phoneme-mismatch detector (phonemes.py)
    return configure(al, corrected)
