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
QALQALAH = set("قطبجد")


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
            if p.letter in QALQALAH and (nxt is None or nxt.kind != "V"):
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
        # attribute (sifat) heads, e.g. "ghonna": [PAD], nasalised, not nasalised
        self.sifat_heads = {}
        for k in sd:
            if k.startswith("level_to_lm_head.") and k.endswith(".weight") and ".phonemes." not in k:
                name = k.split(".")[1]
                lin = torch.nn.Linear(sd[k].shape[1], sd[k].shape[0])
                lin.load_state_dict({"weight": sd[k], "bias": sd[k[:-6] + "bias"]})
                self.sifat_heads[name] = lin.to(device).eval()
        self.sifat_vocab: Dict[str, Dict[str, int]] = {
            k: v for k, v in json.loads((d / "vocab.json").read_text()).items() if k != "phonemes"}
        self.fe = AutoFeatureExtractor.from_pretrained(str(d))
        self.vocab: Dict[str, int] = json.loads((d / "vocab.json").read_text())["phonemes"]
        self.device = device
        self.inv_vocab: Dict[int, str] = {i: c for c, i in self.vocab.items()}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, wav: np.ndarray) -> str:
        import hashlib
        return hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()

    def _save(self, f: Path, write) -> None:
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp{f.suffix}")
        write(tmp)
        os.replace(tmp, f)                  # atomic: parallel runs never read a half-written file

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        if self.cache_dir is None:
            return self._run(wav)[0]
        f = self.cache_dir / f"{self._key(wav)}.npy"
        if f.exists():
            return np.load(f)
        out, sif = self._run(wav)
        self._save(f, lambda t: np.save(t, out))
        self._save(f.with_suffix(".sifat.npz"), lambda t: np.savez(t, **sif))
        return out

    def sifat(self, wav: np.ndarray) -> Dict[str, np.ndarray]:
        """Log-posteriors of every attribute head (e.g. ``ghonna``), frames aligned with the phonemes."""
        if self.cache_dir is None:
            return self._run(wav)[1]
        f = self.cache_dir / f"{self._key(wav)}.sifat.npz"
        if f.exists():
            with np.load(f) as z:
                return {k: z[k] for k in z.files}
        out, sif = self._run(wav)
        g = self.cache_dir / f"{self._key(wav)}.npy"
        if not g.exists():
            self._save(g, lambda t: np.save(t, out))
        self._save(f, lambda t: np.savez(t, **sif))
        return sif

    def _run(self, wav: np.ndarray):
        import torch
        inp = self.fe(wav, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            h = self.enc(inp["input_features"], attention_mask=inp.get("attention_mask")).last_hidden_state
            ph = torch.log_softmax(self.head(h)[0], -1).cpu().numpy()
            sif = {k: torch.log_softmax(m(h)[0], -1).cpu().numpy() for k, m in self.sifat_heads.items()}
        return ph, sif

# duration -> harakat calibration for this aligner: harakat = a * (duration / short-vowel unit) ** b.
# Fitted with validation/calibrate.py on 8 EveryAyah reciters x 12 TUNING ayat (1:1-7, 2:1-5)
# only; the evaluation ayat (5:109, 112-114) and QDAT were not used.
HARAKAT_CALIBRATION = (1.2891, 0.5155)
# measurement noise on the same tuning ayat: mean over fixed-length madd types of the 90th
# (teacher) and 95th (learner) percentile of |measured - nominal| / nominal
HARAKAT_REL_TOL = {"teacher": 0.164, "learner": 0.196}


def muaalem_aligner(model: str = DEFAULT_MODEL, device: str = "cpu", refine: bool = True,
                    cache_dir: Optional[str] = None) -> CTCAligner:
    m = MuaalemCTC(model, device, cache_dir)
    pm = {k: [m.vocab[c] for c in v] for k, v in PHONE_MAP.items()}
    al = CTCAligner(m, pm, blank=0, frame_shift=None, expand=_expander(m.vocab), refine=refine)
    al.harakat_calibration = HARAKAT_CALIBRATION
    al.harakat_rel_tol = HARAKAT_REL_TOL
    al.inv_vocab = m.inv_vocab           # for the phoneme-mismatch detector (phonemes.py)
    al.model = m                         # attribute heads (m.sifat) for the ghunnah check
    return al
