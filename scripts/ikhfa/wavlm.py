"""WavLM-large layer outputs over the saved word audio: FEAT/<set>/<clip>.npz -> OUT/<set>/<clip>.npy
(float16 [frames, 25 layers, 1024], 20 ms step from the start of the saved audio).

    python wavlm.py WAVLM_DIR FEAT OUT [bench-only: QDAT_BENCH_PARQUET]
"""
import sys
from pathlib import Path
import os
import numpy as np, torch
from transformers import WavLMModel

wdir, feat, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
only = None
if len(sys.argv) > 4:
    import pyarrow.parquet as pq
    only = set(pq.ParquetFile(sys.argv[4]).read(columns=["id"]).column("id").to_pylist())
torch.set_num_threads(int(os.environ.get("WAVLM_THREADS", "2")))
model = WavLMModel.from_pretrained(wdir).eval()
for sub in ("certified", "qdat"):
    (out / sub).mkdir(parents=True, exist_ok=True)
    for p in sorted((feat / sub).glob("*.npz")):
        dst = out / sub / f"{p.stem}.npy"
        if dst.exists() or (sub == "qdat" and only is not None and p.stem not in only):
            continue
        w = np.load(p)["wav"].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-7)                 # as the model's feature extractor does
        with torch.no_grad():
            o = model(torch.from_numpy(w)[None], output_hidden_states=True)
        np.save(dst, torch.stack([h[0] for h in o.hidden_states], 1).numpy().astype(np.float16))
