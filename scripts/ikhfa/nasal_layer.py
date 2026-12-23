"""Layer means over the nasal of every placed hidden noon, for recordings that sites.py has read.

    python nasal_layer.py MODEL AUDIO_ROOT SITES_DIR OUT.npz [LAYER [PART OF]]
    python nasal_layer.py check MODEL AUDIO_FILE [LAYER]     the shortened encoder gives the same layer as the whole one

One encoder pass per recording, on the recording as it is (the times sites.py writes are the
recording's own).  The encoder is cut after LAYER (default 4): the layers above it change nothing
below them, and "check" shows that on a file.  For every site with a placed nasal: the mean of the
layer's frames whose centres fall in the nasal, exactly as tables.pool does for the held-noon study.

OUT.npz: recording, surah, ayah, word, next (the sound after the noon), n0, n1, share, speaker, dialect,
nasal [sites, 1024].  Recordings the model could not follow have no site and are left out.
"""
import glob, json, sys, time
from pathlib import Path
import numpy as np
import torch

from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.align.muaalem import muaalem_aligner
from tables import pool


def layer_fn(model_dir, layer, cut=True):
    m = muaalem_aligner(model_dir, cache_dir=None).emission_fn
    enc = m.enc
    if cut:
        enc.encoder.layers = torch.nn.ModuleList(list(enc.encoder.layers)[:layer])

    def run(y):
        inp = m.fe(y, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            o = enc(inp["input_features"], attention_mask=inp.get("attention_mask"), output_hidden_states=True)
        return o.hidden_states[layer][0].numpy()
    return run


def check(model_dir, audio, layer="4"):
    y = load_audio(audio, 16000)
    full = layer_fn(model_dir, int(layer), cut=False)(y)
    short = layer_fn(model_dir, int(layer), cut=True)(y)
    print("frames", full.shape, "| largest difference between the whole and the shortened encoder:", float(np.abs(full - short).max()))


def main(model_dir, root, sites_dir, out, layer="4", part="0", of="1"):
    layer, part, of = int(layer), int(part), int(of)
    torch.set_num_threads(max(1, 4 // of))
    run = layer_fn(model_dir, layer)
    files = sorted(glob.glob(str(Path(sites_dir) / "*.json")))[part::of]
    cols = {k: [] for k in ("file", "surah", "ayah", "word", "next", "n0", "n1", "share", "speaker", "dialect", "nasal")}
    t0 = time.time()
    for n, f in enumerate(files):
        r = json.load(open(f))
        sites = [s for s in r.get("sites") or [] if s.get("found")]
        if r.get("status") != "ok" or not sites:
            continue
        y = load_audio(str(Path(root) / r["file"]), 16000)
        h = run(y)
        shift = (len(y) / 16000) / h.shape[0]
        for s in sites:
            cols["file"].append(r["file"]); cols["surah"].append(r["surah"]); cols["ayah"].append(r["ayah"])
            cols["word"].append(s["word"]); cols["next"].append(s.get("next") or ""); cols["n0"].append(s["n0"]); cols["n1"].append(s["n1"])
            cols["share"].append(np.nan if s.get("share") is None else s["share"])
            cols["speaker"].append(str(r.get("speaker") or "")); cols["dialect"].append(str(r.get("dialect") or ""))
            cols["nasal"].append(pool(h, 0.0, shift, s["n0"], s["n1"]))
        if n % 50 == 0:
            print(n, "of", len(files), "%.0f s" % (time.time() - t0), flush=True)
    cols["nasal"] = np.stack(cols["nasal"]).astype(np.float32) if cols["nasal"] else np.zeros((0, 1024), np.float32)
    np.savez_compressed(out, **{("recording" if k == "file" else k): np.asarray(v) for k, v in cols.items()})    # "file" is savez's own argument
    print(len(cols["file"]), "places from", len(set(cols["file"])), "recordings ->", out, "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    check(*sys.argv[2:]) if sys.argv[1] == "check" else main(*sys.argv[1:])
