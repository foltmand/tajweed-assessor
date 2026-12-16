"""One model pass per recording: where the word «أَنتَ» of 5:109 is, and what the muaalem model holds there.

For every clip it saves, under OUT/<set>/<clip>.npz:
  seg        start and end (s, in the clip) of hamza, vowel, nasal, ta and the vowel after it,
             from the module's alignment (system B, as on branch claude/zero-false-flags)
  ref_seg    start and end of the doubled noon of «إِنَّكَ», the word before: the same reader's own
             clear noon with ghunnah;  all_segs, all_labels: every aligned sound of the clip
  share      the plain-noon share of the nasal (PhonemeDetector.ikhfa_posterior)
  hidden     float16 [frames, layers, 1024]: every encoder layer, frames from the doubled noon of «إِنَّكَ»
             to 0.4 s after the ta;  top: the model's last output (after its adapter, half the frame
             rate);  logp: the phoneme log-posteriors.  Each with <name>_t0 (time of its first saved
             frame) and <name>_shift (frame step)
  wav        the audio from 0.3 s before that doubled noon to 0.6 s after the word, 16 kHz, and its start w0
A clip the model cannot follow, or in which the word is not found, is written to OUT/<set>/failed.txt.

    python extract.py qdat   MODEL QDAT_DIR OUT [bench-only: QDAT_BENCH_PARQUET]
    python extract.py files  MODEL OUT SET name=path.wav ...      (certified readings of 5:109)
"""
import hashlib, io, sys
from pathlib import Path
import numpy as np
import torch

from tajweed_assessor.align.muaalem import muaalem_aligner
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector
from tajweed_assessor.validation import qdat as Q

PAD_H, PAD_W = 0.4, 0.6
STASH = {}


def key_of(wav):
    return hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()


def build(model_dir):
    torch.set_num_threads(4)
    al = muaalem_aligner(model_dir, cache_dir="/home/user/work/emission_cache")
    m = al.emission_fn

    def run(wav):
        inp = m.fe(wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            o = m.enc(inp["input_features"], attention_mask=inp.get("attention_mask"), output_hidden_states=True)
            lp = torch.log_softmax(m.head(o.last_hidden_state)[0], -1).numpy()
        STASH[key_of(wav)] = (lp, torch.stack([h[0] for h in o.hidden_states], 1).numpy().astype(np.float16),
                              o.last_hidden_state[0].numpy().astype(np.float16))
        return lp
    m._run = run
    return al, Assessor(al, abstain=None, phonemes=PhonemeDetector())


def word_record(ms, al, y, target_word, ref_word):
    if ms.status != "ok":
        return None, "not followed: " + "; ".join(ms.notes[:1])
    an = ms.an
    inst = [(k, i) for k, i in enumerate(an.instances) if i.rule_id == "noon_ikhfa" and i.word == target_word]
    order = sorted(ms.segs, key=lambda s: s.start)
    pos = {s.phone_index: j for j, s in enumerate(order)}
    if not inst or not inst[0][1].phone_idx or inst[0][1].phone_idx[0] not in pos:
        return None, "word not found"
    k, inst = inst[0]
    j = pos[inst.phone_idx[0]]
    ref = [i for i in an.instances if i.rule_id == "ghunnah_mushaddadah" and i.word == ref_word and i.phone_idx]
    rs = [order[pos[p]] for i in ref for p in i.phone_idx if p in pos]
    ref_seg = np.array([min(s.start for s in rs), max(s.end for s in rs)] if rs else [np.nan, np.nan], dtype=np.float32)
    if j < 2 or j + 2 >= len(order):
        return None, "word at the edge of the clip"
    five = order[j - 2:j + 3]
    seg = np.array([[s.start, s.end] for s in five], dtype=np.float32)
    labels = [s.label for s in five]
    dur = len(y) / 16000
    # the model's pass over the clip as it is (the module may keep a reading of a copy with silence
    # added at both ends; its times are those of the clip, so the clip's own pass is used here)
    if key_of(y) not in STASH:              # same audio as an earlier clip: its output came from the cache
        al.emission_fn._run(y)
    lp, hid, top = STASH[key_of(y)]
    share = PhonemeDetector().ikhfa_posterior(an, ms.segs, lp, al.inv_vocab, dur).get(k)
    start = float(ref_seg[0]) - 0.3 if rs and seg[0, 0] - ref_seg[0] < 3.0 else float(seg[0, 0]) - PAD_W
    rec = dict(seg=seg, labels=np.array(labels), ref_seg=ref_seg,
               all_segs=np.array([[s.start, s.end] for s in order], dtype=np.float32),
               all_labels=np.array([s.label for s in order]), share=np.float64(-1 if share is None else share), duration=dur,
               padded_reading=np.array(ms.emission.shape[0] != lp.shape[0]))
    for name, arr in (("hidden", hid), ("top", top), ("logp", lp.astype(np.float16))):
        shift = dur / arr.shape[0]          # the layers run at twice the frame rate of the model's output
        a = max(0, int(min(seg[1, 0] - PAD_H, start + 0.2) / shift))
        b = min(arr.shape[0], int(np.ceil((seg[3, 1] + PAD_H) / shift)))
        rec.update({name: arr[a:b], f"{name}_t0": a * shift, f"{name}_shift": shift})
    w0 = max(0.0, start)
    w1 = min(dur, float(seg[4, 1]) + PAD_W)
    rec.update(wav=y[int(w0 * 16000):int(w1 * 16000)].astype(np.float32), w0=w0)
    return rec, None


def save(out, name, rec, err, meta):
    out.mkdir(parents=True, exist_ok=True)
    if rec is None:
        with open(out / "failed.txt", "a") as f:
            f.write(f"{name}\t{err}\n")
        return
    np.savez_compressed(out / f"{name}.npz", **rec, **{f"meta_{k}": np.array(str(v)) for k, v in meta.items()})


def main():
    mode, model = sys.argv[1], sys.argv[2]
    al, asr = build(model)
    target = Q.targets(asr.quran)["concealment"][1]
    ref_word = Q.targets(asr.quran)["the_tight_noon"][1]
    if mode == "qdat":
        root, out = sys.argv[3], Path(sys.argv[4]) / "qdat"
        only = None
        if len(sys.argv) > 5:
            import pyarrow.parquet as pq
            only = set(pq.ParquetFile(sys.argv[5]).read(columns=["id"]).column("id").to_pylist())
        done = {p.stem for p in out.glob("*.npz")}
        if (out / "failed.txt").exists():
            done |= {l.split("\t")[0] for l in open(out / "failed.txt")}
        for n, row in enumerate(Q.iter_parquet(root)):
            if row["id"] in done or (only is not None and row["id"] not in only):
                continue
            y, _ = Q.decode_audio(row["audio"])
            STASH.clear()
            try:
                meta, ms = Q.measure_clip(row, asr)
                rec, err = word_record(ms, al, y, target, ref_word)
            except Exception as e:              # noqa: BLE001  (one bad clip must not stop the run)
                meta, rec, err = {k: v for k, v in row.items() if k != "audio"}, None, f"{type(e).__name__}: {e}"
            save(out, row["id"], rec, err, meta)
            print(n, row["id"], err or "ok", flush=True)
    else:
        from tajweed_assessor.acoustics import load_audio
        out = Path(sys.argv[3]) / sys.argv[4]
        for item in sys.argv[5:]:
            name, path = item.split("=", 1)
            if (out / f"{name}.npz").exists():
                continue
            STASH.clear()
            try:
                y = load_audio(path, 16000)
                ms = asr.measure(y, 5, 109, 16000)
                rec, err = word_record(ms, al, y, target, ref_word)
            except Exception as e:              # noqa: BLE001
                rec, err = None, f"{type(e).__name__}: {e}"
            save(out, name, rec, err, dict(name=name))
            print(name, err or "ok", flush=True)


if __name__ == "__main__":
    main()
