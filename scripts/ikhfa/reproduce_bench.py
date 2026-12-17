"""Step 1: reproduce the muaalem authors' ikhfa result on qdat_bench (159 clips).

The model, the greedy CTC decoding and the rule that reads the label off the transcript are the
authors' own (github.com/obadx/qdat_bench: extract_muaalem_transcripts.py and
src/qdat_bench/eval_results.py::extract_noon_mokhfah_len): a run of ں anywhere in the predicted
phonemes is "complete" when 3 or longer, "partial" when shorter, and no ں at all is "noon".
Published (arXiv 2509.00094, table 15): noon recall 0.4681 precision 1.0, complete recall 0.9844
precision 0.5676, macro F1 0.4526, accuracy 0.6730.

    python reproduce_bench.py MODEL_DIR QDAT_BENCH_PARQUET OUT_JSON
"""
import io, json, re, sys
import numpy as np, soundfile as sf, torch, librosa
import pyarrow.parquet as pq
from transformers import AutoFeatureExtractor
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC

NOON_MOKHFAH = "ں"


def label_of(transcript: str) -> int:
    m = re.search(f"({NOON_MOKHFAH}{{1,8}})", re.sub(r"\s+", "", transcript))
    return 0 if not m else (1 if len(m.group(1)) < 3 else 2)


def greedy(ids, blank=0):
    out, prev = [], blank
    for c in ids:
        if c == blank:
            prev = blank; continue
        if c != prev:
            out.append(c)
        prev = c
    return out


def prf(gold, pred, k):
    tp = sum(g == k and p == k for g, p in zip(gold, pred))
    fp = sum(g != k and p == k for g, p in zip(gold, pred))
    fn = sum(g == k and p != k for g, p in zip(gold, pred))
    r = tp / (tp + fn) if tp + fn else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    return r, p, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def main(model_dir, parquet, out):
    torch.set_num_threads(4)
    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(model_dir).eval()
    fe = AutoFeatureExtractor.from_pretrained(model_dir)
    vocab = json.load(open(f"{model_dir}/vocab.json"))["phonemes"]
    inv = {i: c for c, i in vocab.items()}
    rows = pq.read_table(parquet).to_pylist()
    res = []
    for n, r in enumerate(rows):
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        inp = fe([y], sampling_rate=16000, padding="longest", return_tensors="pt")
        with torch.no_grad():
            o = model(**inp)
        logits = o[0]["phonemes"] if isinstance(o, (tuple, list)) else getattr(o, "logits", o)["phonemes"]
        pred = "".join(inv[i] for i in greedy(logits[0].argmax(-1).tolist()))
        res.append(dict(id=r["id"], original_id=r["original_id"], gender=r["gender"],
                        gold=r["noon_mokhfah_len"], gold_from_transcript=label_of(r["phonetic_transcript"]),
                        pred=label_of(pred), pred_transcript=pred, gold_transcript=r["phonetic_transcript"]))
        if n % 20 == 0:
            print(n, pred, flush=True)
    gold, pred = [x["gold"] for x in res], [x["pred"] for x in res]
    names = {0: "noon", 1: "partial", 2: "complete"}
    summ = {}
    for k in names:
        r_, p_, f_, tp, fp, fn = prf(gold, pred, k)
        summ[names[k]] = dict(recall=r_, precision=p_, f1=f_, tp=tp, fp=fp, fn=fn)
        print(f"{names[k]:9s} recall {r_:.4f} precision {p_:.4f} f1 {f_:.4f}  tp {tp} fp {fp} fn {fn}")
    summ["macro_f1"] = float(np.mean([summ[n]["f1"] for n in names.values()]))
    summ["accuracy"] = float(np.mean([g == p for g, p in zip(gold, pred)]))
    print("macro F1 %.4f  accuracy %.4f" % (summ["macro_f1"], summ["accuracy"]))
    print("gold column equals the rule applied to the gold transcript:",
          sum(x["gold"] == x["gold_from_transcript"] for x in res), "of", len(res))
    json.dump(dict(summary=summ, clips=res), open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
