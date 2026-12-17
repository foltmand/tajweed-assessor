"""Draw the sealed third of the speakers for the held-clear-noon study (docs/IKHFA_HELD_NOON_PROTOCOL.md).

Reads only labels and names: the qdat_bench annotation (no audio), the list of EveryAyah reciters of
rounds 4-5 and the test-2 reciters of mp3quran.net.  Writes split.json next to this file.

    python seal.py QDAT_BENCH_PARQUET ROUND5_SPLIT_JSON TEST2_SELECTION_JSON
"""
import collections, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

SEED = 20261217
NOON, HIDDEN, TA, HAMZA, FATHA = chr(0x646), chr(0x6BA), chr(0x62A), chr(0x621), chr(0x64E)


def anta(transcript):
    words = transcript.split()
    if len(words) == 8:
        return words[5]
    for w in words:
        if w.startswith(HAMZA + FATHA) and w.endswith(TA + FATHA):
            return w
    return ""


def kind(transcript):
    w = anta(transcript)
    n, h = w.count(NOON), w.count(HIDDEN)
    return "hidden" if h else ("short_clear" if n == 1 else ("held_clear" if n >= 2 else "other"))


def draw(rng, names, frac=1 / 3):
    names = sorted(names)
    k = int(round(len(names) * frac))
    pick = set(rng.choice(len(names), size=k, replace=False).tolist())
    return [n for i, n in enumerate(names) if i in pick], [n for i, n in enumerate(names) if i not in pick]


def main(bench, r5, t2):
    pf = pq.ParquetFile(bench)
    rows = pf.read(columns=["id", "original_id", "phonetic_transcript", "noon_mokhfah_len"]).to_pylist()
    rng = np.random.default_rng(SEED)
    out = dict(seed=SEED, sealed={}, development={}, bench_clip={}, kind={})
    by = collections.defaultdict(list)
    for r in rows:
        sp = r["original_id"].split("_")[0]
        k = kind(r["phonetic_transcript"])
        by[k].append(sp)
        out["bench_clip"][sp] = r["id"]
        out["kind"][sp] = k
    for k in sorted(by):                      # fixed order: held_clear, hidden, (other), short_clear
        s, d = draw(rng, by[k])
        out["sealed"][k], out["development"][k] = s, d
    sp5 = json.load(open(r5))
    ea = [r for r in sp5["tuning"] + sp5["held_out"]]
    mq = [x["slug"] for x in json.load(open(t2))["test"]]
    for name, lst in (("certified_everyayah", ea), ("certified_mp3quran", mq)):
        s, d = draw(rng, lst)
        out["sealed"][name], out["development"][name] = s, d
    Path(__file__).with_name("split.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for g in ("sealed", "development"):
        print(g, {k: len(v) for k, v in out[g].items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
