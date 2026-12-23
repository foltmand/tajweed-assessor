"""The audio of the selected rows of greentechapps/user_recited_verses_full, shard by shard: a shard is
downloaded into SHARDS, the audio of its selected rows is written to AUDIO exactly as stored, and the
shard is deleted.  Resumable.  At the end INFO.json (default AUDIO/../fetched.json) says for each file
its size, sample rate, length and two hashes: of the stored bytes and of the decoded samples, by which
identical audio is found.

    python -I part3_fetch.py LIST.json SHARDS AUDIO [INFO.json]

The downloaded files are data from outside: SHARDS and AUDIO hold nothing else, and this script is
run from another directory.
"""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, soundfile as sf

lst, shards_dir, audio_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
info_file = Path(sys.argv[4]) if len(sys.argv) > 4 else audio_dir.parent / "fetched.json"
d = json.load(open(lst, encoding="utf-8"))
rev, recs = d["revision"], d["recordings"]
shards_dir.mkdir(parents=True, exist_ok=True); audio_dir.mkdir(parents=True, exist_ok=True)
url = f"https://huggingface.co/datasets/greentechapps/user_recited_verses_full/resolve/{rev}/data/train-%05d-of-00008.parquet"

for k in sorted({r["shard"] for r in recs}):
    want = {r["row"]: r for r in recs if r["shard"] == k}
    if all((audio_dir / r["file"]).exists() for r in want.values()):
        print("shard", k, "already done", flush=True); continue
    f = shards_dir / f"train-{k:05d}-of-00008.parquet"
    # a transfer that is cut off is taken up again where it stopped (-C -), up to 8 times
    subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "8", "--retry-delay", "5", "--retry-all-errors", "-C", "-",
                    "-A", "dataset-survey/1.0", "-o", str(f), url % k], check=True)
    pf = pq.ParquetFile(f)
    row0, n = 0, 0
    for g in range(pf.metadata.num_row_groups):
        rows_here = pf.metadata.row_group(g).num_rows
        if any(row0 <= i < row0 + rows_here for i in want):
            t = pf.read_row_group(g, columns=["audio", "sura", "ayah", "duration"])
            for i in sorted(i for i in want if row0 <= i < row0 + rows_here):
                row, r = t.slice(i - row0, 1).to_pylist()[0], want[i]
                assert (row["sura"], row["ayah"]) == (r["surah"], r["ayah"]) and abs(row["duration"] - r["duration"]) < 0.002, (k, i)
                (audio_dir / r["file"]).write_bytes(row["audio"]["bytes"])
                n += 1
            del t
        row0 += rows_here
    assert n == len(want), (k, n, len(want))
    f.unlink()
    print("shard", k, ":", n, "recordings written", flush=True)

info = []
for r in recs:
    b = (audio_dir / r["file"]).read_bytes()
    y, sr = sf.read(str(audio_dir / r["file"]), dtype="int16", always_2d=True)
    info.append(dict(file=r["file"], bytes=len(b), sha1_bytes=hashlib.sha1(b).hexdigest(), sr=sr, channels=y.shape[1], samples=y.shape[0],
                     seconds=round(y.shape[0] / sr, 3), sha1_samples=hashlib.sha1(np.ascontiguousarray(y).tobytes()).hexdigest()))
info_file.write_text(json.dumps(info, indent=0), encoding="utf-8")
same = len(info) - len({i["sha1_samples"] for i in info})
print(len(info), "recordings, %.2f hours," % (sum(i["seconds"] for i in info) / 3600), same, "with the same samples as an earlier one")
