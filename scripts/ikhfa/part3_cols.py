"""Read the columns that are not audio from the dataset's parquet shards with range requests, keeping
each row's shard and position.  With a third argument, also the file name stored beside each audio
(the leaf audio.path; no audio bytes are read).

    python part3_cols.py REVISION OUT.json [NAMES.json]
"""
import json, sys
import fsspec, pyarrow.parquet as pq
rev, out = sys.argv[1], sys.argv[2]
names_out = sys.argv[3] if len(sys.argv) > 3 else None
base = f"https://huggingface.co/datasets/greentechapps/user_recited_verses_full/resolve/{rev}/data/train-%05d-of-00008.parquet"
cols = ["text", "sura", "ayah", "duration", "cer_nemo", "cer_wav", "completeness"]
rows, shards, names = [], [], []
for k in range(8):
    with fsspec.open(base % k, "rb", headers={"User-Agent": "dataset-survey/1.0"}, block_size=1 << 20).open() as f:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        t = pf.read(columns=cols).to_pylist()
        groups = [md.row_group(g).num_rows for g in range(md.num_row_groups)]
        shards.append(dict(shard=k, rows=md.num_rows, row_groups=groups, bytes=f.size, schema=str(pf.schema_arrow)[:400]))
        for i, r in enumerate(t):
            rows.append(dict(r, shard=k, row=i))
        if names_out:
            for i, r in enumerate(pf.read(columns=["audio.path"]).to_pylist()):
                names.append(dict(shard=k, row=i, path=(r.get("audio") or {}).get("path")))
        print(k, md.num_rows, "rows in", md.num_row_groups, "row groups,", f.size, "bytes", flush=True)
json.dump(dict(revision=rev, shards=shards, rows=rows), open(out, "w"), ensure_ascii=False)
if names_out:
    json.dump(names, open(names_out, "w"), ensure_ascii=False)
print(len(rows), "rows")
