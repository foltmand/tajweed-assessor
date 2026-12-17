"""QDAT lists some recordings more than once, under other clip ids and other speaker ids.

    python dupes.py QDAT_DIR            -> persons.json next to this file

Two checks, both mechanical (no look at any clip's content):
  1. identical audio: the same stored file bytes under several clip ids;
  2. the same recording stored again in another form: the loudness contours (20 ms steps) of two clips of
     about the same length agree almost exactly at some small shift (correlation above 0.98).
Speaker ids that share a recording are one *person*.  persons.json holds
  person                    speaker id -> person (the smallest speaker id of its group)
  same_audio                clip id -> the first clip id with that identical audio (only clips that have a twin)
  pairs                     the speaker pairs and how many recordings they share, by which check
  dropped_from_development  development speakers who share a recording with a sealed speaker
  contradicting_labels      identical audio that carries different QDAT ikhfa labels
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

HERE = Path(__file__).parent
STEP = 320                      # 20 ms at 16 kHz
MAX_LAG = 50                    # +- 1 s
MIN_CORR = 0.98


def contour(y):
    n = len(y) // STEP
    e = np.log10(1e-8 + (y[:n * STEP].reshape(n, STEP).astype(np.float64) ** 2).mean(1))
    return (e - e.mean()) / (e.std() + 1e-9)


def best_corr(a, b):
    """Highest correlation of two contours over shifts of up to MAX_LAG steps (overlap at least 80% of the shorter)."""
    best = -1.0
    need = int(0.8 * min(len(a), len(b)))
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
        n = min(len(x), len(y))
        if n < need:
            continue
        x, y = x[:n], y[:n]
        c = float(np.dot(x - x.mean(), y - y.mean()) / (n * x.std() * y.std() + 1e-9))
        best = max(best, c)
    return best


def main(root):
    from tajweed_assessor.validation import qdat as Q
    ids, speaker, label, digest, cont = [], {}, {}, {}, {}
    for f in sorted(Path(root).rglob("*.parquet")):
        for row in pq.read_table(f, columns=["id", "original_id", "audio", "concealment"]).to_pylist():
            i = row["id"]
            ids.append(i)
            speaker[i] = row["original_id"].split("_")[0]
            label[i] = row["concealment"]
            digest[i] = hashlib.sha1(row["audio"]["bytes"]).hexdigest()
            cont[i] = contour(Q.decode_audio(row["audio"])[0])
    by = collections.defaultdict(list)
    for i in ids:
        by[digest[i]].append(i)
    same = {i: v[0] for v in by.values() if len(v) > 1 for i in v}
    pairs = collections.Counter()
    for v in by.values():
        sp = sorted({speaker[i] for i in v})
        pairs.update(("identical", a, b) for k, a in enumerate(sp) for b in sp[k + 1:])
    # the same recording in another form: one clip per identical-audio group, similar length
    reps = sorted({same.get(i, i) for i in ids}, key=lambda i: len(cont[i]))
    near = []
    for k, a in enumerate(reps):
        for b in reps[k + 1:]:
            if len(cont[b]) - len(cont[a]) > MAX_LAG:
                break
            # cheap screen first: the plain cross-correlation of the two contours near zero shift
            x, y = cont[a], cont[b]
            full = np.correlate(y, x, mode="full") / min(len(x), len(y))
            mid = len(x) - 1
            if full[max(0, mid - MAX_LAG): mid + MAX_LAG + 1].max() < 0.8:
                continue
            c = best_corr(x, y)
            if c >= MIN_CORR:
                near.append((a, b, round(c, 4)))
    for a, b, _ in near:
        if speaker[a] != speaker[b]:
            pairs[("contour",) + tuple(sorted((speaker[a], speaker[b])))] += 1
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _, a, b in pairs:
        parent[find(a)] = find(b)
    groups = collections.defaultdict(set)
    for s in set(speaker.values()):
        groups[find(s)].add(s)
    num = lambda s: int(s[1:])
    person = {s: min(g, key=num) for g in groups.values() for s in g}
    sealed, dev = lib.SEALED_AS_DRAWN, lib.DEV_AS_DRAWN
    dropped = sorted({s for g in groups.values() if g & sealed for s in g & dev}, key=num)
    contra = [[(i, speaker[i], label[i]) for i in v] for v in by.values() if len({label[i] for i in v}) > 1]
    out = dict(person=dict(sorted(person.items(), key=lambda kv: num(kv[0]))), same_audio=same,
               pairs=[dict(check=c, a=a, b=b, shared=n) for (c, a, b), n in sorted(pairs.items())],
               near_pairs=[dict(a=a, b=b, speaker_a=speaker[a], speaker_b=speaker[b], corr=c) for a, b, c in near],
               dropped_from_development=dropped, contradicting_labels=contra,
               counts=dict(clips=len(ids), distinct_audio=len(by), clips_with_a_twin=len(same),
                           persons=len(set(person.values())), speaker_ids=len(person)))
    (HERE / "persons.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["counts"]), "| pairs:", out["pairs"], "| near:", len(near), "| dropped from development:", dropped)


if __name__ == "__main__":
    main(sys.argv[1])
