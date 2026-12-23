"""How many different voices a set of recordings holds, estimated with a speaker-verification model
(docs/BLIND_SET_PART3_PROTOCOL.md, section 7).  A voice group is a number, never a person's name.

    python voices.py embed LIST.json AUDIO_ROOT OUT.npz [THREADS [capped]]
    python voices.py embed-qdat QDAT_DIR OUT.npz [THREADS]
    python voices.py fit FROZEN.json NAME=EMB.npz NAME=EMB.npz ...
    python voices.py group FROZEN.json EMB.npz OUT.json [FETCHED.json]

embed       one embedding per recording, from its first SECONDS seconds.  LIST.json is a list of
            {"file": ..., "speaker": ...} or {"recordings": [the same]}; a speaker that is missing or ends
            in "unknown" is no reader id.  With the word "capped", only the recordings that `fit` can use
            are read: at most CAP of each reader with an id, drawn with the seed.
embed-qdat  the same for QDAT's parquet files: the reader is the person of persons.json (QDAT lists
            8 people under two or three speaker ids), and audio that is stored twice is used once.
fit         the one threshold, set on recordings whose reader is known, and its check on readers it was
            not set on.  Writes FROZEN.json, which is pushed before `group` is run on a new set.
group       the voice groups of a set without reader ids.  Writes none if the check did not pass.
            With FETCHED.json (part3_fetch.py), a recording with the same samples as an earlier one
            is left out.
"""
import collections, hashlib, io, json, sys
from pathlib import Path
import numpy as np

MODEL, REVISION = "microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
SECONDS = 20.0
SEED = 20261223
CAP = 8                                    # recordings a reader, at most, when the threshold is set
GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]
MIN_ARI, COUNT_WITHIN = 0.8, 0.2           # the check passes at this agreement and this error of the count


def embedder(threads):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
    torch.set_num_threads(int(threads))
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=REVISION)
    model = WavLMForXVector.from_pretrained(MODEL, revision=REVISION).eval()

    def one(y):
        y = np.asarray(y, dtype=np.float32)[:int(SECONDS * 16000)]
        x = fe([y], sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            e = model(**x).embeddings[0].numpy().astype(np.float64)
        return e / max(1e-12, float(np.linalg.norm(e)))
    return one


def save(out, recordings, readers, emb):
    np.savez(out, recording=np.array(recordings), reader=np.array(readers), emb=np.array(emb, dtype=np.float32),
             model=MODEL, revision=REVISION, seconds=SECONDS)


def embed(lst, root, out, threads="4", capped=""):
    from tajweed_assessor.acoustics import load_audio
    assert capped in ("", "capped"), capped
    items = json.load(open(lst, encoding="utf-8"))
    items = items["recordings"] if isinstance(items, dict) else items
    if capped:
        ids = [str(o.get("speaker") or "") for o in items]
        items = [items[i] for i in sample(["" if r.lower().endswith("unknown") else r for r in ids], np.random.default_rng(SEED))]
    one = embedder(threads)
    recordings, readers, emb = [], [], []
    for n, o in enumerate(items):
        sp = str(o.get("speaker") or "")
        recordings.append(o["file"]); readers.append("" if sp.lower().endswith("unknown") else sp)
        emb.append(one(load_audio(str(Path(root) / o["file"]), 16000)))
        if (n + 1) % 100 == 0:
            print(n + 1, "of", len(items), flush=True)
    save(out, recordings, readers, emb)
    print(len(recordings), "recordings,", len({r for r in readers if r}), "readers with an id")


def embed_qdat(qdat, out, threads="4"):
    import soundfile as sf
    from tajweed_assessor.validation import qdat as Q
    person = json.loads((Path(__file__).parent / "persons.json").read_text())["person"]
    one = embedder(threads)
    recordings, readers, emb, seen, twice = [], [], [], set(), 0
    for row in Q.iter_parquet(qdat):
        raw, _ = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16", always_2d=True)
        h = hashlib.sha1(np.ascontiguousarray(raw).tobytes()).hexdigest()
        if h in seen:
            twice += 1; continue
        seen.add(h)
        sp = row["original_id"].split("_")[0]
        recordings.append(row["id"]); readers.append(person.get(sp, sp))
        emb.append(one(Q.decode_audio(row["audio"])[0]))
        if len(emb) % 100 == 0:
            print(len(emb), flush=True)
    save(out, recordings, readers, emb)
    print(len(recordings), "recordings,", len(set(readers)), "people;", twice, "left out as audio stored twice")


def tree(emb):
    from scipy.cluster.hierarchy import linkage
    return linkage(np.asarray(emb, dtype=np.float64), method="average", metric="cosine") if len(emb) > 1 else None


def cut(z, n, t):
    from scipy.cluster.hierarchy import fcluster
    return np.ones(n, dtype=int) if z is None else fcluster(z, t, criterion="distance")


def sample(readers, rng):
    """Indices of at most CAP recordings of each reader with an id, readers in sorted order."""
    by = collections.defaultdict(list)
    for i, r in enumerate(readers):
        if r:
            by[r].append(i)
    keep = []
    for r in sorted(by):
        idx = by[r]
        keep += sorted(rng.choice(idx, CAP, replace=False).tolist()) if len(idx) > CAP else idx
    return keep


def fit(frozen, *sets):
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(SEED)
    data = {}
    for spec in sets:
        name, path = spec.split("=", 1)
        d = np.load(path, allow_pickle=False)
        assert str(d["model"]) == MODEL and str(d["revision"]) == REVISION and float(d["seconds"]) == SECONDS, name
        readers = [str(r) for r in d["reader"]]
        keep = sample(readers, rng)
        r = [readers[i] for i in keep]
        ids = sorted(set(r))
        half = {x: k % 2 for k, x in enumerate(rng.permutation(ids).tolist())}          # reader -> half 0 or 1
        data[name] = dict(emb=d["emb"][keep], reader=r, half=np.array([half[x] for x in r]), recordings=len(readers),
                          with_id=sum(1 for x in readers if x))

    def curves(which):
        """For each dataset, the agreement and the number of groups at every threshold, on one half or on all."""
        out = {}
        for name, s in data.items():
            m = np.ones(len(s["reader"]), dtype=bool) if which is None else s["half"] == which
            r = [x for x, k in zip(s["reader"], m) if k]
            z = tree(s["emb"][m])
            labs = [cut(z, len(r), t) for t in GRID]
            out[name] = dict(ari=np.array([adjusted_rand_score(r, lab) for lab in labs]), groups=np.array([len(set(lab)) for lab in labs]),
                             readers=len(set(r)), recordings=len(r))
        return out

    def best(c):
        return int(np.argmax(np.mean([v["ari"] for v in c.values()], axis=0)))

    def at(c, k):
        found, true = int(sum(v["groups"][k] for v in c.values())), int(sum(v["readers"] for v in c.values()))
        return dict(threshold=GRID[k], agreement=round(float(np.mean([v["ari"][k] for v in c.values()])), 4),
                    by_set={n: dict(agreement=round(float(v["ari"][k]), 4), groups=int(v["groups"][k]), readers=v["readers"],
                                    recordings=v["recordings"]) for n, v in c.items()},
                    groups=found, readers=true, count_error=round(found / true - 1, 4))

    whole, halves = curves(None), [curves(0), curves(1)]
    k_all, k_half = best(whole), [best(halves[0]), best(halves[1])]
    check = [dict(set_on=f"half {a + 1}", used_on=f"half {b + 1}", **at(halves[b], k_half[a])) for a, b in ((0, 1), (1, 0))]
    passes = all(c["agreement"] >= MIN_ARI and abs(c["count_error"]) <= COUNT_WITHIN for c in check)
    out = dict(model=MODEL, revision=REVISION, seconds=SECONDS, linkage="average", distance="cosine", seed=SEED, cap=CAP,
               sets={n: dict(recordings=s["recordings"], with_reader_id=s["with_id"], used=len(s["reader"]), readers=len(set(s["reader"])))
                     for n, s in data.items()},
               threshold=GRID[k_all], on_all_readers=at(whole, k_all), check=check,
               lines=dict(agreement_at_least=MIN_ARI, count_within=COUNT_WITHIN), passes=bool(passes),
               thresholds_of_the_check=[GRID[k] for k in k_half])
    Path(frozen).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


def group(frozen, emb, out, fetched=None):
    fz = json.loads(Path(frozen).read_text())
    d = np.load(emb, allow_pickle=False)
    assert str(d["model"]) == fz["model"] and str(d["revision"]) == fz["revision"] and float(d["seconds"]) == fz["seconds"]
    recordings = [str(r) for r in d["recording"]]
    keep = list(range(len(recordings)))
    if fetched:
        seen, keep = set(), []
        h = {i["file"]: i["sha1_samples"] for i in json.load(open(fetched))}
        for i, r in enumerate(recordings):
            if h[r] not in seen:
                seen.add(h[r]); keep.append(i)
    recordings = [recordings[i] for i in keep]
    res = dict(frozen=fz["threshold"], check_passed=fz["passes"], recordings=len(recordings), left_out_as_identical=len(d["recording"]) - len(keep))
    if not fz["passes"]:
        res.update(groups=None, note="the check on readers with ids did not pass: no voice groups are written")
    else:
        z = tree(d["emb"][keep])

        def summary(t):
            lab = cut(z, len(recordings), t)
            sizes = sorted(collections.Counter(lab.tolist()).values(), reverse=True)
            return lab, dict(threshold=t, groups=len(sizes), largest=sizes[:10], recordings_alone=sum(1 for s in sizes if s == 1),
                             recordings_in_groups_of_10_or_more=sum(s for s in sizes if s >= 10),
                             half_of_the_recordings_come_from=next(k + 1 for k in range(len(sizes)) if sum(sizes[:k + 1]) * 2 >= len(recordings)))
        lab, s = summary(fz["threshold"])
        order = [g for g, _ in sorted(collections.Counter(lab.tolist()).items(), key=lambda kv: (-kv[1], min(i for i, x in enumerate(lab) if x == kv[0])))]
        name = {g: f"v{k + 1:03d}" for k, g in enumerate(order)}
        res.update(at_frozen=s, at_the_check_thresholds=[summary(t)[1] for t in fz["thresholds_of_the_check"]],
                   groups={r: name[g] for r, g in zip(recordings, lab.tolist())})
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1))


if __name__ == "__main__":
    {"embed": embed, "embed-qdat": embed_qdat, "fit": fit, "group": group}[sys.argv[1]](*sys.argv[2:])
