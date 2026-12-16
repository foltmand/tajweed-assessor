"""Shared loading for the held-clear-noon study: who is sealed, each clip's kind, saved features."""
import json, pickle
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
SPLIT = json.loads((HERE / "split.json").read_text())
KIND = SPLIT["kind"]                              # QDAT speaker -> kind heard in the annotated clip
BENCH = SPLIT["bench_clip"]                       # QDAT speaker -> annotated clip id
SEALED = {s for v in SPLIT["sealed"].values() for s in v}
DEV = {s for v in SPLIT["development"].values() for s in v}
CERT = set(SPLIT["sealed"]["certified_everyayah"] + SPLIT["sealed"]["certified_mp3quran"]
           + SPLIT["development"]["certified_everyayah"] + SPLIT["development"]["certified_mp3quran"])


def clips(feat, which="development", bench_only=True):
    """Rows (dict) for the clips of the development or the sealed speakers; never both unless asked.
    kind: held_clear | hidden | short_clear | certified;  annotated: the clip the second annotator heard."""
    assert which in ("development", "sealed", "all")
    feat = Path(feat)
    allowed = DEV if which == "development" else (SEALED if which == "sealed" else DEV | SEALED)
    rows = []
    for p in sorted((feat / "certified").glob("*.npz")):
        if p.stem in allowed:
            rows.append(dict(clip=p.stem, speaker=p.stem, kind="certified", annotated=True, path=p, female=False,
                             qdat_wrong=None))
    bench = set(BENCH.values())
    for p in sorted((feat / "qdat").glob("*.npz")):
        if bench_only and p.stem not in bench:
            continue
        d = np.load(p)
        sp = str(d["meta_original_id"]).split("_")[0]
        if sp not in allowed or sp not in KIND:
            continue
        rows.append(dict(clip=p.stem, speaker=sp, kind=KIND[sp], annotated=p.stem in bench, path=p,
                         female=str(d["meta_gender"]) == "0", qdat_wrong=str(d["meta_concealment"]) == "0"))
    return rows


def bounds(d):
    """v0, n0, n1, t1 within the saved word audio, from the module's alignment."""
    s = d["seg"].astype(float) - float(d["w0"])
    return s[1, 0], s[2, 0], s[2, 1], s[3, 1]


def ref_bounds(d):
    """Start and end, within the saved word audio, of the doubled noon of «إِنَّكَ» (nan if not found)."""
    r = d["ref_seg"].astype(float) - float(d["w0"])
    return float(r[0]), float(r[1])


def module_tiers(pkl):
    """clip -> the module's verdict on the ikhfa of «أَنتَ» (system B, teacher mode): flag | unsure | ok."""
    return {r["clip"]: r["tier"] for r in pickle.load(open(pkl, "rb")) if r["rule"] == "noon_ikhfa"}


def boot_ci(fn, groups, n=2000, seed=0):
    """Percentile 95% interval of fn(index array) over draws of whole groups (speakers)."""
    groups = np.asarray(groups)
    u = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in u}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(u, len(u), replace=True)
        v = fn(np.concatenate([idx[g] for g in pick]))
        if v is not None and np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
