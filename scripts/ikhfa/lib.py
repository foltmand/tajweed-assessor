"""Shared loading for the held-clear-noon study: who is sealed, each clip's kind, saved features."""
import json, pickle
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
SPLIT = json.loads((HERE / "split.json").read_text())
KIND = SPLIT["kind"]                              # QDAT speaker -> kind heard in the annotated clip
BENCH = SPLIT["bench_clip"]                       # QDAT speaker -> annotated clip id
SEALED_AS_DRAWN = {s for v in SPLIT["sealed"].values() for s in v}
DEV_AS_DRAWN = {s for v in SPLIT["development"].values() for s in v}
# QDAT lists some people under two speaker ids, with the same recordings (dupes.py).  Speaker ids that
# share a recording are one person; identical audio is used once; a development speaker who shares a
# recording with a sealed speaker is dropped from development.  The sealed list stays as drawn.
_P = json.loads((HERE / "persons.json").read_text()) if (HERE / "persons.json").exists() else {}
PERSON = _P.get("person", {})
SAME_AUDIO = _P.get("same_audio", {})
DROPPED = set(_P.get("dropped_from_development", []))
SEALED = SEALED_AS_DRAWN
DEV = DEV_AS_DRAWN - DROPPED
CERT = set(SPLIT["sealed"]["certified_everyayah"] + SPLIT["sealed"]["certified_mp3quran"]
           + SPLIT["development"]["certified_everyayah"] + SPLIT["development"]["certified_mp3quran"])


def clips(feat, which="development", bench_only=True):
    """Rows (dict) for the clips of the development or the sealed speakers; never both unless asked.
    kind: held_clear | hidden | short_clear | certified;  annotated: the clip the second annotator heard.
    person: the speaker, or the first of the speaker ids that share recordings with it.  Identical audio
    comes once (the annotated clip if there is one).  A clip that was not annotated carries its person's
    kind only where all annotated clips of that person agree on the kind; otherwise it is left out."""
    assert which in ("development", "sealed", "all", "everyone")
    feat = Path(feat)
    everyone = which == "everyone"          # the teachers' set: every annotated clip as it is, twins included
    allowed = DEV if which == "development" else (SEALED if which == "sealed" else
                                                  DEV_AS_DRAWN | SEALED_AS_DRAWN if everyone else DEV | SEALED)
    rows = []
    for p in sorted((feat / "certified").glob("*.npz")):
        if p.stem in allowed:
            rows.append(dict(clip=p.stem, speaker=p.stem, person=p.stem, kind="certified", annotated=True, path=p,
                             female=False, qdat_wrong=None))
    bench = set(BENCH.values())
    kinds_of = {}                                   # person -> kinds heard in its annotated clips
    for sp, k in KIND.items():
        kinds_of.setdefault(PERSON.get(sp, sp), set()).add(k)
    seen = {}                                       # identical audio -> index of the row that holds it
    for p in sorted((feat / "qdat").glob("*.npz")):
        if bench_only and p.stem not in bench:
            continue
        d = np.load(p)
        sp = str(d["meta_original_id"]).split("_")[0]
        if sp not in allowed or sp not in KIND:
            continue
        person, annotated = PERSON.get(sp, sp), p.stem in bench
        if not annotated and len(kinds_of[person]) > 1:
            continue
        row = dict(clip=p.stem, speaker=sp, person=person, kind=KIND[sp], annotated=annotated, path=p,
                   female=str(d["meta_gender"]) == "0", qdat_wrong=str(d["meta_concealment"]) == "0")
        twin = None if everyone else SAME_AUDIO.get(p.stem)
        if twin is not None and twin in seen:
            if annotated and not rows[seen[twin]]["annotated"]:
                rows[seen[twin]] = row
            continue
        if twin is not None:
            seen[twin] = len(rows)
        rows.append(row)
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
