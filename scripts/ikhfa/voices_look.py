"""A look at the voice groups of part 3 that the rules did not name (docs/BLIND_SET_PART3_PROTOCOL.md,
amendment A2): is a large group one voice, or recordings that only share a microphone and a room?

Two things are compared with readers whose id is known: how far apart the recordings of a group lie
in the speaker model, and how steady the pitch is from one recording to the next.  Nothing here reads
a noon, changes a group or names a person, and the result file holds no recording and no reader id.

    python voices_look.py pitch AUDIO_ROOT LIST.json OUT.json [TOP CAP]
    python voices_look.py report VOICES.json EMB.npz PITCH.json KNOWN_EMB.npz KNOWN_PITCH.json OUT.json [LIST.json [FETCHED.json]]
    python voices_look.py shared EMB.npz FROZEN.json OUT.json [KEY.csv]

pitch    the median pitch of the first SECONDS seconds of each recording (Praat's autocorrelation
         method through Parselmouth, 60 to 500 Hz).  LIST.json as for voices.py.  With TOP and CAP only
         the TOP readers with the most recordings are read, at most CAP recordings of each, drawn with
         the seed: that is the sample of known readers.
report   the groups of VOICES.json (voices.py group) against the known readers of KNOWN_EMB.npz
         (voices.py embed) and KNOWN_PITCH.json.  LIST.json (part3_list.json) adds the places a group
         holds, FETCHED.json (part3_fetch.py) the stored formats inside a group.
shared   a set whose readers have ids (EMB.npz of voices.py embed), grouped at the frozen threshold: the
         voice groups that hold most of the sampled recordings of more than one reader id.  Such ids
         may be one person.  With KEY.csv (the private key of part 2) it adds how many places of that
         set those ids hold.  No id is written.
"""
import collections, json, sys
from pathlib import Path
import numpy as np

SECONDS = 20.0                 # as voices.py: the part of a recording the speaker model reads
SEED = 20261223
LARGEST = 10                   # the groups looked at
DRAWS = 1000                   # random draws of a group's size from the whole set
PCT = [5, 25, 50, 75, 95]


def rows_of(path):
    d = json.load(open(path, encoding="utf-8"))
    return d["recordings"] if isinstance(d, dict) else d


def pitch(audio_root, list_path, out, top=None, cap=None):
    import parselmouth
    from tajweed_assessor.acoustics import load_audio
    rows = rows_of(list_path)
    if top:
        by = collections.defaultdict(list)
        for r in rows:
            s = r.get("speaker") or ""
            if s and not s.endswith("unknown"):
                by[s].append(r)
        rng = np.random.default_rng(SEED)
        rows = []
        for s in sorted(by, key=lambda s: (-len(by[s]), s))[:int(top)]:
            pick = sorted(rng.choice(len(by[s]), min(int(cap), len(by[s])), replace=False).tolist())
            rows += [by[s][i] for i in pick]
    res = {}
    for n, r in enumerate(rows):
        y = load_audio(str(Path(audio_root) / r["file"]), 16000)[:int(SECONDS * 16000)]
        f = parselmouth.Sound(np.asarray(y, dtype=np.float64), 16000).to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        f = f.selected_array["frequency"]
        f = f[f > 0]
        res[r["file"]] = dict(reader=r.get("speaker") or "", median_hz=round(float(np.median(f)), 2) if len(f) else None, voiced_frames=int(len(f)))
        if n % 200 == 0:
            print(n, "of", len(rows), flush=True)
    json.dump(res, open(out, "w"), indent=0)
    print(json.dumps(dict(recordings=len(res), without_pitch=sum(1 for v in res.values() if v["median_hz"] is None))))


def semitones(hz):
    return 12 * np.log2(np.asarray(hz, dtype=float) / 100.0)


def spread(st):
    return dict(middle_half=round(float(np.subtract(*np.percentile(st, [75, 25]))), 2), middle_nine_tenths=round(float(np.subtract(*np.percentile(st, [95, 5]))), 2))


def pct(v):
    return [round(float(x), 2) for x in np.percentile(v, PCT)]


def report(voices_path, emb_path, pitch_path, known_emb, known_pitch, out, list_path=None, fetched_path=None):
    from scipy.spatial.distance import pdist, squareform
    voices = json.load(open(voices_path))
    groups = voices["groups"]
    d = np.load(emb_path, allow_pickle=False)
    rec = [str(r) for r in d["recording"]]
    keep = [i for i, r in enumerate(rec) if r in groups]
    rec = [rec[i] for i in keep]
    D = squareform(pdist(d["emb"][keep].astype(float), metric="cosine"))
    lab = np.array([groups[r] for r in rec])
    sizes = collections.Counter(lab.tolist())
    places = collections.Counter()
    if list_path:
        for r in rows_of(list_path):
            if r["file"] in groups:
                places[groups[r["file"]]] += len(r["expected"])
    fmt = {i["file"]: f"{i['sr']} Hz, {i['channels']} ch" for i in json.load(open(fetched_path))} if fetched_path else {}
    hz = {f: v["median_hz"] for f, v in json.load(open(pitch_path)).items() if v["median_hz"] and f in groups}
    whole = semitones(list(hz.values()))
    rng = np.random.default_rng(SEED)
    large = []
    for name, n in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:LARGEST]:
        i = np.where(lab == name)[0]
        o = np.where(lab != name)[0]
        st = semitones([hz[rec[j]] for j in i if rec[j] in hz])
        draws = [np.subtract(*np.percentile(rng.choice(whole, len(st), replace=False), [75, 25])) for _ in range(DRAWS)]
        g = dict(group=name, recordings=n, distance_between_its_recordings=pct(D[np.ix_(i, i)][np.triu_indices(len(i), 1)]),
                 distance_to_other_recordings=pct(D[np.ix_(i, o)].ravel()), pitch_spread_semitones=spread(st),
                 pitch_spread_of_random_draws_of_its_size_middle_half=[round(float(x), 2) for x in np.percentile(draws, [2.5, 97.5])])
        if places:
            g["places"] = places[name]
        if fmt:
            g["stored_formats"] = dict(sorted(collections.Counter(fmt[rec[j]] for j in i).items()))
        large.append(g)
    # readers whose id is known: the same two measures
    k = np.load(known_emb, allow_pickle=False)
    kr = np.array([str(x) for x in k["reader"]])
    ok = kr != ""
    KD = squareform(pdist(k["emb"][ok].astype(float), metric="cosine"))
    kr = kr[ok]
    iu = np.triu_indices(len(kr), 1)
    same = kr[iu[0]] == kr[iu[1]]
    by = collections.defaultdict(list)
    for f, v in json.load(open(known_pitch)).items():
        if v["median_hz"] and v["reader"]:
            by[v["reader"]].append(v["median_hz"])
    kp = [dict(recordings=len(v), **spread(semitones(v))) for _, v in sorted(by.items(), key=lambda kv: -len(kv[1]))]
    alone = [i for i, r in enumerate(rec) if sizes[groups[r]] == 1]
    res = dict(what="voice groups of part 3 against readers whose id is known; percentiles are " + ", ".join(map(str, PCT)),
               recordings=len(rec), at_frozen=voices["at_frozen"], at_the_check_thresholds=voices["at_the_check_thresholds"],
               groups_by_size=dict(sorted(collections.Counter(sizes.values()).items())),
               places=sum(places.values()) or None,
               all_recordings=dict(distance_between_any_two=pct(D[np.triu_indices(len(rec), 1)]), pitch_spread_semitones=spread(whole)),
               largest_groups=large,
               recordings_alone=dict(n=len(alone), distance_to_the_nearest_other_recording=pct([np.partition(D[i], 1)[1] for i in alone])),
               known_readers=dict(recordings=int(len(kr)), readers=len(set(kr.tolist())),
                                  distance_between_recordings_of_one_reader=pct(KD[iu][same]),
                                  distance_between_recordings_of_two_readers=pct(KD[iu][~same]),
                                  pitch_spread_semitones_by_reader=kp))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def shared(emb_path, frozen_path, out, key_path=None):
    import csv
    from scipy.cluster.hierarchy import fcluster, linkage
    d = np.load(emb_path, allow_pickle=False)
    r = np.array([str(x) for x in d["reader"]])
    ok = r != ""
    E, r = d["emb"][ok].astype(float), r[ok]
    frozen = json.load(open(frozen_path))
    lab = fcluster(linkage(E, method="average", metric="cosine"), frozen["threshold"], criterion="distance")
    sampled = collections.Counter(r.tolist())
    places, pages = collections.Counter(), collections.defaultdict(collections.Counter)
    if key_path:
        for k in csv.DictReader(open(key_path, encoding="utf-8")):
            if k["repeat"] != "True":
                places[k["speaker"]] += 1
                pages[k["page"]][k["speaker"]] += 1
    found = []
    for l in sorted(set(lab.tolist())):
        here = collections.Counter(r[lab == l].tolist())
        ids = [x for x, n in here.items() if 2 * n > sampled[x]]             # ids with most of their sampled recordings in this group
        if len(ids) > 1:
            g = dict(reader_ids=len(ids), their_recordings_sampled=sum(sampled[x] for x in ids), of_them_in_this_group=sum(here[x] for x in ids),
                     recordings_of_other_ids_in_this_group=sum(n for x, n in here.items() if x not in ids))
            if key_path:
                g["places_they_hold"] = sum(places[x] for x in ids)
                g["places_by_page"] = {p: sum(c[x] for x in ids) for p, c in sorted(pages.items())}
                g["their_rank_by_places"] = sorted(1 + sorted(places.values(), reverse=True).index(places[x]) for x in ids if places[x])
            found.append(g)
    found.sort(key=lambda g: -g["of_them_in_this_group"])
    res = dict(model=frozen["model"], threshold=frozen["threshold"], recordings=int(len(r)), reader_ids=len(sampled), voice_groups=len(set(lab.tolist())),
               groups_that_hold_most_of_more_than_one_reader_id=found)
    if key_path:
        res["places"] = sum(places.values())
        res["places_by_page"] = {p: sum(c.values()) for p, c in sorted(pages.items())}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "pitch":
        pitch(*a)
    elif cmd == "report":
        report(*a)
    elif cmd == "shared":
        shared(*a)
    else:
        sys.exit(__doc__)
