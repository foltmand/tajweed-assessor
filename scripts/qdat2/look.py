"""After the test: recount the QDAT2 result apart from score.py, and describe the clips the module missed.

    python look.py RUN_DIR INDEX.json DATA OUT.json

RUN_DIR holds the records of run.py, INDEX.json comes from index.py and DATA is the unpacked dataset.
OUT.json gets counts and measures only: no clip id and no name.  Nothing here sets a line or changes
the module.  Every number in sections 1, 2, 3 and 6 of docs/GHUNNAH_QDAT2.md is printed by it.
"""
import collections, glob, json, re, sys
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score

RULE = "ghunnah_mushaddadah"
TAIL_SEC, TAIL_DB = 0.05, -10.0            # "stops in mid-sound": the last 50 ms within 10 dB of the clip's own level
CURVE = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20)


def findings(rec, mode, tier):
    words = {d["word"] for d in rec["doubled"]}
    return [e for e in rec["reports"][mode][tier] if e["rule"] == RULE and e["word"] in words]


def tier(rec, mode="teacher"):
    if rec["status"] != "ok":
        return "not followed"
    return "flag" if findings(rec, mode, "errors") else "unsure" if findings(rec, mode, "unsure") else "nothing"


def lowest(rec, key):
    v = [d[key] for d in rec.get("doubled") or [] if d.get(key) is not None]
    return min(v) if v else None


def quart(v):
    v = np.asarray(v, float)
    return dict(n=len(v), median=round(float(np.median(v)), 3), q1=round(float(np.percentile(v, 25)), 3), q3=round(float(np.percentile(v, 75)), 3))


def tail_level(path):
    """Level of the last 50 ms against the level of the whole clip, in dB."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n = int(TAIL_SEC * sr)
    return float(20 * np.log10((np.sqrt(np.mean(y[-n:] ** 2)) + 1e-9) / (np.sqrt(np.mean(y ** 2)) + 1e-9)))


def last_word_missing(rec):
    """Does a note of the module say that the last word of the ayah was not found in the recording?"""
    for note in rec["notes"]:
        m = re.match(r"not found in the recording: words ([\d, ]+)", note)
        if m and len(rec["words"]) in {int(x) for x in m.group(1).replace(" ", "").split(",") if x}:
            return True
    return False


def main(run_dir, index, data, out):
    R = [json.load(open(f)) for f in sorted(glob.glob(str(Path(run_dir) / "*.json")))]
    files = {(r["folder"], r["id"]): r["file"] for r in json.load(open(index))}
    for r in R:
        r["err"] = r["label"] == 0
        r["t"] = tier(r)
        r["z"], r["sec"] = (lowest(r, "z"), lowest(r, "seconds")) if r["status"] == "ok" else (None, None)
    err, ok = [r for r in R if r["err"]], [r for r in R if not r["err"]]
    res = dict(clips=len(R), errors=len(err), correct=len(ok))

    # 1. the recount, with another AUC routine than score.py's
    res["recount"] = {}
    for mode in ("teacher", "learner"):
        c = collections.Counter((tier(r, mode), r["err"]) for r in R)
        res["recount"][mode] = dict(flags=c["flag", True] + c["flag", False], flags_on_errors=c["flag", True], flags_on_correct=c["flag", False],
                                    found_with_unsure=c["flag", True] + c["unsure", True], noted_on_correct=c["flag", False] + c["unsure", False],
                                    not_followed=c["not followed", True] + c["not followed", False])
    zs = [r for r in R if r["z"] is not None]
    res["recount"]["auc_length"] = round(float(roc_auc_score([r["err"] for r in zs], [-r["z"] for r in zs])), 4)
    res["recount"]["auc_clips"] = len(zs)

    # 2. every clip by label and by what the module said
    cell = lambda r: r["t"] if r["t"] != "nothing" else "nothing, measured" if r["z"] is not None else "nothing, not measured"
    res["table"] = {("label 0" if e else "label 1"): dict(collections.Counter(cell(r) for r in R if r["err"] == e)) for e in (True, False)}

    # 3. the missed errors
    fine = [r for r in err if r["t"] == "nothing" and r["z"] is not None]
    res["nasal_seconds"] = dict(errors=quart([r["sec"] for r in err if r["sec"] is not None]), correct=quart([r["sec"] for r in ok if r["sec"] is not None]),
                                errors_judged_fine=quart([r["sec"] for r in fine]))
    for part in ("train", "test"):
        res["nasal_seconds"][f"errors, {part}"] = quart([r["sec"] for r in err if r["sec"] is not None and r["split"] == part])
    res["found_among_measured_errors"] = [sum(r["t"] in ("flag", "unsure") for r in err if r["z"] is not None), sum(r["z"] is not None for r in err)]
    per = collections.defaultdict(lambda: [0, 0])
    for r in err:
        per[r["person"]][0] += 1
        per[r["person"]][1] += r["t"] in ("flag", "unsure")
    share = np.array([b / a for a, b in per.values()])
    res["readers_with_errors"] = dict(n=len(share), median_share_found=round(float(np.median(share)), 3), under_half_found=int((share < 0.5).sum()))

    # 4. followed, and still nothing judged at the doubled noon
    nm = [r for r in R if r["status"] == "ok" and r["z"] is None]
    ms = [r for r in R if r["z"] is not None]
    lv = lambda S: np.array([tail_level(str(Path(data) / files[r["folder"], r["id"]])) for r in S])
    a, b = lv(nm), lv(ms)
    res["not_measured"] = dict(clips=len(nm), errors=sum(r["err"] for r in nm), last_word_reported_missing=sum(last_word_missing(r) for r in nm),
                               by_ayah=dict(collections.Counter(f"{r['surah']}:{r['ayah']}" for r in nm)),
                               stop_in_mid_sound=int((a > TAIL_DB).sum()), tail_db_median=round(float(np.median(a)), 1),
                               measured_clips=len(ms), measured_stop_in_mid_sound=int((b > TAIL_DB).sum()), measured_tail_db_median=round(float(np.median(b)), 1))

    # 5. the flags on clips labelled correct
    bad = [r for r in ok if r["t"] == "flag"]
    res["flags_on_correct"] = dict(clips=len(bad), readers=len({r["person"] for r in bad}), ayat=sorted({f"{r['surah']}:{r['ayah']}" for r in bad}),
                                   ages=sorted({r["age"] for r in bad}), gender_codes=sorted({r["gender"] for r in bad}),
                                   nasals=[[(d["word_text"], round(d["seconds"], 2)) for d in r["doubled"]] for r in bad],
                                   flagged_word=sorted({r["words"][e["word"]] for r in bad for e in findings(r, "teacher", "errors")}))
    for p in {r["person"] for r in bad}:
        mine = [r for r in R if r["person"] == p]
        res["flags_on_correct"]["reader"] = dict(clips=len(mine), errors=sum(r["err"] for r in mine),
                                                 correct_by_tier=dict(collections.Counter(r["t"] for r in mine if not r["err"])),
                                                 correct_by_ayah=dict(collections.Counter(f"{r['surah']}:{r['ayah']}" for r in mine if not r["err"])))

    # 6. the length alone as a curve; every clip is in the count, an unmeasured one is never found
    ze, zo = np.array([r["z"] for r in err if r["z"] is not None]), np.array([r["z"] for r in ok if r["z"] is not None])
    res["curve"] = []
    for cap in CURVE:
        best = None
        for t in np.unique(np.concatenate([ze, zo])):
            if (zo < t).sum() / len(ok) <= cap:
                best = t
            else:
                break
        tp, fp = int((ze < best).sum()), int((zo < best).sum())
        res["curve"].append(dict(correct_noted_at_most=cap, z_below=round(float(best), 2), errors_found=tp, correct_noted=fp,
                                 share_found=round(tp / len(err), 3), share_of_noted_that_are_errors=round(tp / (tp + fp), 3)))

    # 7. names that carry two gender codes or two age groups
    age = lambda r: "?" if not str(r["age"]).isdigit() else "under 13" if int(r["age"]) < 13 else "13 to 17" if int(r["age"]) < 18 else "18 and over"
    g, ag = collections.defaultdict(set), collections.defaultdict(set)
    for r in R:
        if r["gender"] in ("0", "1"):
            g[r["person"]].add(r["gender"])
        ag[r["person"]].add(age(r))
    res["readers"] = dict(n=len(ag), with_both_gender_codes=sum(len(v) > 1 for v in g.values()), with_two_age_groups=sum(len(v) > 1 for v in ag.values()),
                          clips_with_another_gender_code=sum(r["gender"] not in ("0", "1") for r in R))
    res["not_followed"] = dict(clips=sum(r["status"] != "ok" for r in R), errors=sum(r["status"] != "ok" for r in err))
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
