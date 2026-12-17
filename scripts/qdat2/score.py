"""Score the module's verdicts on the doubled noon against QDAT2's labels (rules: docs/GHUNNAH_QDAT2_PROTOCOL.md).

    python score.py RUN_DIR RESULTS.json [PER_CLIP.csv]

RUN_DIR holds the JSON files of run.py.  RESULTS.json gets counts and intervals only.  PER_CLIP.csv, if asked
for, has one line per clip (folder, id, label, reader number, verdicts): it carries QDAT2's labels and stays
out of the repository.  Intervals: 2,000 bootstrap draws of whole readers, seed 0, 2.5th to 97.5th percentile.
"""
import csv, glob, json, sys
from pathlib import Path

import numpy as np

RULE = "ghunnah_mushaddadah"
DRAWS, SEED = 2000, 0
# the lines set beforehand (protocol, section 5); QDAT's own values with the same code in brackets there
LINES = dict(flag_precision_min=0.95, flags_needed=20, found_with_unsure_min=0.80, noted_on_correct_max=0.10, auc_min=0.90)


def tier(rec, mode):
    """flag | unsure | ok for the doubled noon(s) of the clip, or "not followed"."""
    if rec.get("status") != "ok":
        return "not followed"
    words = {d["word"] for d in rec["doubled"]}
    hit = lambda lst: any(e["rule"] == RULE and e["word"] in words for e in lst)
    rep = rec["reports"][mode]
    return "flag" if hit(rep["errors"]) else "unsure" if hit(rep["unsure"]) else "ok"


def rows_of(run_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(run_dir) / "*.json"))):
        r = json.load(open(f))
        d = r.get("doubled") or []
        z = [x["z"] for x in d if x.get("z") is not None]
        sec = [x["seconds"] for x in d if x.get("seconds") is not None]
        found = {m: [e for lst in ("errors", "unsure") for e in r["reports"][m][lst] if e["rule"] == RULE]
                 for m in ("teacher", "learner")} if r.get("status") == "ok" else {"teacher": [], "learner": []}
        age = int(r["age"]) if str(r["age"]).isdigit() else None
        rows.append(dict(split=r["split"], folder=r["folder"], id=r["id"], verse=f"{r['surah']}:{r['ayah']}", person=r["person"],
                         err=int(r["label"] == 0), gender=r["gender"], age=age,
                         age_group="unknown" if age is None else "under 13" if age < 13 else "13 to 17" if age < 18 else "18 and over",
                         status=r.get("status"), teacher=tier(r, "teacher"), learner=tier(r, "learner"),
                         measured=int(bool(d) and all(x["measured"] for x in d)), word_found=int(bool(d) and all(x["found"] for x in d)),
                         z=min(z) if z else None, seconds=min(sec) if sec else None,
                         detector="+".join(sorted({e["detector"] for e in found["teacher"]})),
                         failure="+".join(sorted({e["failure"] for e in found["teacher"]}))))
    return rows


def auc(score, y):
    """Probability that an error clip has the higher score (ties count half)."""
    score, y = np.asarray(score, float), np.asarray(y, int)
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    s = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s)); r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stats(R, mode="teacher"):
    """The numbers of the protocol for a set of clips."""
    err = [r for r in R if r["err"]]
    ok = [r for r in R if not r["err"]]
    flags = [r for r in R if r[mode] == "flag"]
    noted = [r for r in R if r[mode] in ("flag", "unsure")]
    share = lambda a, b: None if not b else a / b
    zs = [r for r in R if r["z"] is not None]
    return dict(clips=len(R), errors=len(err), correct=len(ok), not_followed=sum(r[mode] == "not followed" for r in R),
                not_measured=sum(r[mode] != "not followed" and not r["measured"] for r in R),
                flags=len(flags), flags_on_errors=sum(r["err"] for r in flags), flags_on_correct=sum(not r["err"] for r in flags),
                flag_precision=share(sum(r["err"] for r in flags), len(flags)),
                flag_recall=share(sum(r[mode] == "flag" for r in err), len(err)),
                flag_rate_on_correct=share(sum(r[mode] == "flag" for r in ok), len(ok)),
                found_with_unsure=share(sum(r[mode] in ("flag", "unsure") for r in err), len(err)),
                noted_on_correct=share(sum(r[mode] in ("flag", "unsure") for r in ok), len(ok)),
                noted_precision=share(sum(r["err"] for r in noted), len(noted)),
                auc_length=auc([-r["z"] for r in zs], [r["err"] for r in zs]) if zs else None, auc_clips=len(zs))


INTERVALS = ("flag_precision", "flag_recall", "flag_rate_on_correct", "found_with_unsure", "noted_on_correct", "noted_precision", "auc_length")


def with_intervals(R, mode="teacher"):
    out = stats(R, mode)
    people = sorted({r["person"] for r in R})
    by = {p: [r for r in R if r["person"] == p] for p in people}
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in INTERVALS}
    for _ in range(DRAWS):
        S = [r for p in rng.choice(people, len(people)) for r in by[p]]
        st = stats(S, mode)
        for k in INTERVALS:
            if st[k] is not None:
                draws[k].append(st[k])
    out["readers"] = len(people)
    out["intervals"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= DRAWS // 2 else None
                        for k, v in draws.items()}
    return out


def line(name, s):
    f = lambda k: "   n/a" if s[k] is None else f"{s[k]:.3f}"
    ci = lambda k: "" if not s.get("intervals") or not s["intervals"].get(k) else f" ({s['intervals'][k][0]:.2f} to {s['intervals'][k][1]:.2f})"
    return (f"{name:22s} clips {s['clips']:5d} errors {s['errors']:5d} | flags {s['flags']:4d}: right {s['flags_on_errors']:4d}, on correct {s['flags_on_correct']:3d}, "
            f"precision {f('flag_precision')}{ci('flag_precision')}, find {f('flag_recall')}{ci('flag_recall')} | with unsure: find {f('found_with_unsure')}{ci('found_with_unsure')}, "
            f"on correct {f('noted_on_correct')}{ci('noted_on_correct')} | AUC of length {f('auc_length')}{ci('auc_length')} | not followed {s['not_followed']}, not measured {s['not_measured']}")


def main(run_dir, results, per_clip=None):
    R = rows_of(run_dir)
    res = dict(rule=RULE, clips=len(R), lines=LINES, teacher={}, learner={})
    for mode in ("teacher", "learner"):
        res[mode]["all"] = with_intervals(R, mode)
        for key in ("split", "verse", "gender", "age_group"):
            for val in sorted({r[key] for r in R}):
                res[mode][f"{key}={val}"] = with_intervals([r for r in R if r[key] == val], mode)
        print(f"--- {mode} mode")
        for name, s in res[mode].items():
            print(line(name, s))
    t = res["teacher"]["all"]
    res["what_found_it"] = {}
    for tr in ("flag", "unsure"):
        for e in (1, 0):
            sel = [r for r in R if r["teacher"] == tr and r["err"] == e]
            c = {}
            for r in sel:
                c[(r["detector"], r["failure"])] = c.get((r["detector"], r["failure"]), 0) + 1
            res["what_found_it"][f"{tr}, label {'0 (error)' if e else '1 (correct)'}"] = {f"{d} | {fl}": n for (d, fl), n in sorted(c.items(), key=lambda x: -x[1])}
    lo = lambda k: None if not t["intervals"].get(k) else t["intervals"][k][0]
    res["statements"] = {
        "the flags hold on new verses": None if t["flags"] < LINES["flags_needed"] else bool(t["flag_precision"] >= LINES["flag_precision_min"]),
        "the unsure notes keep the errors": bool(t["found_with_unsure"] is not None and t["found_with_unsure"] >= LINES["found_with_unsure_min"]),
        "the unsure notes spare correct readings": bool(t["noted_on_correct"] is not None and t["noted_on_correct"] <= LINES["noted_on_correct_max"]),
        "the measured length carries the label": bool(t["auc_length"] is not None and t["auc_length"] >= LINES["auc_min"]),
    }
    print("--- statements set beforehand (teacher mode, all clips):")
    for k, v in res["statements"].items():
        print(f"  {k}: {'not enough flags to say' if v is None else 'yes' if v else 'no'}")
    print("--- what found it (teacher mode):", json.dumps(res["what_found_it"], ensure_ascii=False, indent=1))
    Path(results).write_text(json.dumps(res, indent=1))
    if per_clip:
        with open(per_clip, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(R[0].keys()))
            w.writeheader(); w.writerows(R)
    print("wrote", results, per_clip or "")


if __name__ == "__main__":
    main(*sys.argv[1:4])
