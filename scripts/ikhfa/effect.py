"""What the plain-noon share rule changes on every QDAT clip.  Written AFTER the tests: descriptive,
nothing is set from it.

    python effect.py QDAT_DIR QDAT_RUN.csv CERTIFIED_RUN.csv OUT.json

QDAT_RUN.csv and CERTIFIED_RUN.csv are module_run.py outputs: every QDAT clip in teacher mode, and
every certified reading held in teacher and in learner mode.  "before" is the package with the rule
switched off, "after" the rule applied, "same" whether the package as shipped gives the same report.

QDAT's ikhfa label is the error here.  Intervals: 2,000 bootstrap draws over people (speaker ids
that share recordings are one person).  Counts are given over all clips, as the earlier reports
count them, and over different recordings only (QDAT stores 102 recordings two or three times).
Also counted, from the list of all flags with the rule on: flags on QDAT's three labelled rules
against QDAT's label for each.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import lib


LABELS = {"madd_munfasil": "separate_tide", "ghunnah_mushaddadah": "the_tight_noon", "noon_ikhfa": "concealment"}


def qdat_meta(root):
    import pyarrow.parquet as pq
    out = {}
    for f in sorted(Path(root).rglob("*.parquet")):
        for r in pq.read_table(f, columns=["id", "original_id"] + list(LABELS.values())).to_pylist():
            out[r["id"]] = (r["original_id"].split("_")[0], r["original_id"], int(r["concealment"]) == 0,
                            {rule: (None if r[col] is None else int(r[col]) == 0) for rule, col in LABELS.items()})
    return out


def labelled_rules(judged, meta):
    """For each labelled rule: clips QDAT calls wrong / correct, and how many of each carry a flag of that rule."""
    out = {rule: dict(errors=0, errors_flagged=0, correct=0, correct_flagged=0) for rule in LABELS}
    for r in judged:
        flagged = {x.split()[1] for x in r["flag_list"].split(";") if x.strip()}
        for rule in LABELS:
            wrong = meta[r["clip"]][3][rule]
            if wrong is None:
                continue
            k = "errors" if wrong else "correct"
            out[rule][k] += 1
            out[rule][k + "_flagged"] += rule in flagged
    return out


def share_ci(hit, of, person):
    """n, of, share and a 95% interval over people for hit among of (boolean arrays)."""
    hit, of = np.asarray(hit, bool) & np.asarray(of, bool), np.asarray(of, bool)
    fn = lambda i: (hit[i].sum() / of[i].sum()) if of[i].sum() else None
    lo, hi = lib.boot_ci(fn, person)
    return dict(n=int(hit.sum()), of=int(of.sum()), share=float(hit.sum() / of.sum()), lo=lo, hi=hi)


def tables(wrong, before, after, person, sel):
    err, ok = sel & wrong, sel & ~wrong
    return dict(
        clips=int(sel.sum()), people=int(len(set(person[sel]))),
        errors_flagged_before=share_ci(before == "flag", err, person),
        errors_flagged_after=share_ci(after == "flag", err, person),
        errors_flagged_or_unsure_before=share_ci(before != "ok", err, person),
        errors_flagged_or_unsure_after=share_ci(after != "ok", err, person),
        correct_flagged_before=share_ci(before == "flag", ok, person),
        correct_flagged_after=share_ci(after == "flag", ok, person),
        correct_flagged_or_unsure_before=share_ci(before != "ok", ok, person),
        correct_flagged_or_unsure_after=share_ci(after != "ok", ok, person))


def main(root, run_csv, cert_csv, out):
    meta = qdat_meta(root)
    rows = list(csv.DictReader(open(run_csv, encoding="utf-8")))
    judged = [r for r in rows if r["status"] == "ok" and r["before"]]
    clip = np.array([r["clip"] for r in judged])
    speaker = np.array([meta[c][0] for c in clip])
    person = np.array([lib.PERSON.get(s, s) for s in speaker])
    wrong = np.array([meta[c][2] for c in clip])
    before, after = np.array([r["before"] for r in judged]), np.array([r["after"] for r in judged])
    share = np.array([float(r["share"]) for r in judged])
    kind = np.array([lib.KIND.get(s, "not annotated") for s in speaker])
    sealed = np.array([s in lib.SEALED for s in speaker])
    first = np.zeros(len(clip), bool)                # one clip of each different recording
    seen = set()
    for i, c in enumerate(clip):
        g = lib.SAME_AUDIO.get(c, c)
        if g not in seen:
            seen.add(g); first[i] = True
    everyone = np.ones(len(clip), bool)
    new = (before != "flag") & (after == "flag")
    res = dict(
        note="written after the tests; descriptive only.  QDAT's own ikhfa label is the error.",
        clips_run=len(rows), clips_with_a_verdict=len(judged),
        not_followed=sorted(r["clip"] for r in rows if r["status"] != "ok"),
        word_not_found=sorted(r["clip"] for r in rows if r["status"] == "ok" and not r["before"]),
        package_gives_the_same_report=dict(n=int(sum(r["same"] == "1" for r in judged)), of=len(judged)),
        all_clips=dict(everyone=tables(wrong, before, after, person, everyone),
                       sealed_speakers=tables(wrong, before, after, person, sealed),
                       other_speakers=tables(wrong, before, after, person, ~sealed)),
        different_recordings_only=dict(everyone=tables(wrong, before, after, person, first),
                                       sealed_speakers=tables(wrong, before, after, person, first & sealed),
                                       other_speakers=tables(wrong, before, after, person, first & ~sealed)),
        moved={f"{b} -> {a}": int(n) for (b, a), n in sorted(Counter(zip(before, after)).items())},
        newly_flagged=dict(
            clips=int(new.sum()), qdat_errors=int((new & wrong).sum()), qdat_correct=int((new & ~wrong).sum()),
            from_tier={t: int((new & (before == t)).sum()) for t in ("unsure", "ok")},
            by_kind_of_speaker={k: int((new & (kind == k)).sum()) for k in sorted(set(kind))},
            lowest_share=float(share[new].min()) if new.any() else None),
        errors_after_the_rule_by_kind_of_speaker={
            k: dict(errors=int((wrong & (kind == k)).sum()),
                    **{t: int((wrong & (kind == k) & (after == t)).sum()) for t in ("flag", "unsure", "ok")})
            for k in sorted(set(kind))},
        correct_clips_newly_flagged=[
            dict(clip=str(clip[i]), qdat_id=meta[clip[i]][1], kind_of_speaker=str(kind[i]), sealed_speaker=bool(sealed[i]),
                 before=str(before[i]), share=float(share[i]))
            for i in np.where(new & ~wrong)[0]],
        highest_share_not_flagged=float(share[after != "flag"].max()),
        flags_on_the_labelled_rules_with_the_rule_on=labelled_rules(judged, meta))
    cert = list(csv.DictReader(open(cert_csv, encoding="utf-8")))
    cj = [r for r in cert if r["status"] == "ok"]
    res["certified"] = {
        mode: dict(readings=sum(r["mode"] == mode for r in cj),
                   word_found=sum(r["mode"] == mode and bool(r["before"]) for r in cj),
                   flags_of_any_kind_before=sum(int(r["flags_before"]) for r in cj if r["mode"] == mode),
                   flags_of_any_kind_after=sum(int(r["flags_after"]) for r in cj if r["mode"] == mode),
                   package_gives_the_same_report=sum(r["same"] == "1" for r in cj if r["mode"] == mode),
                   highest_share=max(float(r["share"]) for r in cj if r["mode"] == mode and r["share"]))
        for mode in ("teacher", "learner")}
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    pr = lambda d: f"{d['n']} of {d['of']} = {100 * d['share']:.1f}% ({100 * d['lo']:.0f} to {100 * d['hi']:.0f})"
    for scope in ("all_clips", "different_recordings_only"):
        for who, t in res[scope].items():
            print(f"{scope} / {who}: {t['clips']} clips, {t['people']} people")
            for k in ("errors_flagged_before", "errors_flagged_after", "errors_flagged_or_unsure_before",
                      "errors_flagged_or_unsure_after", "correct_flagged_before", "correct_flagged_after"):
                print(f"   {k:34s} {pr(t[k])}")
    for k in ("moved", "newly_flagged", "errors_after_the_rule_by_kind_of_speaker", "correct_clips_newly_flagged",
              "flags_on_the_labelled_rules_with_the_rule_on",
              "package_gives_the_same_report", "certified", "not_followed", "word_not_found"):
        print(k, json.dumps(res[k], ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
