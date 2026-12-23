"""Run the module (the tested system: pooled norms, both detectors) on recordings, without and with the
plain-noon share rule (share_rule.py), and write what it says about «أَنتَ» and every flag it raises.

    python module_run.py MODEL CACHE OUT.csv FROZEN_DIR qdat QDAT_DIR IDS.txt
        learner clips, judged as the QDAT tables are: teacher mode, Shatibiyyah route
    python module_run.py MODEL CACHE OUT.csv FROZEN_DIR files LIST.tsv
        certified readings (name <TAB> path <TAB> surah <TAB> ayah), judged as the reciter tests are:
        route not declared, teacher and learner mode

CACHE holds the model's output per recording (a second run needs no model pass).  A line is written
per recording and mode: status, the share, the tier of the ikhfa of «أَنتَ» before and after the rule,
and all flags after the rule.

Since the rule passed and went into the package (phonemes.IKHFA_PLAIN_NOON_AT), "before" is the
package with the rule switched off, "after" is share_rule.py applied to that report, and two more
columns compare it with the package as it now is: "package" (its tier for the ikhfa of «أَنتَ») and
"same" (1 when its whole report, flags and unsure notes, equals the "after" report).
"""
import copy
import csv
import sys
from pathlib import Path

from tajweed_assessor import norms as N
from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.align.muaalem import muaalem_aligner
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector
from tajweed_assessor.validation import qdat as Q

import share_rule as R

COLS = ["set", "clip", "mode", "route", "status", "padded", "word_found", "share", "limit", "before", "after",
        "flags_before", "flags_after", "unsure_before", "unsure_after", "flag_list", "package", "same"]


def sig(findings):
    f = lambda v: None if v is None or v != v else round(float(v), 6)          # a missing value equals itself
    return [(e.rule_id, e.word_index, e.failure, e.lahn, e.detector, e.measure, f(e.value), round(e.start, 4), round(e.end, 4),
             getattr(e, "ph_failure", None), getattr(e, "ph_group", None), f(getattr(e, "ph_excursion", None))) for e in findings]


def describe(e):
    return f"w{e.word_index + 1} {e.rule_id} {e.failure} {e.detector} {e.measure}"


def lines(kind, name, ms, assessors, lim, packaged):
    for (mode, route), asr in assessors.items():
        base = dict(set=kind, clip=name, mode=mode, route=route, status=ms.status,
                    padded=int(any("silence added" in n for n in ms.notes)))
        if ms.status != "ok":
            yield dict(base, word_found=0, flags_before=0, flags_after=0, unsure_before=0, unsure_after=0)
            continue
        m2 = copy.copy(ms)
        m2.an = asr._routed(copy.deepcopy(ms.an))
        rep = asr.judge(m2)
        rep2, info = R.apply(asr, m2, rep, lim)
        m3 = copy.copy(ms)
        m3.an = packaged[(mode, route)]._routed(copy.deepcopy(ms.an))
        rep3 = packaged[(mode, route)].judge(m3)                 # the package with its own rule
        d = dict(base, word_found=int(bool(info)), flags_before=len(rep.errors), flags_after=len(rep2.errors),
                 unsure_before=len(rep.unsure), unsure_after=len(rep2.unsure),
                 flag_list="; ".join(describe(e) for e in rep2.errors),
                 package=R.tier(rep3, R.PLACES[0][2]) if info else "",
                 same=int(sig(rep2.errors) == sig(rep3.errors) and sig(rep2.unsure) == sig(rep3.unsure)))
        if info:
            d.update(share=f"{info[0]['share']:.6g}", limit=f"{info[0]['limit']:.6g}", before=info[0]["before"],
                     after=info[0]["after"])
        yield d


def main():
    model, cache, out, frozen, kind = sys.argv[1:6]
    al = muaalem_aligner(model, cache_dir=cache)
    det, det_on = PhonemeDetector(ikhfa_at={}), PhonemeDetector()      # the package's own rule off, and as shipped
    nm = N.Norms.load()
    lim = R.limits(frozen)
    make = lambda mode, route, d=det: Assessor(al, mode=mode, phonemes=d, norms=nm, route=route, abstain=None)
    done = set()
    if Path(out).exists():
        done = {r["clip"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLS)
    if not done:
        w.writeheader()
    if kind == "qdat":
        root, ids = sys.argv[6], {l.strip() for l in open(sys.argv[7]) if l.strip()}
        assessors = {("teacher", "shatibiyyah"): make("teacher", "shatibiyyah")}
        packaged = {k: make(*k, d=det_on) for k in assessors}
        asr = assessors[("teacher", "shatibiyyah")]
        for row in Q.iter_parquet(root):
            if row["id"] not in ids or row["id"] in done:
                continue
            try:
                _, ms = Q.measure_clip(row, asr)
            except Exception as e:              # noqa: BLE001  (reported in the table, not hidden)
                w.writerow(dict(set=kind, clip=row["id"], mode="teacher", route="shatibiyyah", status=f"failed: {type(e).__name__}"))
                continue
            for d in lines(kind, row["id"], ms, assessors, lim, packaged):
                w.writerow(d)
            f.flush()
    else:
        assessors = {(m, "unknown"): make(m, "unknown") for m in ("teacher", "learner")}
        packaged = {k: make(*k, d=det_on) for k in assessors}
        asr = assessors[("teacher", "unknown")]
        for l in open(sys.argv[6], encoding="utf-8"):
            name, path, surah, ayah = l.rstrip("\n").split("\t")
            if name in done:
                continue
            try:
                ms = asr.measure(load_audio(path, 16000), int(surah), int(ayah), 16000)
            except Exception as e:              # noqa: BLE001
                w.writerow(dict(set=kind, clip=name, mode="teacher", route="unknown", status=f"failed: {type(e).__name__}"))
                continue
            for d in lines(kind, name, ms, assessors, lim, packaged):
                w.writerow(d)
            f.flush()
    f.close()


if __name__ == "__main__":
    main()
