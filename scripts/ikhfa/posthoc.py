"""Tables written AFTER the sealed speakers were scored.  Nothing here was set beforehand, nothing was
fitted, and no rule or limit depends on it: the frozen systems are only read again.

    python posthoc.py TABLES ROWS_PKL OUT_DIR

1. Scores of the frozen systems by group (quantiles), sealed speakers, and the T2 score and the share
   of every sealed clip as tables (sealed_scores.csv: annotated clips and certified readings;
   sealed_scores_all_clips.csv: every clip of the sealed speakers).
2. The share of the missed errors that looks like correct readings, as the protocol defines it (A6),
   and with two other reference sets.  The reference of A6 mixes certified readings with learners'
   correct readings; system M was fitted with certified readings among its negatives and scores them
   far below any learner, so that median says little about learners.  The other references are
   learners only: the annotated clips both annotations call correct, and every clip that QDAT calls
   correct of the speakers heard as hidden.
3. Missed errors of the speakers heard as hidden against those speakers' clips that QDAT calls correct.
4. Held clear against hidden noon among the women only (most QDAT speakers are women, and the kinds do
   not have quite the same mix), with the mix by kind.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

import analyse as A
import lib


def quantiles(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), **{f"p{q}": float(np.percentile(v, q)) for q in (0, 10, 25, 50, 75, 90, 100)}) if len(v) else dict(n=0)


def like(score_ref, grp_ref, score_m, grp_m):
    sc = np.concatenate([score_ref, score_m]); gr = np.concatenate([grp_ref, grp_m])
    isref = np.concatenate([np.ones(len(score_ref), bool), np.zeros(len(score_m), bool)])
    lo, hi = lib.boot_ci(lambda i: A.like_correct(sc, gr, isref, i), gr)
    return dict(share=A.like_correct(sc, gr, isref), lo=lo, hi=hi, reference_readings=int(len(score_ref)), missed=int(len(score_m)))


def auc_against(score_ref, grp_ref, score_m, grp_m):
    sc = np.concatenate([score_ref, score_m]); gr = np.concatenate([grp_ref, grp_m])
    y = np.concatenate([np.zeros(len(score_ref), int), np.ones(len(score_m), int)])
    fn = lambda i: float(roc_auc_score(y[i], sc[i])) if len(set(y[i])) > 1 else None
    lo, hi = lib.boot_ci(fn, gr)
    return dict(auc=fn(np.arange(len(y))), lo=lo, hi=hi)


def main(tables, rows_pkl, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    FJ = json.loads((A.HERE / "frozen.json").read_text()); FZ = dict(np.load(A.HERE / "frozen.npz"))
    Tb, Ta = A.load(tables, "sealed", "bench"), A.load(tables, "sealed", "all")
    tiers = lib.module_tiers(rows_pkl)
    tier_a = np.array([tiers.get(str(c), "-") for c in Ta["clip"]])
    missed = (Ta["qdat_wrong"] == 1) & (tier_a == "ok")
    kb, ann = Tb["kind"], Tb["annotated"]
    cert = kb == "certified"
    both_ok = (kb == "hidden") & ann & (Tb["qdat_wrong"] == 0)
    ok_hid = (Ta["kind"] == "hidden") & (Ta["qdat_wrong"] == 0)
    res = dict(note="written after the sealed speakers were scored; descriptive only", systems={})
    for name in FJ["systems"]:
        s, sa = A.frozen_score(Tb, name, FJ, FZ), A.frozen_score(Ta, name, FJ, FZ)
        r = dict(limit=FJ["systems"][name]["limit"], note_levels=FJ["systems"][name]["note_levels"])
        r["scores"] = dict(
            certified=quantiles(s[cert]), learners_both_correct_annotated=quantiles(s[both_ok]),
            hidden_annotated=quantiles(s[(kb == "hidden") & ann]), held_clear_annotated=quantiles(s[(kb == "held_clear") & ann]),
            short_clear_annotated=quantiles(s[(kb == "short_clear") & ann]),
            hidden_speakers_qdat_correct_all_clips=quantiles(sa[ok_hid]),
            hidden_speakers_qdat_wrong_all_clips=quantiles(sa[(Ta["kind"] == "hidden") & (Ta["qdat_wrong"] == 1)]),
            held_speakers_qdat_correct_all_clips=quantiles(sa[(Ta["kind"] == "held_clear") & (Ta["qdat_wrong"] == 0)]),
            held_speakers_qdat_wrong_all_clips=quantiles(sa[(Ta["kind"] == "held_clear") & (Ta["qdat_wrong"] == 1)]),
            missed_errors=quantiles(sa[missed]))
        refs = {"as_set_beforehand_certified_and_learners": (s[cert | both_ok], Tb["person"][cert | both_ok]),
                "learners_both_correct_annotated": (s[both_ok], Tb["person"][both_ok]),
                "hidden_speakers_qdat_correct_all_clips": (sa[ok_hid], Ta["person"][ok_hid])}
        r["missed_like_correct"] = {}
        for k in ("held_clear", "hidden", "short_clear", "all"):
            m = missed & ((Ta["kind"] == k) if k != "all" else np.ones(len(missed), bool))
            if m.sum():
                r["missed_like_correct"][k] = {rn: like(rs, rg, sa[m], Ta["person"][m]) for rn, (rs, rg) in refs.items()}
                r["missed_like_correct"][k]["auc_against_correct_clips_of_hidden_speakers"] = \
                    auc_against(sa[ok_hid], Ta["person"][ok_hid], sa[m], Ta["person"][m])
        hh = ann & ((kb == "held_clear") | (kb == "hidden")) & Tb["female"]
        yy = (kb == "held_clear").astype(int)
        fn = lambda i, s=s, hh=hh, yy=yy: float(roc_auc_score(yy[i][hh[i]], s[i][hh[i]])) if len(set(yy[i][hh[i]])) > 1 else None
        lo, hi = lib.boot_ci(fn, Tb["person"])
        r["held_against_hidden_women_only"] = dict(auc=fn(np.arange(len(s))), lo=lo, hi=hi, held=int((hh & (yy == 1)).sum()),
                                                   hidden=int((hh & (yy == 0)).sum()))
        res["systems"][name] = r
        if name == FJ["config"]["t2_system"]:              # the score and the share of every sealed clip, as a table
            for fn, T, sc, col in (("sealed_scores.csv", Tb, s, "kind"), ("sealed_scores_all_clips.csv", Ta, sa, "kind_of_speaker")):
                with open(out / fn, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["clip", "person", col, "qdat_wrong", "module_tier", f"score_{name}", "plain_noon_share"])
                    for i in range(len(sc)):
                        w.writerow([T["clip"][i], T["person"][i], T["kind"][i], "" if T["qdat_wrong"][i] < 0 else int(T["qdat_wrong"][i]),
                                    tiers.get(str(T["clip"][i]), "-"), f"{sc[i]:.4f}", f"{T['share'][i]:.6g}"])
    res["women_by_kind_annotated_sealed"] = {k: dict(women=int((ann & (kb == k) & Tb["female"]).sum()), of=int((ann & (kb == k)).sum()))
                                             for k in ("held_clear", "hidden", "short_clear")}
    res["counts"] = dict(missed=int(missed.sum()), by_kind={k: int((missed & (Ta["kind"] == k)).sum()) for k in ("held_clear", "hidden", "short_clear")},
                         people_with_missed={k: len(set(Ta["person"][missed & (Ta["kind"] == k)])) for k in ("held_clear", "hidden", "short_clear")},
                         qdat_wrong_all=int((Ta["qdat_wrong"] == 1).sum()),
                         qdat_wrong_by_tier={t: int(((Ta["qdat_wrong"] == 1) & (tier_a == t)).sum()) for t in sorted(set(tier_a))},
                         clips=int(len(tier_a)))
    (out / "posthoc.json").write_text(json.dumps(res, indent=1))
    for name, r in res["systems"].items():
        print("==", name, "limit %.3f" % r["limit"])
        for g, q in r["scores"].items():
            print(f"   {g:42s} n={q['n']:4d} " + " ".join(f"{k}={v:6.2f}" for k, v in q.items() if k != "n"))
        for k, d in r["missed_like_correct"].items():
            for rn, v in d.items():
                if "share" in v:
                    print(f"   missed {k:11s} like correct [{rn}]: {v['share']:.2f} ({v['lo']:.2f} to {v['hi']:.2f}), {v['missed']} missed against {v['reference_readings']}")
                else:
                    print(f"   missed {k:11s} AUC against correct clips of hidden speakers: {v['auc']:.3f} ({v['lo']:.2f} to {v['hi']:.2f})")
        w = r["held_against_hidden_women_only"]
        print(f"   women only, held against hidden: AUC {w['auc']:.3f} ({w['lo']:.2f} to {w['hi']:.2f}), {w['held']} held, {w['hidden']} hidden")
    print(json.dumps(res["women_by_kind_annotated_sealed"]))
    print(json.dumps(res["counts"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
