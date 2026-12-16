"""Classifiers for held clear noon against hidden noon, with speakers kept apart.

    python analyse.py explore TABLES SCOPE [GRID_JSON]  cross-validated results on the development speakers
    python analyse.py freeze  TABLES CONFIG_JSON [DIR]  fit the chosen systems on the development speakers
                                                        -> frozen.json and frozen.npz (next to this file
                                                        unless DIR is given)
    python analyse.py sealed  TABLES ROWS_PKL OUT       score the sealed speakers with the frozen systems
                                                        (run once) -> OUT/sealed.json, curve_*.csv
                                                        (two more arguments, "development" and a DIR holding
                                                        frozen files, rehearse the code on the development
                                                        speakers; those numbers mean nothing)

SCOPE is "bench" (one annotated clip per learner) or "all" (every clip of each learner; a clip that
the second annotator did not hear carries its speaker's kind by assumption).

Feature sets: "acoustic" (all measures), "acoustic:<group>+<group>" (measures by prefix),
"muaalem:<layer>:<form>", "muaalem_top:0:<form>", "wavlm:<layer>:<form>".  Forms: "nasal" (means over
the vowel and over the nasal), "ref" (nasal mean minus the mean over the reader's own doubled noon in
«إِنَّكَ»), "change" (mean over 60 ms either side of the nasal's start), "both" (nasal + ref), "all".
Several sets joined by "|" are scored separately and their scores averaged, each standardised by the
mean and spread of its cross-validated scores on the clips it was fitted on.
The classifier is always: fill gaps with the median, standardise, logistic regression (L2).
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import lib

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")   # newer versions rename C
HERE = Path(__file__).parent
Z_FLAG, KAPPA = 3.5, 1.5                      # the module's margin rule (norms.py)
LEAN_PCT = 90.0                               # "the sound leans to a clear noon": above this percentile of safe readings


def load(tables, which, scope):
    return dict(np.load(Path(tables) / f"{which}_{scope}.npz", allow_pickle=False))


def features(T, spec):
    parts = spec.split(":")
    if parts[0] == "acoustic":
        names = [str(n) for n in T["measure_names"]]
        cols = [i for i, n in enumerate(names) if len(parts) == 1 or n.split("_")[0] in parts[1].split("+")]
        return T["measures"][:, cols]
    E = T[parts[0]][:, int(parts[1])]
    v, n, r, t = E[:, :1024], E[:, 1024:2048], E[:, 2048:3072], E[:, 3072:]
    return {"nasal": np.concatenate([v, n], 1), "ref": n - r, "both": np.concatenate([v, n, n - r], 1),
            "change": t, "all": np.concatenate([v, n, n - r, t], 1)}[parts[2]]


def model(C):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000))


def roles(T, positives="held", negatives="hidden"):
    """y (1 held clear noon, 0 hidden / certified, -1 not used) for fitting."""
    kind = T["kind"]
    y = np.full(len(kind), -1)
    y[kind == "held_clear"] = 1
    if positives == "held+short":
        y[kind == "short_clear"] = 1
    y[kind == "hidden"] = 0
    if negatives == "hidden+certified":
        y[kind == "certified"] = 0
    return y


def fit_mask_of(T, fit):
    """Clips a system may be fitted on: "bench" = annotated clips and certified readings only."""
    return (T["annotated"] | (T["kind"] == "certified")) if fit == "bench" else np.ones(len(T["kind"]), bool)


def c_of(spec, C):
    return C if C is not None else (0.1 if spec.startswith("acoustic") else 0.001)


def oof(X, y, groups, fit_mask, C, seeds=(0, 1, 2)):
    """Cross-validated scores for every clip (mean over repeats): a clip is always scored by models
    fitted without its speaker.  Fitted only on clips with fit_mask and y >= 0."""
    out = np.zeros(len(y))
    strat = np.where(y < 0, 2, y)
    for seed in seeds:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, strat, groups):
            tr = tr[fit_mask[tr] & (y[tr] >= 0)]
            out[te] += model(C).fit(X[tr], y[tr]).decision_function(X[te])
    return out / len(seeds)


def oof_system(T, spec, C=None, fit="bench", positives="held", negatives="hidden"):
    """Cross-validated score of a system (one feature set, or several joined by "|"), and for each
    part the mean and spread of its cross-validated scores on the clips it is fitted on."""
    y = roles(T, positives, negatives)
    fm = fit_mask_of(T, fit)
    total, scale = np.zeros(len(y)), []
    for part in spec.split("|"):
        s = oof(features(T, part), y, T["speaker"], fm, c_of(part, C))
        m, sd = float(s[fm & (y >= 0)].mean()), float(s[fm & (y >= 0)].std())
        scale.append((m, sd))
        total += (s - m) / sd
    return total / len(scale), scale


# ------------------------------------------------------------------ scoring rules
def auc(score, T, extra_neg=False, idx=None, annotated_only=True):
    """Held clear noon against hidden noon (and certified readings when extra_neg).  ``idx``: a
    bootstrap draw of clip indices; a clip drawn twice counts twice."""
    kind = T["kind"]
    ann = T["annotated"] if annotated_only else np.ones(len(kind), bool)
    pos = (kind == "held_clear") & ann
    neg = (kind == "hidden") & ann
    if extra_neg:
        neg = neg | (kind == "certified")
    m = pos | neg
    if idx is None:
        return float(roc_auc_score(pos[m], score[m]))
    w = np.bincount(idx, minlength=len(m))
    m2 = m & (w > 0)
    if (w[m2] * pos[m2]).sum() == 0 or (w[m2] * neg[m2]).sum() == 0:
        return None
    return float(roc_auc_score(pos[m2], score[m2], sample_weight=w[m2]))


def auc_ci(score, T, extra_neg=False, annotated_only=True):
    lo, hi = lib.boot_ci(lambda i: auc(score, T, extra_neg, i, annotated_only), T["speaker"])
    return auc(score, T, extra_neg, None, annotated_only), lo, hi


def limit_from(neg_scores):
    """The module's rule: beyond the highest value by 1.5 spreads, and at least 3.5 spreads above the median."""
    v = np.asarray(neg_scores, float)
    med = np.median(v)
    s = max((np.percentile(v, 97.5) - med) / 1.96, 1e-6)
    return float(max(v.max() + KAPPA * s, med + Z_FLAG * s))


def safe_negatives(T):
    """Certified readings, and annotated learner clips that both annotations call a correct ikhfa."""
    return (T["kind"] == "certified") | ((T["kind"] == "hidden") & T["annotated"] & (T["qdat_wrong"] == 0))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def evaluate(T, spec, C=None, fit="bench", positives="held", negatives="hidden"):
    s, scale = oof_system(T, spec, C, fit, positives, negatives)
    a, lo, hi = auc_ci(s, T)
    safe = safe_negatives(T)
    lim = limit_from(s[safe])
    held = (T["kind"] == "held_clear") & T["annotated"]
    return dict(spec=spec, C=C, fit=fit, positives=positives, negatives=negatives, auc=a, lo=lo, hi=hi,
                auc_with_certified=auc(s, T, True), recall_at_limit=float((s[held] > lim).mean()),
                recall_above_every_safe=float((s[held] > s[safe].max()).mean()), limit=lim,
                highest_safe=float(s[safe].max()), lean_level=float(np.percentile(s[safe], LEAN_PCT)),
                scale=scale), s


def show(r):
    print(f"{r['spec']:28s} C={str(r['C']):6s} fit={r['fit']:5s} pos={r['positives']:10s} neg={r['negatives']:16s} "
          f"AUC {r['auc']:.3f} ({r['lo']:.2f} to {r['hi']:.2f})  with certified {r['auc_with_certified']:.3f}  "
          f"found at the limit {r['recall_at_limit']:.2f}, above every safe reading {r['recall_above_every_safe']:.2f}", flush=True)


def explore(tables, scope, grid=None):
    T = load(tables, "development", scope)
    kind = T["kind"]
    print("development clips:", {str(k): int((kind == k).sum()) for k in np.unique(kind)}, "annotated:", int(T["annotated"].sum()),
          "speakers:", len(set(T["speaker"])))
    res = []
    if grid:
        jobs = [(g["spec"], g.get("C"), g.get("fit", "bench"), g.get("positives", "held"), g.get("negatives", "hidden"))
                for g in json.loads(Path(grid).read_text())]
    else:
        groups = sorted({str(n).split("_")[0] for n in T["measure_names"]})
        jobs = [(spec, C, "bench", "held", "hidden")
                for spec in ["acoustic"] + [f"acoustic:{g}" for g in groups] + ["acoustic:" + "+".join(g for g in groups if g != "dur")]
                for C in (0.01, 0.1, 1.0)]
        jobs += [(f"{src}:{layer}:{form}", None, "bench", "held", "hidden")
                 for src, layers in (("muaalem", range(0, 25, 2)), ("muaalem_top", [0]), ("wavlm", range(0, 25, 2)))
                 for layer in layers for form in ("nasal", "ref", "change", "all")]
    for job in jobs:
        r, _ = evaluate(T, *job); res.append(r); show(r)
    tag = Path(grid).stem if grid else "grid"
    json.dump(res, open(Path(tables) / f"explore_{scope}_{tag}.json", "w"), indent=1)


# ------------------------------------------------------------------ freezing
def frozen_arrays(pipe):
    imp, sc, lr = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    return dict(median=imp.statistics_.astype(np.float64), mean=sc.mean_.astype(np.float64),
                scale=sc.scale_.astype(np.float64), coef=lr.coef_[0].astype(np.float64),
                intercept=np.array(lr.intercept_[0], dtype=np.float64))


def frozen_score(T, name, FJ, FZ):
    """Score of clips under a frozen system, from plain arrays (no fitted object is loaded)."""
    parts = FJ["systems"][name]["parts"]
    total = np.zeros(len(T["kind"]))
    for i, part in enumerate(parts):
        X = features(T, part["spec"]).astype(np.float64)
        X = np.where(np.isfinite(X), X, FZ[f"{name}/{i}/median"])
        s = ((X - FZ[f"{name}/{i}/mean"]) / FZ[f"{name}/{i}/scale"]) @ FZ[f"{name}/{i}/coef"] + float(FZ[f"{name}/{i}/intercept"])
        total += (s - part["mu"]) / part["sd"]
    return total / len(parts)


def freeze(tables, config, out=None):
    out = Path(out) if out else HERE
    cfg = json.loads(Path(config).read_text())
    T = load(tables, "development", cfg["scope"])
    FJ, FZ = dict(config=cfg, systems={}), {}
    for name, c in cfg["systems"].items():
        r, s = evaluate(T, c["spec"], c.get("C"), c["fit"], c["positives"], c["negatives"])
        y = roles(T, c["positives"], c["negatives"])
        fm = fit_mask_of(T, c["fit"]) & (y >= 0)
        parts = []
        for i, (part, (mu, sd)) in enumerate(zip(c["spec"].split("|"), r["scale"])):
            pipe = model(c_of(part, c.get("C"))).fit(features(T, part)[fm], y[fm])
            for k, v in frozen_arrays(pipe).items():
                FZ[f"{name}/{i}/{k}"] = v
            parts.append(dict(spec=part, C=c_of(part, c.get("C")), mu=mu, sd=sd))
        FJ["systems"][name] = dict(c, parts=parts, limit=r["limit"], lean_level=r["lean_level"],
                                   highest_safe_development=r["highest_safe"],
                                   development={k: r[k] for k in ("auc", "lo", "hi", "auc_with_certified", "recall_at_limit",
                                                                  "recall_above_every_safe")},
                                   fitted_on=dict(clips=int(fm.sum()), held=int((y[fm] == 1).sum()), other=int((y[fm] == 0).sum()),
                                                  speakers=len(set(T["speaker"][fm]))))
        show(r)
    for name in FJ["systems"]:                       # the plain arrays must give what the fitted objects gave
        c = FJ["systems"][name]
        y = roles(T, c["positives"], c["negatives"])
        fm = fit_mask_of(T, c["fit"]) & (y >= 0)
        ref = sum((model(p["C"]).fit(features(T, p["spec"])[fm], y[fm]).decision_function(features(T, p["spec"])) - p["mu"]) / p["sd"]
                  for p in c["parts"]) / len(c["parts"])
        assert np.allclose(ref, frozen_score(T, name, FJ, FZ), atol=1e-6), name
    cert = T["kind"] == "certified"
    FJ["share_limit_logit"] = limit_from(logit(T["share"][cert]))
    FJ["share_limit"] = float(1 / (1 + np.exp(-FJ["share_limit_logit"])))
    FJ["share_development"] = dict(certified_readings=int(cert.sum()), highest_certified=float(T["share"][cert].max()))
    print("plain-noon share: development certified readings", int(cert.sum()), "highest", float(T["share"][cert].max()),
          "limit (share)", FJ["share_limit"])
    (out / "frozen.json").write_text(json.dumps(FJ, indent=1))
    np.savez_compressed(out / "frozen.npz", **FZ)
    print("frozen ->", out / "frozen.json", out / "frozen.npz")


# ------------------------------------------------------------------ the sealed speakers
def rate_ci(mask_num, mask_den, groups):
    """Share of mask_den clips that are in mask_num, with a 95% interval over speakers."""
    n, d = int((mask_num & mask_den).sum()), int(mask_den.sum())
    if d == 0:
        return dict(n=0, of=0, share=None, lo=None, hi=None)

    def fn(i):
        w = np.bincount(i, minlength=len(mask_den))
        return (w * (mask_num & mask_den)).sum() / (w * mask_den).sum() if (w * mask_den).sum() else None
    lo, hi = lib.boot_ci(fn, groups)
    return dict(n=n, of=d, share=n / d, lo=lo, hi=hi)


def curve(score, T, pos, groups_of_interest):
    """For every limit: share of ``pos`` clips above it, and how many of each other group are above it."""
    rows = []
    for t in np.concatenate([[-np.inf], np.sort(np.unique(score))]):
        row = dict(limit=float(t), found=int((score[pos] > t).sum()), found_share=float((score[pos] > t).mean()))
        for name, m in groups_of_interest.items():
            row[name] = int((score[m] > t).sum())
        rows.append(row)
    return rows


def write_csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def sealed(tables, rows_pkl, out, which="sealed", frozen=None):
    """``which`` = "development" is a rehearsal of this code on the development speakers (the systems were
    fitted on them, so its numbers mean nothing)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    frozen = Path(frozen) if frozen else HERE
    FJ = json.loads((frozen / "frozen.json").read_text())
    FZ = dict(np.load(frozen / "frozen.npz"))
    tiers = lib.module_tiers(rows_pkl)
    res = dict(frozen=dict(t2_system=FJ["config"]["t2_system"], share_limit=FJ["share_limit"]))
    Tb, Ta = load(tables, which, "bench"), load(tables, which, "all")
    for T in (Tb, Ta):
        assert which != "sealed" or not (set(T["speaker"]) & lib.DEV), "a development speaker among the sealed tables"
    kind, ann, sp = Tb["kind"], Tb["annotated"], Tb["speaker"]
    held, hid, cert, short = (kind == "held_clear") & ann, (kind == "hidden") & ann, kind == "certified", (kind == "short_clear") & ann
    both_ok = hid & (Tb["qdat_wrong"] == 0)
    res["clips"] = dict(held_clear=int(held.sum()), hidden=int(hid.sum()), short_clear=int(short.sum()), certified=int(cert.sum()),
                        hidden_both_correct=int(both_ok.sum()), all_clips=int(len(Ta["kind"])))
    print("sealed clips:", res["clips"])

    # ---- T1
    res["T1"] = {}
    for name in FJ["systems"]:
        s, sa = frozen_score(Tb, name, FJ, FZ), frozen_score(Ta, name, FJ, FZ)
        a, lo, hi = auc_ci(s, Tb)
        ac, lc, hc = auc_ci(s, Tb, True)
        aa, la, ha = auc_ci(sa, Ta, False, False)
        res["T1"][name] = dict(auc=a, lo=lo, hi=hi, in_the_signal=bool(lo > 0.5), with_certified=dict(auc=ac, lo=lc, hi=hc),
                               all_clips=dict(auc=aa, lo=la, hi=ha))
        print(f"T1 {name}: AUC {a:.3f} ({lo:.2f} to {hi:.2f}); with certified {ac:.3f} ({lc:.2f} to {hc:.2f}); "
              f"all clips {aa:.3f} ({la:.2f} to {ha:.2f})")

    # ---- T2
    name = FJ["config"]["t2_system"]
    c = FJ["systems"][name]
    s = frozen_score(Tb, name, FJ, FZ)
    flag = s > c["limit"]
    t2 = dict(system=name, limit=c["limit"],
              certified_flagged=rate_ci(flag, cert, sp), both_correct_flagged=rate_ci(flag, both_ok, sp),
              held_found=rate_ci(flag, held, sp), held_found_qdat_wrong=rate_ci(flag, held & (Tb["qdat_wrong"] == 1), sp),
              hidden_flagged=rate_ci(flag, hid, sp), short_found=rate_ci(flag, short, sp))
    t2["passes"] = bool(t2["certified_flagged"]["n"] == 0 and t2["both_correct_flagged"]["n"] == 0 and t2["held_found"]["share"] >= 0.20)
    lean = s > c["lean_level"]
    t2["lean"] = dict(level=c["lean_level"], held=rate_ci(lean, held, sp), hidden=rate_ci(lean, hid, sp), certified=rate_ci(lean, cert, sp),
                      short=rate_ci(lean, short, sp))
    res["T2"] = t2
    print("T2", json.dumps({k: v for k, v in t2.items() if k != "lean"}, indent=1))
    rows = curve(s, Tb, held, dict(certified=cert, hidden=hid, hidden_both_correct=both_ok, short_clear=short))
    write_csv(out / "curve_held_clear.csv", rows)
    res["curve_held_clear_summary"] = [next(r for r in rows if r["certified"] <= k and r["hidden_both_correct"] <= j)
                                       for k, j in ((0, 0), (1, 0), (1, 1), (2, 2), (4, 4))]

    # ---- T3
    lim = FJ["share_limit"]
    share = Tb["share"]
    above = share > lim
    tier = np.array([tiers.get(str(cl), "-") for cl in Tb["clip"]])
    t3 = dict(limit=lim, certified_flagged=rate_ci(above, cert, sp), both_correct_flagged=rate_ci(above, both_ok, sp),
              hidden_flagged=rate_ci(above, hid, sp), held_flagged=rate_ci(above, held, sp), short_found=rate_ci(above, short, sp),
              short_by_module_tier={t: dict(clips=int((short & (tier == t)).sum()), above_limit=int((short & (tier == t) & above).sum()))
                                    for t in sorted(set(tier[short]))})
    uns = short & (tier == "unsure")
    t3["unsure_to_flag"] = rate_ci(above, uns, sp)
    t3["passes"] = bool(t3["certified_flagged"]["n"] == 0 and t3["both_correct_flagged"]["n"] == 0
                        and uns.sum() > 0 and t3["unsure_to_flag"]["share"] >= 0.5)
    res["T3"] = t3
    print("T3", json.dumps(t3, indent=1))
    write_csv(out / "curve_short_clear.csv", curve(share, Tb, short, dict(certified=cert, hidden=hid, hidden_both_correct=both_ok, held_clear=held)))

    # ---- the errors the module says nothing about, every clip of the sealed speakers
    sa = frozen_score(Ta, name, FJ, FZ)
    tier_a = np.array([tiers.get(str(cl), "-") for cl in Ta["clip"]])
    missed = (Ta["qdat_wrong"] == 1) & (tier_a == "ok")
    tab = {}
    for k in ("held_clear", "hidden", "short_clear"):
        m = missed & (Ta["kind"] == k)
        tab[k] = dict(missed=int(m.sum()), above_limit=int((m & (sa > c["limit"])).sum()),
                      lean_to_clear_noon=int((m & (sa > c["lean_level"])).sum()),
                      share_above_limit=int((m & (Ta["share"] > lim)).sum()))
    tab["all"] = dict(missed=int(missed.sum()), lean_to_clear_noon=int((missed & (sa > c["lean_level"])).sum()),
                      no_support=rate_ci(~(sa > c["lean_level"]) & ~(Ta["share"] > lim), missed, Ta["speaker"]))
    correct = (Ta["qdat_wrong"] == 0) & (Ta["kind"] != "certified")
    tab["labelled_correct"] = dict(clips=int(correct.sum()), lean_to_clear_noon=int((correct & (sa > c["lean_level"])).sum()))
    res["missed_errors_sealed_all_clips"] = tab
    print("missed errors (sealed speakers, all clips):", json.dumps(tab, indent=1))
    (out / "sealed.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "sealed_scores.npz", clip=Tb["clip"], speaker=sp, kind=kind, score=s, share=share, tier=tier,
                        qdat_wrong=Tb["qdat_wrong"], all_clip=Ta["clip"], all_speaker=Ta["speaker"], all_kind=Ta["kind"],
                        all_score=sa, all_share=Ta["share"], all_tier=tier_a, all_qdat_wrong=Ta["qdat_wrong"])


if __name__ == "__main__":
    if sys.argv[1] == "explore":
        explore(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif sys.argv[1] == "freeze":
        freeze(*sys.argv[2:5])
    elif sys.argv[1] == "sealed":
        sealed(*sys.argv[2:7])
