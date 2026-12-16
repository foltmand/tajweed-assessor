"""Classifiers for held clear noon against hidden noon, with speakers kept apart.

"Speaker" here is the person: QDAT lists some people under two speaker ids with the same recordings
(dupes.py); they are kept together in every fold and drawn together in the bootstrap.

    python analyse.py explore TABLES SCOPE [GRID_JSON]  cross-validated results on the development speakers
    python analyse.py diagnose TABLES SCOPE SPEC [FIT [C [POSITIVES [NEGATIVES]]]]
                                                        development only: learning curve; a person's other clips
    python analyse.py within  TABLES SPEC [C [KIND]]    development only: among the speakers of one kind (held
                                                        clear noon unless named), can QDAT's own label, wrong
                                                        or correct, be told from the sound?
    python analyse.py freeze  TABLES CONFIG_JSON [DIR]  fit the chosen systems on the development speakers
                                                        -> frozen.json and frozen.npz (next to this file
                                                        unless DIR is given)
    python analyse.py module  TABLES WHICH BENCH_CSV CERTIFIED_CSV OUT
                                                        the share rule through the module (module_run.py output)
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
NOTE_PCTS = (90.0, 97.5)                      # levels that 10% and 2.5% of the safe development readings exceed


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


def oof(X, y, groups, fit_mask, C, seeds=(0, 1, 2), n_people=None):
    """Cross-validated scores for every clip (mean over repeats): a clip is always scored by models
    fitted without its speaker.  Fitted only on clips with fit_mask and y >= 0.
    ``n_people``: fit each fold on that many people of each side only (for the learning curve)."""
    out = np.zeros(len(y))
    strat = np.where(y < 0, 2, y)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, strat, groups):
            tr = tr[fit_mask[tr] & (y[tr] >= 0)]
            if n_people is not None:
                keep = set()
                for side in (0, 1):
                    people = np.unique(groups[tr][y[tr] == side])
                    keep |= set(rng.choice(people, min(n_people, len(people)), replace=False))
                tr = tr[np.isin(groups[tr], list(keep))]
            out[te] += model(C).fit(X[tr], y[tr]).decision_function(X[te])
    return out / len(seeds)


def oof_system(T, spec, C=None, fit="bench", positives="held", negatives="hidden", n_people=None):
    """Cross-validated score of a system (one feature set, or several joined by "|"), and for each
    part the mean and spread of its cross-validated scores on the clips it is fitted on."""
    y = roles(T, positives, negatives)
    fm = fit_mask_of(T, fit)
    total, scale = np.zeros(len(y)), []
    for part in spec.split("|"):
        s = oof(features(T, part), y, T["person"], fm, c_of(part, C), n_people=n_people)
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
    lo, hi = lib.boot_ci(lambda i: auc(score, T, extra_neg, i, annotated_only), T["person"])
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
                highest_safe=float(s[safe].max()),
                note_levels={f"p{q:g}": float(np.percentile(s[safe], q)) for q in NOTE_PCTS},
                found_at_note_levels={f"p{q:g}": float((s[held] > np.percentile(s[safe], q)).mean()) for q in NOTE_PCTS},
                scale=scale), s


def show(r):
    print(f"{r['spec']:28s} C={str(r['C']):6s} fit={r['fit']:5s} pos={r['positives']:10s} neg={r['negatives']:16s} "
          f"AUC {r['auc']:.3f} ({r['lo']:.2f} to {r['hi']:.2f})  with certified {r['auc_with_certified']:.3f}  "
          f"found at the limit {r['recall_at_limit']:.2f}, above every safe reading {r['recall_above_every_safe']:.2f}", flush=True)


def explore(tables, scope, grid=None):
    T = load(tables, "development", scope)
    kind = T["kind"]
    print("development clips:", {str(k): int((kind == k).sum()) for k in np.unique(kind)}, "annotated:", int(T["annotated"].sum()),
          "people:", len(set(T["person"])))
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


def diagnose(tables, scope, spec, fit="bench", C=None, positives="held", negatives="hidden"):
    """Development speakers only.  (1) Does more labelled data help?  AUC when each fold is fitted on
    fewer people.  (2) Is a speaker's kind steady across the speaker's clips?  AUC when a person is
    scored by the mean over the clips that were not annotated (scope "all" only)."""
    T = load(tables, "development", scope)
    C = None if C in (None, "None") else float(C)
    y = roles(T, positives, negatives)
    n_held = len(set(T["person"][(y == 1) & T["annotated"]])); n_hid = len(set(T["person"][(T["kind"] == "hidden") & T["annotated"]]))
    out = dict(spec=spec, fit=fit, scope=scope, people=dict(held=n_held, hidden=n_hid), learning_curve=[])
    for n in (5, 10, 15, 20, None):
        aucs = []
        for rep in range(3 if n else 1):                       # other draws of the people
            s, _ = oof_system(T, spec, C, fit, positives, negatives, n_people=n) if n is None else \
                (sum(oof(features(T, part), y, T["person"], fit_mask_of(T, fit), c_of(part, C), seeds=(10 * rep, 10 * rep + 1, 10 * rep + 2),
                         n_people=n) for part in spec.split("|")), None)
            aucs.append(auc(s, T))
        out["learning_curve"].append(dict(people_per_side=n or "all", auc=float(np.mean(aucs))))
        print(f"fitted on {n or 'all'} people of each side: AUC {np.mean(aucs):.3f}", flush=True)
    if scope == "all":
        s, _ = oof_system(T, spec, C, fit, positives, negatives)
        a, lo, hi = auc_ci(s, T)
        rest = {}
        for p in set(T["person"]):
            m = (T["person"] == p) & ~T["annotated"]
            if m.any():
                rest[p] = float(s[m].mean())
        ann = T["annotated"] & np.isin(T["kind"], ["held_clear", "hidden"]) & np.isin(T["person"], list(rest))
        own = s[ann]
        others = np.array([rest[p] for p in T["person"][ann]])
        lab = (T["kind"][ann] == "held_clear").astype(int)
        both = (own + others) / 2
        grp = T["person"][ann]
        ci = lambda v: lib.boot_ci(lambda i: float(roc_auc_score(lab[i], v[i])) if len(set(lab[i])) > 1 else None, grp)
        out["one_clip"] = dict(auc=a, lo=lo, hi=hi)
        out["annotated_clip_people_with_other_clips"] = dict(n=int(ann.sum()), auc=float(roc_auc_score(lab, own)))
        out["mean_of_other_clips"] = dict(auc=float(roc_auc_score(lab, others)), ci=ci(others))
        out["mean_of_all_clips"] = dict(auc=float(roc_auc_score(lab, both)), ci=ci(both))
        safe = (lab == 0) & (T["qdat_wrong"][ann] == 0)
        out["found_above_every_both_correct_hidden"] = dict(one_clip=float((own[lab == 1] > own[safe].max()).mean()),
                                                            mean_of_other_clips=float((others[lab == 1] > others[safe].max()).mean()))
        # how much of the score's variance lies between people (hidden and held separately)
        for k in ("held_clear", "hidden"):
            m = T["kind"] == k
            ppl = T["person"][m]; v = s[m]
            means = {p: v[ppl == p].mean() for p in set(ppl)}
            within = np.mean([(v[i] - means[ppl[i]]) ** 2 for i in range(len(v))])
            out[f"share_of_variance_between_people_{k}"] = float(1 - within / v.var())
        print(json.dumps({k: v for k, v in out.items() if k != "learning_curve"}, indent=1))
    json.dump(out, open(Path(tables) / f"diagnose_{scope}_{spec.replace(':', '-').replace('|', '+')}_{fit}.json", "w"), indent=1)


# ------------------------------------------------------------------ QDAT's label within one kind
def within_auc(score, wrong, groups):
    """AUC of QDAT-wrong against QDAT-correct clips, with a 95% interval over people."""
    def fn(i):
        return float(roc_auc_score(wrong[i], score[i])) if len(set(wrong[i])) > 1 else None
    counts = dict(wrong=int(wrong.sum()), correct=int((1 - wrong).sum()), people=len(set(groups)))
    if len(set(wrong)) < 2:
        return dict(auc=None, lo=None, hi=None, **counts)
    lo, hi = lib.boot_ci(fn, groups)
    return dict(auc=fn(np.arange(len(wrong))), lo=lo, hi=hi, **counts)


def within_scores(T, spec, C=None, kind="held_clear"):
    """Cross-validated scores (people kept apart) of a classifier for QDAT's label among the clips of
    the speakers of one kind.  Every clip has QDAT's label; the kind of a clip that the second
    annotator did not hear is its speaker's."""
    m = (T["kind"] == kind) & (T["qdat_wrong"] >= 0)
    y = T["qdat_wrong"][m].astype(int)
    total = np.zeros(int(m.sum()))
    for part in spec.split("|"):
        sc = oof(features(T, part)[m], y, T["person"][m], np.ones(int(m.sum()), bool), c_of(part, C))
        total += (sc - sc.mean()) / sc.std()
    return m, y, total / len(spec.split("|"))


def within(tables, spec, C=None, kind="held_clear"):
    T = load(tables, "development", "all")
    C = None if C in (None, "None") else float(C)
    m, y, sc = within_scores(T, spec, C, kind)
    ppl = T["person"][m]
    per = {p: y[ppl == p].mean() for p in set(ppl)}
    res = dict(spec=spec, kind=kind, clips=int(m.sum()),
               people=dict(all_wrong=int(sum(v == 1 for v in per.values())), all_correct=int(sum(v == 0 for v in per.values())),
                           mixed=int(sum(0 < v < 1 for v in per.values()))),
               every_clip=within_auc(sc, y, ppl))
    ann = T["annotated"][m]
    res["annotated_clips"] = within_auc(sc[ann], y[ann], ppl[ann])
    # one value per person: the mean score against the majority label (people with one label only)
    one = [(np.mean(sc[ppl == p]), int(per[p])) for p in per if per[p] in (0.0, 1.0)]
    v, lab = np.array([a for a, _ in one]), np.array([b for _, b in one])
    res["per_person_mean"] = within_auc(v, lab, np.arange(len(v)))
    print(json.dumps(res, indent=1))
    json.dump(res, open(Path(tables) / f"within_{kind}_{spec.replace(':', '-').replace('|', '+')}.json", "w"), indent=1)


# ------------------------------------------------------------------ freezing
def frozen_arrays(pipe):
    imp, sc, lr = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    return dict(median=imp.statistics_.astype(np.float64), mean=sc.mean_.astype(np.float64),
                scale=sc.scale_.astype(np.float64), coef=lr.coef_[0].astype(np.float64),
                intercept=np.array(lr.intercept_[0], dtype=np.float64))


def frozen_score(T, name, FJ, FZ):
    """Score of clips under a frozen system, from plain arrays (no fitted object is loaded)."""
    parts = (FJ["systems_within"] if name == "within" else FJ["systems"][name])["parts"]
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
        FJ["systems"][name] = dict(c, parts=parts, limit=r["limit"], note_levels=r["note_levels"],
                                   highest_safe_development=r["highest_safe"],
                                   development={k: r[k] for k in ("auc", "lo", "hi", "auc_with_certified", "recall_at_limit",
                                                                  "recall_above_every_safe", "found_at_note_levels")},
                                   fitted_on=dict(clips=int(fm.sum()), held=int((y[fm] == 1).sum()), other=int((y[fm] == 0).sum()),
                                                  people=len(set(T["person"][fm]))))
        show(r)
    for name in FJ["systems"]:                       # the plain arrays must give what the fitted objects gave
        c = FJ["systems"][name]
        y = roles(T, c["positives"], c["negatives"])
        fm = fit_mask_of(T, c["fit"]) & (y >= 0)
        ref = sum((model(p["C"]).fit(features(T, p["spec"])[fm], y[fm]).decision_function(features(T, p["spec"])) - p["mu"]) / p["sd"]
                  for p in c["parts"]) / len(c["parts"])
        assert np.allclose(ref, frozen_score(T, name, FJ, FZ), atol=1e-6), name
    if cfg.get("within_system"):                     # QDAT's label among held-clear speakers, every clip
        w = cfg["within_system"]
        Ta = T if cfg["scope"] == "all" else load(tables, "development", "all")
        m, y, sc = within_scores(Ta, w["spec"], w.get("C"))
        parts = []
        for i, part in enumerate(w["spec"].split("|")):
            X = features(Ta, part)[m]
            pipe = model(c_of(part, w.get("C"))).fit(X, y)
            for k, v in frozen_arrays(pipe).items():
                FZ[f"within/{i}/{k}"] = v
            d = pipe.decision_function(X)
            parts.append(dict(spec=part, C=c_of(part, w.get("C")), mu=float(d.mean()), sd=float(d.std())))
        FJ["systems_within"] = dict(w, parts=parts, development=within_auc(sc, y, Ta["person"][m]),
                                    fitted_on=dict(clips=int(m.sum()), wrong=int(y.sum()), people=len(set(Ta["person"][m]))))
        print("QDAT's label among held-clear speakers (development, cross-validated):", FJ["systems_within"]["development"])
    cert = T["kind"] == "certified"
    FJ["share_limit_logit"] = limit_from(logit(T["share"][cert]))
    FJ["share_limit"] = float(f"{1 / (1 + np.exp(-FJ['share_limit_logit'])):.3g}")      # three figures, as the module would hold it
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


def like_correct(score, groups, is_ref, idx=None):
    """Share of the scored clips that look like correct readings: twice the share that score below the
    median of the reference readings, at most 1.  (If a set of clips sounded like correct readings, half
    of it would fall below their median; if all of it sounded different, none would.)"""
    w = np.ones(len(score)) if idx is None else np.bincount(idx, minlength=len(score)).astype(float)
    r, m = is_ref & (w > 0), ~is_ref & (w > 0)
    if not r.any() or not m.any():
        return None
    order = np.argsort(score[r])
    cw = np.cumsum(w[r][order])
    med = score[r][order][np.searchsorted(cw, cw[-1] / 2)]
    return float(min(1.0, 2 * (w[m] * (score[m] < med)).sum() / w[m].sum()))


def missed_table(score_all, Ta, missed, ref_score, ref_groups, share_above, c):
    """By the kind of the speaker: how many missed errors, how many score above the flag limit and the note
    levels, and the share that looks like correct readings (with a 95% interval over people)."""
    out = {}
    for k in ("held_clear", "hidden", "short_clear", "all"):
        m = missed & ((Ta["kind"] == k) if k != "all" else np.ones(len(missed), bool))
        d = dict(missed=int(m.sum()), above_flag_limit=int((m & (score_all > c["limit"])).sum()),
                 share_above_its_limit=int((m & share_above).sum()))
        for q, level in c["note_levels"].items():
            d[f"above_{q}"] = int((m & (score_all > level)).sum())
        if m.sum():
            sc = np.concatenate([ref_score, score_all[m]])
            gr = np.concatenate([ref_groups, Ta["person"][m]])
            isref = np.concatenate([np.ones(len(ref_score), bool), np.zeros(int(m.sum()), bool)])
            lo, hi = lib.boot_ci(lambda i: like_correct(sc, gr, isref, i), gr)
            d["like_correct_readings"] = dict(share=like_correct(sc, gr, isref), lo=lo, hi=hi)
        out[k] = d
    return out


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
    kind, ann, sp = Tb["kind"], Tb["annotated"], Tb["person"]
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
    t2["note_levels"] = {}
    for q, level in c["note_levels"].items():
        m = s > level
        t2["note_levels"][q] = dict(level=level, held=rate_ci(m, held, sp), hidden=rate_ci(m, hid, sp),
                                    hidden_both_correct=rate_ci(m, both_ok, sp), certified=rate_ci(m, cert, sp),
                                    short=rate_ci(m, short, sp))
    res["T2"] = t2
    print("T2", json.dumps(t2, indent=1))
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

    # ---- the model's own output: does the plain-noon share tell a held clear noon from a hidden one?
    a, lo, hi = auc_ci(logit(share), Tb)
    res["share_auc_held_vs_hidden"] = dict(auc=a, lo=lo, hi=hi)
    print(f"plain-noon share, held clear against hidden: AUC {a:.3f} ({lo:.2f} to {hi:.2f})")

    # ---- the errors the module says nothing about, every clip of the sealed speakers
    sa = frozen_score(Ta, name, FJ, FZ)
    tier_a = np.array([tiers.get(str(cl), "-") for cl in Ta["clip"]])
    missed = (Ta["qdat_wrong"] == 1) & (tier_a == "ok")
    ref = cert | both_ok                             # readings nobody calls wrong (annotated clips and certified)
    res["missed_errors"] = missed_table(sa, Ta, missed, s[ref], sp[ref], Ta["share"] > lim, c)
    print("errors the module says nothing about (sealed speakers, all clips):", json.dumps(res["missed_errors"], indent=1))
    # the curve the task asks for, with QDAT's label as "error": errors the module says nothing about that
    # a limit would find, against certified readings and learners' correct readings it would flag
    ok_hid = (Ta["qdat_wrong"] == 0) & (Ta["kind"] == "hidden")          # correct by QDAT, speaker heard as hidden
    ok_held = (Ta["qdat_wrong"] == 0) & (Ta["kind"] == "held_clear")     # correct by QDAT, speaker heard with a held clear noon

    def at(t):
        return dict(limit=float(t), missed_errors_found=int((sa[missed] > t).sum()),
                    missed_errors_found_share=float((sa[missed] > t).mean()) if missed.any() else 0.0,
                    certified_flagged=int((s[cert] > t).sum()),
                    correct_clips_of_hidden_speakers_flagged=int((sa[ok_hid] > t).sum()),
                    correct_clips_of_held_speakers_flagged=int((sa[ok_held] > t).sum()))
    rows = [at(t) for t in np.concatenate([[-np.inf], np.sort(np.unique(np.concatenate([sa, s[cert]])))])]
    write_csv(out / "curve_missed_errors.csv", rows)
    res["curve_missed_errors"] = dict(
        missed_errors=int(missed.sum()), certified=int(cert.sum()), correct_clips_of_hidden_speakers=int(ok_hid.sum()),
        correct_clips_of_held_speakers=int(ok_held.sum()), at_the_limit=at(c["limit"]),
        at_note_levels={q: at(level) for q, level in c["note_levels"].items()},
        no_certified_flagged=next(r for r in rows if r["certified_flagged"] == 0),
        no_certified_and_no_correct_hidden_flagged=next(r for r in rows if r["certified_flagged"] == 0
                                                        and r["correct_clips_of_hidden_speakers_flagged"] == 0))
    print("missed errors found against readings flagged:", json.dumps(res["curve_missed_errors"], indent=1))

    # ---- QDAT's label among the held-clear speakers: does anything in the sound follow it?
    hm = (Ta["kind"] == "held_clear") & (Ta["qdat_wrong"] >= 0)
    yw = Ta["qdat_wrong"][hm].astype(int)
    res["qdat_label_within_held_clear"] = dict(t2_score=within_auc(sa[hm], yw, Ta["person"][hm]))
    if "systems_within" in FJ:
        res["qdat_label_within_held_clear"]["fitted_for_it"] = within_auc(frozen_score(Ta, "within", FJ, FZ)[hm], yw, Ta["person"][hm])
        res["qdat_label_within_held_clear"]["development_cross_validated"] = FJ["systems_within"]["development"]
    print("QDAT's label among held-clear speakers:", json.dumps(res["qdat_label_within_held_clear"], indent=1))
    (out / "sealed.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "sealed_scores.npz", clip=Tb["clip"], speaker=sp, kind=kind, score=s, share=share, tier=tier,
                        qdat_wrong=Tb["qdat_wrong"], all_clip=Ta["clip"], all_speaker=Ta["person"], all_kind=Ta["kind"],
                        all_score=sa, all_share=Ta["share"], all_tier=tier_a, all_qdat_wrong=Ta["qdat_wrong"])


def module(tables, which, bench_csv, certified_csv, out):
    """T3 through the module's own code: what module_run.py wrote for the annotated learner clips and the
    certified readings of the development or the sealed speakers, without and with the share rule."""
    import csv
    Tb = load(tables, which, "bench")
    meta = {str(c): (str(k), str(p), int(q)) for c, k, p, q in zip(Tb["clip"], Tb["kind"], Tb["person"], Tb["qdat_wrong"])}
    L = [r for r in csv.DictReader(open(bench_csv, encoding="utf-8")) if r["clip"] in meta and r["mode"] == "teacher"]
    C = [r for r in csv.DictReader(open(certified_csv, encoding="utf-8")) if r["clip"] in meta]
    assert which != "sealed" or not ({meta[r["clip"]][1] for r in L + C} & lib.DEV)
    kind = np.array([meta[r["clip"]][0] for r in L]); person = np.array([meta[r["clip"]][1] for r in L])
    wrong = np.array([meta[r["clip"]][2] for r in L])
    before = np.array([r["before"] or r["status"] for r in L]); after = np.array([r["after"] or r["status"] for r in L])
    new = (after == "flag") & (before != "flag")
    res = dict(learner_clips=len(L), certified_readings=len({r["clip"] for r in C}),
               not_followed=[r["clip"] for r in L + C if r["status"] != "ok"],
               word_not_found=[r["clip"] for r in L + C if r["status"] == "ok" and r["word_found"] != "1"],
               read_with_silence_added=int(sum(r["padded"] == "1" for r in L)),
               by_kind={k: {f"{b} -> {a}": int(((kind == k) & (before == b) & (after == a)).sum())
                            for b in sorted(set(before[kind == k])) for a in sorted(set(after[(kind == k) & (before == b)]))}
                        for k in ("short_clear", "held_clear", "hidden")})
    uns = (kind == "short_clear") & (before == "unsure")
    res["unsure_to_flag"] = rate_ci(after == "flag", uns, person)
    res["short_flagged_before"] = rate_ci(before == "flag", kind == "short_clear", person)
    res["short_flagged_after"] = rate_ci(after == "flag", kind == "short_clear", person)
    res["both_correct_newly_flagged"] = int((new & (kind == "hidden") & (wrong == 0)).sum())
    res["hidden_newly_flagged"] = int((new & (kind == "hidden")).sum())
    res["held_newly_flagged"] = int((new & (kind == "held_clear")).sum())
    res["certified"] = {m: dict(readings=sum(r["mode"] == m for r in C),
                                flagged_by_the_rule=sum(r["mode"] == m and r["after"] == "flag" and r["before"] != "flag" for r in C),
                                flags_of_any_kind_before=sum(int(r["flags_before"] or 0) for r in C if r["mode"] == m),
                                flags_of_any_kind_after=sum(int(r["flags_after"] or 0) for r in C if r["mode"] == m))
                        for m in ("teacher", "learner")}
    res["passes"] = bool(res["certified"]["teacher"]["flagged_by_the_rule"] == 0 and res["certified"]["learner"]["flagged_by_the_rule"] == 0
                         and res["both_correct_newly_flagged"] == 0 and uns.sum() > 0 and res["unsure_to_flag"]["share"] >= 0.5)
    print(json.dumps(res, indent=1))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"module_{which}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "module":
        module(*sys.argv[2:7])
    elif sys.argv[1] == "diagnose":
        diagnose(*sys.argv[2:9])
    elif sys.argv[1] == "within":
        within(*sys.argv[2:6])
    elif sys.argv[1] == "explore":
        explore(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif sys.argv[1] == "freeze":
        freeze(*sys.argv[2:5])
    elif sys.argv[1] == "sealed":
        sealed(*sys.argv[2:7])
