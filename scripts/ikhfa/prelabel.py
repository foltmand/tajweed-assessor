"""What the model says about each clip of the teachers' sets before a teacher has heard it.

Rules: docs/PRELABEL_PROTOCOL.md.  Two readings of the nasal, both from the muaalem model alone:
  share  the plain-noon share of the model's written output over the nasal (phonemes.ikhfa_posterior);
  N      a score from layer 4 of the encoder, averaged over the nasal alone: logistic regression
         fitted on the development speakers of the held-noon study («أَنتَ», 5:109), held clear noon
         against hidden noon and certified readings.  It uses neither the vowel before the nasal nor
         the reader's own doubled noon, so it can be computed at any noon.

    python prelabel.py fit TABLES [DIR]              development speakers only -> prelabel_frozen.json / .npz
    python prelabel.py sealed TABLES OUT.json        N on the sealed speakers of the study, once
    python prelabel.py anta TABLES KIT_KEY.csv OUT.csv            the clips of the first set («أَنتَ»)
    python prelabel.py certified OUT.json LAYER.npz [LAYER.npz ...]
                                                     certified readings of the second set's own verses: the gates
    python prelabel.py places KIT_KEY.csv OUT.csv LAYER.npz [LAYER.npz ...]
                                                     the places of a second-part set
LAYER.npz comes from nasal_layer.py.  A pre-label is "clear" (the model wrote a plain noon), "hidden"
(it wrote a hidden noon and N lies below every clear noon of the development speakers) or
"uncertain" (everything else).  Nothing here uses a teacher's label.
"""
import collections, csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
LAYER = 4
C = 0.001                      # as for the layer systems of the study (analyse.c_of)
SHARE_LIMIT = 0.0296           # frozen.json: the limit for «أَنتَ» from certified readings
SHARE_CLEAR = 0.5              # the model's written output is a plain noon outright
GATES = dict(certified_clear_max=0.01, certified_hidden_min=2 / 3, written_clear_called_hidden_max=0.05)


def nasal(T):
    """Layer mean over the nasal alone, from a table of the study (tables.py)."""
    return T["muaalem"][:, LAYER, 1024:2048].astype(np.float64)


def score(X, FJ, FZ):
    X = np.where(np.isfinite(X), X, FZ["median"])
    s = ((X - FZ["mean"]) / FZ["scale"]) @ FZ["coef"] + float(FZ["intercept"])
    return (s - FJ["mu"]) / FJ["sd"]


def frozen(d=HERE):
    return json.loads((Path(d) / "prelabel_frozen.json").read_text()), dict(np.load(Path(d) / "prelabel_frozen.npz"))


def kind_call(share, n, FJ):
    """The model's own reading of the kind, to be scored like a third annotator."""
    if share is not None and np.isfinite(share) and share > SHARE_LIMIT:
        return "short_clear"
    if n is None or not np.isfinite(n):
        return ""
    return "held_clear" if n >= FJ["t_held"] else "hidden"


def pre_label(share, n, FJ):
    """clear / hidden / uncertain: what may stand without a teacher if the audited share bears it out."""
    if share is None or not np.isfinite(share):
        return "uncertain"
    if share >= SHARE_CLEAR:
        return "clear"
    if share <= SHARE_LIMIT and n is not None and np.isfinite(n) and n < FJ["t_hidden"]:
        return "hidden"
    return "uncertain"


def summary(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), min=float(x.min()), q25=float(np.quantile(x, .25)), median=float(np.median(x)),
                q75=float(np.quantile(x, .75)), max=float(x.max())) if len(x) else dict(n=0)


def fit(tables, out=HERE):
    import analyse as A
    D = A.load(tables, "development", "all")
    kind, ann = D["kind"], D["annotated"] | (D["kind"] == "certified")
    y = A.roles(D, "held", "hidden+certified"); fm = A.fit_mask_of(D, "bench")
    X = nasal(D)
    raw = A.oof(X, y, D["person"], fm, C)
    mu, sd = float(raw[fm & (y >= 0)].mean()), float(raw[fm & (y >= 0)].std())
    s = (raw - mu) / sd                                   # cross-validated: no clip is scored by a model that saw its speaker
    held, hid = s[(kind == "held_clear") & ann], s[(kind == "hidden") & ann]
    short, cert = s[(kind == "short_clear") & ann], s[kind == "certified"]
    t_hidden = float(min(held.min(), short.min()))
    cand = np.unique(np.r_[held, hid])
    bal = [(0.5 * ((held >= t).mean() + (hid < t).mean()), -abs(t), t) for t in cand]
    best = max(bal)[2]
    below = cand[cand < best]
    t_held = float((best + below.max()) / 2) if len(below) else float(best)
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(np.r_[np.ones(len(held)), np.zeros(len(hid))], np.r_[held, hid]))
    auc_c = float(roc_auc_score(np.r_[np.ones(len(held)), np.zeros(len(hid) + len(cert))], np.r_[held, hid, cert]))
    import lib
    L = np.where(ann & np.isin(kind, ["held_clear", "hidden"]))[0]
    lo, hi = lib.boot_ci(lambda i: roc_auc_score(kind[L][i] == "held_clear", s[L][i]) if 0 < (kind[L][i] == "held_clear").sum() < len(i) else None,
                         D["person"][L])
    pipe = A.model(C).fit(X[fm & (y >= 0)], y[fm & (y >= 0)])
    FZ = A.frozen_arrays(pipe)
    FJ = dict(what="layer %d of the muaalem encoder, mean over the nasal alone; logistic regression" % LAYER, layer=LAYER, C=C,
              positives="held", negatives="hidden+certified", mu=mu, sd=sd, t_hidden=t_hidden, t_held=t_held,
              share_limit=SHARE_LIMIT, share_clear=SHARE_CLEAR, gates=GATES,
              fitted_on=dict(clips=int((fm & (y >= 0)).sum()), held=int(((y == 1) & fm).sum()), other=int(((y == 0) & fm).sum()),
                             people=int(len(set(D["person"][fm & (y >= 0)])))),
              development=dict(auc_held_against_hidden=auc, lo=lo, hi=hi, auc_with_certified=auc_c,
                               held_clear=summary(held), hidden=summary(hid), short_clear=summary(short), certified=summary(cert),
                               hidden_below_t_hidden=int((hid < t_hidden).sum()), certified_below_t_hidden=int((cert < t_hidden).sum()),
                               held_at_or_above_t_held=int((held >= t_held).sum()), hidden_at_or_above_t_held=int((hid >= t_held).sum()),
                               certified_at_or_above_t_held=int((cert >= t_held).sum())))
    out = Path(out)
    (out / "prelabel_frozen.json").write_text(json.dumps(FJ, indent=1))
    np.savez(out / "prelabel_frozen.npz", **FZ)
    np.savez(out / "prelabel_development_scores.npz", clip=D["clip"], score=s, share=D["share"])
    print(json.dumps({k: v for k, v in FJ.items() if k != "development"}, indent=1))
    print(json.dumps(FJ["development"], indent=1))


def bands(kind, share, n, FJ, mask):
    c = collections.Counter()
    for k, sh, v in zip(kind[mask], share[mask], n[mask]):
        c[f"{k}: {pre_label(sh, v, FJ)}"] += 1
    return dict(sorted(c.items()))


def calls(kind, share, n, FJ, mask):
    c = collections.Counter()
    for k, sh, v in zip(kind[mask], share[mask], n[mask]):
        c[f"{k}: called {kind_call(sh, v, FJ)}"] += 1
    return dict(sorted(c.items()))


def sealed(tables, out):
    import analyse as A, lib
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    FJ, FZ = frozen()
    S = A.load(tables, "sealed", "all")
    kind, ann = S["kind"], S["annotated"] | (S["kind"] == "certified")
    n = score(nasal(S), FJ, FZ); share = S["share"]
    L = np.where(ann & np.isin(kind, ["held_clear", "hidden"]))[0]
    auc = float(roc_auc_score(kind[L] == "held_clear", n[L]))
    lo, hi = lib.boot_ci(lambda i: roc_auc_score(kind[L][i] == "held_clear", n[L][i]) if 0 < (kind[L][i] == "held_clear").sum() < len(i) else None,
                         S["person"][L])
    A3 = np.where(ann & (kind != "certified"))[0]
    call = np.array([kind_call(sh, v, FJ) for sh, v in zip(share[A3], n[A3])])
    clear = lambda a: np.where(a == "hidden", "hidden", "clear")
    k3 = float(cohen_kappa_score(kind[A3], call)); k2 = float(cohen_kappa_score(clear(kind[A3]), clear(call)))
    b3 = lib.boot_ci(lambda i: cohen_kappa_score(kind[A3][i], call[i]), S["person"][A3])
    b2 = lib.boot_ci(lambda i: cohen_kappa_score(clear(kind[A3][i]), clear(call[i])), S["person"][A3])
    pl = np.array([pre_label(sh, v, FJ) for sh, v in zip(share[A3], n[A3])])
    right = {"clear": "clear", "hidden": "hidden"}
    conf = pl != "uncertain"
    agree = int(sum(right[p] == c for p, c in zip(pl[conf], clear(kind[A3])[conf])))
    res = dict(note="N scored once on the sealed speakers of the held-noon study, after prelabel_frozen.json was pushed.  "
                    "These speakers had been scored before with the systems A, B and M of that study.",
               auc_held_against_hidden=auc, lo=lo, hi=hi,
               annotated_learner_clips=int(len(A3)), kappa_kind_against_qdat_bench=dict(kappa=k3, lo=b3[0], hi=b3[1], agree=int((kind[A3] == call).sum())),
               kappa_clear_or_hidden_against_qdat_bench=dict(kappa=k2, lo=b2[0], hi=b2[1], agree=int((clear(kind[A3]) == clear(call)).sum())),
               calls=calls(kind, share, n, FJ, ann), pre_labels=bands(kind, share, n, FJ, ann),
               confident=dict(clips=int(conf.sum()), of=int(len(A3)), agree_with_qdat_bench=agree),
               scores={k: summary(n[(kind == k) & ann]) for k in ("held_clear", "hidden", "short_clear", "certified")})
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def anta(tables, key_csv, out):
    """Pre-labels for the clips of the first set: cross-validated N for development speakers, frozen N for the sealed ones."""
    import analyse as A
    FJ, FZ = frozen()
    dev = np.load(HERE / "prelabel_development_scores.npz")
    S = A.load(tables, "sealed", "all")
    val = {str(c): (float(s), float(sh)) for c, s, sh in zip(dev["clip"], dev["score"], dev["share"])}
    val.update({str(c): (float(s), float(sh)) for c, s, sh in zip(S["clip"], score(nasal(S), FJ, FZ), S["share"])})
    rows, miss = [], 0
    for k in csv.DictReader(open(key_csv, encoding="utf-8")):
        n, sh = val.get(k["clip"], (None, None))
        miss += n is None
        rows.append(dict(task_id=k["task_id"], plain_noon_share="" if sh is None else f"{sh:.6g}", n_score="" if n is None else f"{n:.4f}",
                         model_kind=kind_call(sh, n, FJ) if n is not None else "", pre_label=pre_label(sh, n, FJ) if n is not None else "uncertain"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "clips,", miss, "without a score |", dict(collections.Counter(r["pre_label"] for r in rows)), "|", dict(collections.Counter(r["model_kind"] for r in rows)))


def load_layers(files):
    out = collections.defaultdict(list)
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def certified(out, *files):
    """Certified readings of the second set's own verses: does the model write a clear noon there, and where does N put them?"""
    FJ, FZ = frozen()
    Z = load_layers(files)
    ta = Z["next"] == "t"
    n = score(Z["nasal"].astype(np.float64), FJ, FZ); share = Z["share"]
    res = dict(gates=GATES, t_hidden=FJ["t_hidden"])
    for riw in sorted(set(Z["dialect"])):
        m = ta & (Z["dialect"] == riw)
        pl = np.array([pre_label(sh, v, FJ) for sh, v in zip(share[m], n[m])])
        res[str(riw)] = dict(readers=int(len(set(Z["speaker"][m]))), recordings=int(len(set(Z["recording"][m]))), places=int(m.sum()),
                             share_clear=int((share[m] >= SHARE_CLEAR).sum()), share_above_limit=int((share[m] > SHARE_LIMIT).sum()),
                             highest_share=float(share[m].max()) if m.any() else None,
                             pre_labels=dict(collections.Counter(pl)), n=summary(n[m]),
                             per_reader={str(r): dict(places=int((m & (Z["speaker"] == r)).sum()),
                                                      hidden=int(sum(pre_label(sh, v, FJ) == "hidden" for sh, v in zip(share[m & (Z["speaker"] == r)], n[m & (Z["speaker"] == r)]))),
                                                      clear=int((share[m & (Z["speaker"] == r)] >= SHARE_CLEAR).sum()))
                                         for r in sorted(set(Z["speaker"][m]))})
        if m.any():
            res[str(riw)].update(gate_clear_holds=bool((share[m] >= SHARE_CLEAR).mean() <= GATES["certified_clear_max"]),
                                 gate_hidden_holds=bool((pl == "hidden").mean() >= GATES["certified_hidden_min"]))
    other = ~ta
    res["other_letters_after_the_noon"] = dict(places=int(other.sum()), share_clear=int((share[other] >= SHARE_CLEAR).sum()))
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


def places(key_csv, out, *files):
    FJ, FZ = frozen()
    Z = load_layers(files)
    n = score(Z["nasal"].astype(np.float64), FJ, FZ)
    at = {(str(f), int(w)): i for i, (f, w) in enumerate(zip(Z["recording"], Z["word"]))}
    rows, miss, repeats = [], 0, set()
    for k in csv.DictReader(open(key_csv, encoding="utf-8")):
        i = at.get((k["file"], int(k["word_index"])))
        sh = float(k["plain_noon_share"]) if k["plain_noon_share"] else None
        v = None if i is None else float(n[i])
        miss += i is None
        rows.append(dict(task_id=k["task_id"], plain_noon_share="" if sh is None else f"{sh:.6g}", n_score="" if v is None else f"{v:.4f}",
                         model_kind=kind_call(sh, v, FJ) if sh is not None else "", pre_label=pre_label(sh, v, FJ)))
        if k.get("repeat") == "True":
            repeats.add(k["task_id"])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    c = collections.Counter(r["pre_label"] for r in rows)
    wrote = [r for r in rows if r["plain_noon_share"] and float(r["plain_noon_share"]) >= SHARE_CLEAR and r["n_score"]
             and r["task_id"] not in repeats]                      # each place once: a repeat is a second clip of a place
    low = sum(float(r["n_score"]) < FJ["t_hidden"] for r in wrote)
    print(len(rows), "tasks,", miss, "without a layer score |", dict(c))
    print(f"places where the model wrote a plain noon with N below the hidden line: {low} of {len(wrote)}"
          f" (gate: at most {GATES['written_clear_called_hidden_max']:.0%}) -> {'holds' if wrote and low / len(wrote) <= GATES['written_clear_called_hidden_max'] else 'fails'}")


if __name__ == "__main__":
    {"fit": fit, "sealed": sealed, "anta": anta, "certified": certified, "places": places}[sys.argv[1]](*sys.argv[2:])
