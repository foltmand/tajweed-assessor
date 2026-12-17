"""Agreement on the blind set made by kit.py, once two teachers have returned their labels.

    python kit_kappa.py KIT/_analyst/PRIVATE_key.csv labels_A.csv labels_B.csv [prelabels=PRELABELS.csv]

Prints Cohen's kappa with a 95% bootstrap interval:
  - between the two teachers: the kind (4 classes), error or not, and the verdict (correct / khafi / jali);
  - each teacher against QDAT's label (error or not) and against qdat_bench (kind; clear noon or hidden);
  - each teacher against themselves on the 20 repeats;
and how each teacher judged the clips each of them called a held clear noon, with their answers to the
two general questions.  Repeats are left out of every figure except the repeat agreement.

With prelabels= (prelabel.py anta; docs/PRELABEL_PROTOCOL.md) it adds, without a teacher having seen
any of it: how often each teacher heard what the model pre-labelled, whether each pre-label would have
stood (95% with each teacher and between them), and the model's own call of the kind scored like a
third annotator next to the kappa between the two teachers.
"""
import collections, csv, sys

from tajweed_assessor.validation.kappa import bootstrap_ci, cohen_kappa

KINDS = ["hidden", "short_clear", "held_clear", "other"]
VERDICTS = ["correct", "khafi", "jali"]


def read(path):
    rows = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
    general = {k: v for k, v in rows.items() if k.startswith("g_")}
    return {k: v for k, v in rows.items() if not k.startswith("g_")}, general


def kap(name, a, b, labels):
    pairs = [(x, y) for x, y in zip(a, b) if x in labels and y in labels]
    if len(pairs) < 2:
        print(f"  {name}: too few clips judged by both ({len(pairs)})"); return
    x, y = zip(*pairs)
    lo, hi = bootstrap_ci(x, y, labels)
    agree = sum(p == q for p, q in pairs)
    print(f"  {name}: kappa {cohen_kappa(x, y, labels):.2f} (95% interval {lo:.2f} to {hi:.2f}), agree on {agree} of {len(pairs)}")


def err(v):
    return {"correct": "ok", "khafi": "error", "jali": "error"}.get(v, "")


def clear(k):
    return {"hidden": "hidden", "short_clear": "clear", "held_clear": "clear"}.get(k, "")


def prelabels(pre, first, teachers):
    kind = lambda lab, t: lab.get(t, {}).get("kind", "")
    # judged: the teacher named a kind, except "something else" together with "cannot judge" (a place that cannot
    # be heard).  Any other "something else" is a judgment, and it matches no pre-label.
    judged = lambda lab, t: kind(lab, t) in KINDS and not (kind(lab, t) == "other" and lab.get(t, {}).get("verdict", "") == "cannot_judge")
    said = lambda lab, t: clear(kind(lab, t)) or "other"
    print("\nPRE-LABELS (the model's, never shown to the teachers):", dict(collections.Counter(pre[t]["pre_label"] for t in first)))
    for f, (lab, _) in teachers.items():
        print(f"  {f}:")
        for pl in ("clear", "hidden"):
            ts = [t for t in first if pre[t]["pre_label"] == pl and judged(lab, t)]
            print(f"    pre-label {pl}: the teacher heard a {pl} noon at {sum(said(lab, t) == pl for t in ts)} of {len(ts)} judged clips")
        print("    at the uncertain clips the teacher heard:", dict(collections.Counter(kind(lab, t) for t in first if pre[t]["pre_label"] == "uncertain" and kind(lab, t))))
        kap("the model's call against this teacher, kind", [pre[t]["model_kind"] for t in first], [kind(lab, t) for t in first], KINDS[:3])
        kap("the model's call against this teacher, clear noon or hidden", [clear(pre[t]["model_kind"]) for t in first], [clear(kind(lab, t)) for t in first], ["hidden", "clear"])
    if len(teachers) >= 2:
        (fa, (la, _)), (fb, (lb, _)) = list(teachers.items())[:2]
        for pl in ("clear", "hidden"):
            ts = [t for t in first if pre[t]["pre_label"] == pl and judged(la, t) and judged(lb, t)]
            if not ts:
                continue
            ma, mb = (sum(said(l, t) == pl for t in ts) / len(ts) for l in (la, lb))
            ab = sum(said(la, t) == said(lb, t) for t in ts) / len(ts)
            print(f"  pre-label {pl}, {len(ts)} clips judged by both: matches {ma:.0%} and {mb:.0%}, the teachers agree on {ab:.0%}"
                  f" -> {'would stand' if min(ma, mb, ab) >= 0.95 else 'would not stand'}")
        print("  the model as a second teacher (clips where the model and both teachers gave one of the kinds):")
        for label, f, labels in (("kind", lambda k: k, KINDS[:3]), ("clear noon or hidden", clear, ["hidden", "clear"])):
            ts = [t for t in first if f(kind(la, t)) in labels and f(kind(lb, t)) in labels and f(pre[t]["model_kind"]) in labels]
            kap(f"{label}: the two teachers", [f(kind(la, t)) for t in ts], [f(kind(lb, t)) for t in ts], labels)
            kap(f"{label}: the model and {fa}", [f(pre[t]["model_kind"]) for t in ts], [f(kind(la, t)) for t in ts], labels)
            kap(f"{label}: the model and {fb}", [f(pre[t]["model_kind"]) for t in ts], [f(kind(lb, t)) for t in ts], labels)


def main(key_csv, *label_files):
    pre_file = [f.split("=", 1)[1] for f in label_files if f.startswith("prelabels=")]
    label_files = [f for f in label_files if not f.startswith("prelabels=")]
    key = {r["task_id"]: r for r in csv.DictReader(open(key_csv))}
    first = [t for t, k in key.items() if k["repeat"] != "True"]
    teachers = {f: read(f) for f in label_files}
    for f, (lab, gen) in teachers.items():
        print(f"\n{f}: general questions:", {k: (v["verdict"], v["notes"]) for k, v in gen.items()})
        learners = [t for t in first if key[t]["group"] == "learner"]
        kap("error or not, against QDAT's label", [err(lab.get(t, {}).get("verdict")) for t in learners],
            [{"wrong": "error", "correct": "ok"}[key[t]["qdat_label"]] for t in learners], ["ok", "error"])
        kap("kind, against qdat_bench", [lab.get(t, {}).get("kind", "") for t in learners],
            [key[t]["kind_qdat_bench"] for t in learners], KINDS)
        kap("clear noon or hidden, against qdat_bench", [clear(lab.get(t, {}).get("kind", "")) for t in learners],
            [clear(key[t]["kind_qdat_bench"]) for t in learners], ["hidden", "clear"])
        by_clip = {(key[t]["clip"], key[t]["repeat"]): t for t in key}
        pairs = [(by_clip[(c, "False")], t) for (c, r), t in by_clip.items() if r == "True" and (c, "False") in by_clip]
        kap("own repeats, kind", [lab.get(a, {}).get("kind", "") for a, _ in pairs], [lab.get(b, {}).get("kind", "") for _, b in pairs], KINDS)
        kap("own repeats, error or not", [err(lab.get(a, {}).get("verdict")) for a, _ in pairs],
            [err(lab.get(b, {}).get("verdict")) for _, b in pairs], ["ok", "error"])
        held = collections.Counter(lab[t]["verdict"] for t in first if lab.get(t, {}).get("kind") == "held_clear")
        print("  verdicts on the clips this teacher called a held clear noon:", dict(held))
        cert = collections.Counter((lab.get(t, {}).get("kind", ""), lab.get(t, {}).get("verdict", "")) for t in first if key[t]["group"] == "certified")
        print("  certified readings (kind, verdict):", dict(cert))
    if len(teachers) >= 2:
        (fa, (la, _)), (fb, (lb, _)) = list(teachers.items())[:2]
        print(f"\nbetween {fa} and {fb}:")
        kap("kind", [la.get(t, {}).get("kind", "") for t in first], [lb.get(t, {}).get("kind", "") for t in first], KINDS)
        kap("error or not", [err(la.get(t, {}).get("verdict")) for t in first], [err(lb.get(t, {}).get("verdict")) for t in first], ["ok", "error"])
        kap("verdict", [la.get(t, {}).get("verdict", "") for t in first], [lb.get(t, {}).get("verdict", "") for t in first], VERDICTS)
    if pre_file:
        prelabels({r["task_id"]: r for r in csv.DictReader(open(pre_file[0], encoding="utf-8"))}, first, teachers)


if __name__ == "__main__":
    main(*sys.argv[1:])
