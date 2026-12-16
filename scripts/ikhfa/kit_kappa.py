"""Agreement on the blind set made by kit.py, once two teachers have returned their labels.

    python kit_kappa.py KIT/_analyst/PRIVATE_key.csv labels_A.csv labels_B.csv

Prints Cohen's kappa with a 95% bootstrap interval:
  - between the two teachers: the kind (4 classes), error or not, and the verdict (correct / khafi / jali);
  - each teacher against QDAT's label (error or not) and against qdat_bench (kind; clear noon or hidden);
  - each teacher against themselves on the 20 repeats;
and how each teacher judged the clips each of them called a held clear noon, with their answers to the
two general questions.  Repeats are left out of every figure except the repeat agreement.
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


def main(key_csv, *label_files):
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
        clear = lambda k: {"hidden": "hidden", "short_clear": "clear", "held_clear": "clear"}.get(k, "")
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


if __name__ == "__main__":
    main(*sys.argv[1:])
