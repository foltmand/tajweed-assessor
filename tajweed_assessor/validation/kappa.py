"""Agreement statistics for the teacher validation.

* Cohen's kappa for every rule, for every pair of teachers and for the system
  against each teacher (and against the teachers' consensus).
* Percentile bootstrap 95 % confidence intervals (resampling items).
* Fleiss' kappa when 3+ teachers label the same items.
* A rule "fails to reach agreement" when system-vs-teacher kappa (mean over
  teachers) is below the threshold (default 0.61, the bottom of Landis & Koch's
  "substantial" band), or when the teachers themselves disagree (teacher-pair
  kappa below the threshold) -- in which case the rule cannot be validated
  until the protocol is tightened.

Labels: "correct", "khafi", "jali" (and "cannot_judge", which is dropped).
Kappa is computed on the 3-class labels and on the binary collapse
(correct vs error).  A teacher's "other_route" (sound in another route of Hafs,
not in the Shatibiyyah) counts as "correct" unless told otherwise, because the
system is asked whether something is a mistake, not which route was read.

The system gives three verdicts: flag, unsure, pass.  Its label for an unsure
finding is "correct" (it did not flag); the report is printed a second time with
unsure counted as the error it would have been, so both readings are on record.
"""
from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLASSES = ("correct", "khafi", "jali")


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = CLASSES) -> float:
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        return float("nan")
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / n ** 2
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1 - pe))


def fleiss_kappa(table: np.ndarray) -> float:
    """table[i, j] = number of raters putting item i in class j (equal raters per item)."""
    n = table.sum(1)
    if not np.all(n == n[0]) or n[0] < 2:
        raise ValueError("Fleiss' kappa needs the same number (>=2) of raters per item")
    r = n[0]
    p_j = table.sum(0) / table.sum()
    p_i = (np.sum(table * (table - 1), 1)) / (r * (r - 1))
    pbar, pe = p_i.mean(), np.sum(p_j ** 2)
    return float((pbar - pe) / (1 - pe)) if pe < 1 else 1.0


def bootstrap_ci(a, b, labels=CLASSES, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2:
        return float("nan"), float("nan")
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        k = cohen_kappa(a[i], b[i], labels)
        if np.isfinite(k):
            ks.append(k)
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def binary(labels: Sequence[str]) -> List[str]:
    return ["correct" if l == "correct" else "error" for l in labels]


@dataclass
class PairResult:
    a: str
    b: str
    n: int
    kappa: float
    ci: Tuple[float, float]
    kappa_binary: float


@dataclass
class RuleResult:
    rule_id: str
    n_items: int
    teacher_pairs: List[PairResult]
    system_vs_teacher: List[PairResult]
    system_vs_consensus: Optional[PairResult]
    fleiss: Optional[float]
    passes: bool
    reason: str = ""
    tested: bool = True          # False: too few items, or no teacher marked an error (kappa says nothing)


OTHER_ROUTE = "other_route"


def read_labels(path, other_route: Optional[str] = "correct", raw: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """CSV with columns task_id,label[,notes].  ``other_route``: the class a teacher's
    "other_route" label is counted as ("correct", "khafi"), or None to leave those tasks out.
    ``raw``, when given, receives every non-empty label as written."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip().lower()
            tid = (row.get("task_id") or "").strip()
            if raw is not None and lab:
                raw[tid] = lab
            if lab == OTHER_ROUTE:
                lab = other_route
            if lab in CLASSES:
                out[tid] = lab
    return out


def _pair(name_a, name_b, la: Dict[str, str], lb: Dict[str, str], items: Sequence[str]) -> Optional[PairResult]:
    common = [t for t in items if t in la and t in lb]
    if len(common) < 2:
        return None
    a = [la[t] for t in common]
    b = [lb[t] for t in common]
    return PairResult(name_a, name_b, len(common), cohen_kappa(a, b), bootstrap_ci(a, b),
                      cohen_kappa(binary(a), binary(b), ("correct", "error")))


def consensus(teachers: Dict[str, Dict[str, str]], items: Sequence[str]) -> Dict[str, str]:
    """Majority label; ties resolved to the more severe label only if all teachers flagged an error."""
    out = {}
    order = {"correct": 0, "khafi": 1, "jali": 2}
    for t in items:
        labs = [lab[t] for lab in teachers.values() if t in lab]
        if len(labs) < 2:
            continue
        counts = defaultdict(int)
        for l in labs:
            counts[l] += 1
        top = max(counts.values())
        winners = [l for l, c in counts.items() if c == top]
        if len(winners) == 1:
            out[t] = winners[0]
        elif "correct" not in winners:
            out[t] = max(winners, key=order.get)
        # an unresolved correct/error tie is left out of the consensus
    return out


MIN_ITEMS = 10


def agreement_report(task_rules: Dict[str, str], teachers: Dict[str, Dict[str, str]],
                     system: Optional[Dict[str, str]] = None, threshold: float = 0.61,
                     min_items: int = MIN_ITEMS) -> List[RuleResult]:
    """task_rules: task_id -> rule_id (from the private key file).

    A rule is "not tested" (neither passes nor fails) when fewer than ``min_items`` of its
    items carry two teachers' labels, or when no teacher marked any of them wrong: kappa on
    items that are all correct says nothing about whether errors would be agreed on."""
    by_rule = defaultdict(list)
    for t, r in task_rules.items():
        by_rule[r].append(t)
    results = []
    names = sorted(teachers)
    for rule, items in sorted(by_rule.items()):
        pairs = [p for a, b in itertools.combinations(names, 2)
                 if (p := _pair(a, b, teachers[a], teachers[b], items))]
        sys_pairs, cons_pair = [], None
        if system is not None:
            sys_pairs = [p for n in names if (p := _pair("system", n, system, teachers[n], items))]
            cons = consensus(teachers, items)
            cons_pair = _pair("system", "consensus", system, cons, items)
        fl = None
        if len(names) >= 3:
            full = [t for t in items if all(t in teachers[n] for n in names)]
            if full:
                tab = np.array([[sum(teachers[n][t] == c for n in names) for c in CLASSES] for t in full])
                fl = fleiss_kappa(tab)
        reason = ""
        teacher_k = np.nanmean([p.kappa for p in pairs]) if pairs else float("nan")
        sys_k = np.nanmean([p.kappa for p in sys_pairs]) if sys_pairs else float("nan")
        both = [t for t in items if sum(t in teachers[n] for n in names) >= 2]
        marked = sum(teachers[n][t] != "correct" for n in names for t in items if t in teachers[n])
        tested = True
        if not pairs:
            reason = "fewer than 2 teachers labelled this rule"
        elif len(both) < min_items:
            reason, tested = f"only {len(both)} items with two teachers' labels", False
        elif marked == 0:
            reason, tested = "no teacher marked an error in this rule", False
        elif teacher_k < threshold:
            reason = f"teachers disagree with each other (kappa {teacher_k:.2f})"
        elif system is not None and not sys_pairs:
            reason = "no system labels"
        elif system is not None and sys_k < threshold:
            reason = f"system vs teachers kappa {sys_k:.2f} < {threshold}"
        results.append(RuleResult(rule, len(items), pairs, sys_pairs, cons_pair, fl, reason == "", reason, tested))
    return results


def format_report(results: List[RuleResult], threshold: float = 0.61) -> str:
    lines = [f"Per-rule Cohen's kappa (threshold {threshold})", ""]
    lines.append(f"{'rule':38s} {'n':>4s} {'teacher-teacher':>16s} {'system-teacher':>15s}  result")
    for r in results:
        tt = np.nanmean([p.kappa for p in r.teacher_pairs]) if r.teacher_pairs else float("nan")
        st = np.nanmean([p.kappa for p in r.system_vs_teacher]) if r.system_vs_teacher else float("nan")
        lines.append(f"{r.rule_id:38s} {r.n_items:4d} {tt:16.2f} {st:15.2f}  "
                     + ("PASS" if r.passes else (f"FAIL: {r.reason}" if r.tested else f"NOT TESTED: {r.reason}")))
    failing = [r.rule_id for r in results if not r.passes and r.tested]
    untested = [r.rule_id for r in results if not r.tested]
    lines += ["", "Rules that fail to reach agreement with the teachers: "
              + (", ".join(failing) if failing else "none")]
    if untested:
        lines += ["Rules that could not be tested (too few items, or no errors among them): " + ", ".join(untested)]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Per-rule kappa from blind teacher labels")
    ap.add_argument("--key", required=True, help="private key CSV from export (task_id,rule_id,...)")
    ap.add_argument("--teacher", action="append", required=True, help="name=labels.csv (repeat, >=2)")
    ap.add_argument("--system", help="system labels CSV (task_id,label[,verdict,unsure_lahn])")
    ap.add_argument("--threshold", type=float, default=0.61)
    ap.add_argument("--other-route", choices=["correct", "khafi", "drop"], default="correct",
                    help="how a teacher's 'other_route' label is counted")
    ap.add_argument("--json", help="write full results here")
    a = ap.parse_args(argv)
    with open(a.key, newline="", encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    # repeated tasks measure each teacher against themselves; they stay out of the per-rule kappa
    task_rules = {r["task_id"]: r["rule_id"] for r in key if not r.get("repeat_of")}
    repeats = [(r["task_id"], r["repeat_of"]) for r in key if r.get("repeat_of")]
    other = None if a.other_route == "drop" else a.other_route
    teachers, raw = {}, {}
    for spec in a.teacher:
        name, path = spec.split("=", 1)
        raw[name] = {}
        teachers[name] = read_labels(path, other, raw[name])
    for n, lab in sorted(raw.items()):
        todo = [t for t in task_rules if t not in lab]
        print(f"{n}: {len(lab)} labels, {sum(v == 'cannot_judge' for v in lab.values())} cannot_judge, "
              f"{sum(v == OTHER_ROUTE for v in lab.values())} other_route, {len(todo)} tasks without a label")
    routes = defaultdict(int)
    for n, lab in raw.items():
        for t, v in lab.items():
            if v == OTHER_ROUTE and t in task_rules:
                routes[(task_rules[t], n)] += 1
    if routes:
        print(f"'other_route' labels (counted as {a.other_route}): "
              + ", ".join(f"{r} {n}={c}" for (r, n), c in sorted(routes.items())))
    system, verdict, unsure_lahn = None, {}, {}
    if a.system:
        system = read_labels(a.system)
        with open(a.system, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                verdict[r["task_id"]] = r.get("verdict", "")
                unsure_lahn[r["task_id"]] = r.get("unsure_lahn", "")
    print()
    res = agreement_report(task_rules, teachers, system, a.threshold)
    print(format_report(res, a.threshold))
    res_unsure = None
    if system is not None and any(v == "unsure" for v in verdict.values()):
        strict = {t: (unsure_lahn.get(t) if verdict.get(t) == "unsure" and unsure_lahn.get(t) in CLASSES
                      else ("khafi" if verdict.get(t) == "unsure" else lab)) for t, lab in system.items()}
        res_unsure = agreement_report(task_rules, teachers, strict, a.threshold)
        print("\nThe same, with the system's 'unsure' findings counted as errors")
        print(format_report(res_unsure, a.threshold))
    if repeats:
        print("\nSelf-agreement on repeated clips (binary correct/error kappa, n):")
        for n, lab in sorted(teachers.items()):
            pr = [(lab[x], lab[y]) for x, y in repeats if x in lab and y in lab]
            if len(pr) >= 2:
                k = cohen_kappa(binary([p[0] for p in pr]), binary([p[1] for p in pr]), ("correct", "error"))
                print(f"  {n}: {k:.2f} (n={len(pr)})")
    if system is not None:
        cons = consensus(teachers, list(task_rules))
        print("\nTeacher consensus by system verdict (flag / unsure / pass):")
        for v in ("flag", "unsure", "pass"):
            ts = [t for t in cons if verdict.get(t) == v]
            if ts:
                err = sum(cons[t] != "correct" for t in ts)
                print(f"  {v:6s} n={len(ts):4d}  teachers call it an error: {err / len(ts):.0%}")
    if a.json:
        out = {"unsure_as_correct": [asdict(r) for r in res]}
        if res_unsure is not None:
            out["unsure_as_error"] = [asdict(r) for r in res_unsure]
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
