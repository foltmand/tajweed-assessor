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
(correct vs error).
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


def read_labels(path) -> Dict[str, str]:
    """CSV with columns task_id,label[,notes]."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip().lower()
            if lab in CLASSES:
                out[row["task_id"].strip()] = lab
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


def agreement_report(task_rules: Dict[str, str], teachers: Dict[str, Dict[str, str]],
                     system: Optional[Dict[str, str]] = None, threshold: float = 0.61) -> List[RuleResult]:
    """task_rules: task_id -> rule_id (from the private key file)."""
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
        if not pairs:
            reason = "fewer than 2 teachers labelled this rule"
        elif teacher_k < threshold:
            reason = f"teachers disagree with each other (kappa {teacher_k:.2f})"
        elif system is not None and not sys_pairs:
            reason = "no system labels"
        elif system is not None and sys_k < threshold:
            reason = f"system vs teachers kappa {sys_k:.2f} < {threshold}"
        results.append(RuleResult(rule, len(items), pairs, sys_pairs, cons_pair, fl, reason == "", reason))
    return results


def format_report(results: List[RuleResult], threshold: float = 0.61) -> str:
    lines = [f"Per-rule Cohen's kappa (threshold {threshold})", ""]
    lines.append(f"{'rule':38s} {'n':>4s} {'teacher-teacher':>16s} {'system-teacher':>15s}  result")
    for r in results:
        tt = np.nanmean([p.kappa for p in r.teacher_pairs]) if r.teacher_pairs else float("nan")
        st = np.nanmean([p.kappa for p in r.system_vs_teacher]) if r.system_vs_teacher else float("nan")
        lines.append(f"{r.rule_id:38s} {r.n_items:4d} {tt:16.2f} {st:15.2f}  "
                     + ("PASS" if r.passes else f"FAIL: {r.reason}"))
    failing = [r.rule_id for r in results if not r.passes]
    lines += ["", "Rules that fail to reach agreement with the teachers: "
              + (", ".join(failing) if failing else "none")]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Per-rule kappa from blind teacher labels")
    ap.add_argument("--key", required=True, help="private key CSV from export (task_id,rule_id,...)")
    ap.add_argument("--teacher", action="append", required=True, help="name=labels.csv (repeat, >=2)")
    ap.add_argument("--system", help="system labels CSV (task_id,label)")
    ap.add_argument("--threshold", type=float, default=0.61)
    ap.add_argument("--json", help="write full results here")
    a = ap.parse_args(argv)
    with open(a.key, newline="", encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    # repeated tasks measure each teacher against themselves; they stay out of the per-rule kappa
    task_rules = {r["task_id"]: r["rule_id"] for r in key if not r.get("repeat_of")}
    repeats = [(r["task_id"], r["repeat_of"]) for r in key if r.get("repeat_of")]
    teachers = {}
    for spec in a.teacher:
        name, path = spec.split("=", 1)
        teachers[name] = read_labels(path)
    system = read_labels(a.system) if a.system else None
    res = agreement_report(task_rules, teachers, system, a.threshold)
    print(format_report(res, a.threshold))
    if repeats:
        print("\nSelf-agreement on repeated clips (binary correct/error kappa, n):")
        for n, lab in sorted(teachers.items()):
            pr = [(lab[x], lab[y]) for x, y in repeats if x in lab and y in lab]
            if len(pr) >= 2:
                k = cohen_kappa(binary([p[0] for p in pr]), binary([p[1] for p in pr]), ("correct", "error"))
                print(f"  {n}: {k:.2f} (n={len(pr)})")
    if system is not None and a.system:
        verdict = {}
        with open(a.system, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                verdict[r["task_id"]] = r.get("verdict", "")
        cons = consensus(teachers, list(task_rules))
        print("\nTeacher consensus by system verdict (flag / unsure / pass):")
        for v in ("flag", "unsure", "pass"):
            ts = [t for t in cons if verdict.get(t) == v]
            if ts:
                err = sum(cons[t] != "correct" for t in ts)
                print(f"  {v:6s} n={len(ts):4d}  teachers call it an error: {err / len(ts):.0%}")
    if a.json:
        Path(a.json).write_text(json.dumps([asdict(r) for r in res], indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
