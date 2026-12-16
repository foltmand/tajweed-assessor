"""Each Parselmouth measure on its own, and the model's plain-noon share: medians by kind and the AUC
of held clear against hidden noon, annotated clips of the development speakers.

    python single_measures.py TABLES OUT.csv

AUC above 0.5: higher in a held clear noon.  Interval: 2,000 bootstrap draws over people.
"""
import csv
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import analyse as A
import lib


def main(tables, out):
    T = A.load(tables, "development", "bench")
    kind, person = T["kind"], T["person"]
    held, hidden = kind == "held_clear", kind == "hidden"
    cols = [(str(n), T["measures"][:, i].astype(float)) for i, n in enumerate(T["measure_names"])]
    cols.append(("plain_noon_share", T["share"].astype(float)))
    rows = []
    for name, x in cols:
        use = (held | hidden) & np.isfinite(x)
        y = held.astype(int)
        fn = lambda i, x=x, use=use, y=y: float(roc_auc_score(y[i][use[i]], x[i][use[i]])) if len(set(y[i][use[i]])) > 1 else None
        lo, hi = lib.boot_ci(fn, person)
        med = lambda m: float(np.nanmedian(x[m])) if np.isfinite(x[m]).any() else float("nan")
        rows.append(dict(measure=name, held_clear=med(held), hidden=med(hidden), certified=med(kind == "certified"),
                         short_clear=med(kind == "short_clear"), auc=fn(np.arange(len(x))), lo=lo, hi=hi,
                         clips=int(use.sum())))
    rows.sort(key=lambda r: -abs(r["auc"] - 0.5))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['measure']:30s} held {r['held_clear']:9.3f}  hidden {r['hidden']:9.3f}  certified {r['certified']:9.3f}  "
              f"AUC {r['auc']:.3f} ({r['lo']:.2f} to {r['hi']:.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
