"""Read the labels the teachers return for the second part of the blind set (kit2.py).

    python kit2_score.py KIT/_analyst/PRIVATE_key.csv labels2_A.csv [labels2_B.csv ...]
Several files of one teacher (first and second set) may be given joined by a plus sign: A1.csv+A2.csv.

For each teacher: how the places were heard; the teacher against themselves on the repeats; what the
teacher heard where the module flagged, was unsure, said nothing or could not follow the recording
(those clips are whole recordings); how well the model's plain-noon share separates the clear noons
the teacher heard from the hidden ones; and, per reader, how often the teacher ticked "another
riwayah" against what riwayah.py made of the heard script.  Between two teachers: Cohen's kappa on
the kind, on error or not, and on the verdict.  Intervals are 95% bootstrap intervals over readers,
because a reader's clips are alike; clips with no reader id count as one reader.  Repeats are used
for the repeat agreement only.

When the key holds the model's pre-labels (kit2.py --prelabels), the lines of
docs/PRELABEL_PROTOCOL.md follow: for each pre-label, how often each teacher heard what the model
said, on the first set and on the places of the second page that were kept as a check; whether the
pre-label stands (each teacher matches it on at least 95% of the places both judged, and the two
teachers agree with each other on at least 95% of them); what the teachers heard at the uncertain
places; and the model's own call scored like a third annotator next to the kappa between the teachers.
"""
import collections, csv, sys
import numpy as np
from sklearn.metrics import roc_auc_score

from lib import boot_ci
from tajweed_assessor.validation.kappa import cohen_kappa

KINDS = ["hidden", "short_clear", "held_clear", "other"]
VERDICTS = ["correct", "khafi", "jali"]
CLEAR = {"hidden": "hidden", "short_clear": "clear", "held_clear": "clear"}
ERR = {"correct": "ok", "khafi": "error", "jali": "error"}


def read(spec):
    rows = {}
    for path in spec.split("+"):
        rows.update({r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))})
    return rows


def kap(name, tasks, a, b, labels, readers):
    keep = [i for i, t in enumerate(tasks) if a[i] in labels and b[i] in labels]
    if len(keep) < 2:
        print(f"  {name}: too few clips judged by both ({len(keep)})"); return
    x, y, g = np.array([a[i] for i in keep]), np.array([b[i] for i in keep]), [readers[tasks[i]] for i in keep]
    lo, hi = boot_ci(lambda idx: cohen_kappa(x[idx], y[idx], labels), g)
    print(f"  {name}: kappa {cohen_kappa(x, y, labels):.2f} (95% interval {lo:.2f} to {hi:.2f}), agree on {int((x == y).sum())} of {len(keep)}")


STANDS_AT = 0.95                         # docs/PRELABEL_PROTOCOL.md, section 6
HEARD = {"clear": "clear", "hidden": "hidden"}


def rate(name, hits, readers_of):
    """Share of True in hits with an interval over readers."""
    hits = np.array(hits, bool)
    if not len(hits):
        print(f"    {name}: no places"); return None
    if len(set(readers_of)) > 1:
        lo, hi = boot_ci(lambda idx: hits[idx].mean(), readers_of)
        tail = f"(95% interval {lo:.0%} to {hi:.0%}), {len(set(readers_of))} readers"
    else:
        tail = "(one reader, so no interval)"
    print(f"    {name}: {int(hits.sum())} of {len(hits)}, {hits.mean():.0%} {tail}")
    return float(hits.mean())


def prelabels(key, first, readers, teachers):
    get = lambda lab, t, col: (lab.get(t) or {}).get(col, "")
    heard = lambda lab, t: CLEAR.get(get(lab, t, "kind"), "")
    # judged: the teacher named a kind.  The one exception is "something else" together with "cannot judge",
    # which the instructions reserve for a place that is missing from the clip or cut off.  Any other
    # "something else" is a judgment, and it matches no pre-label.
    judged = lambda lab, t: get(lab, t, "kind") in KINDS and not (get(lab, t, "kind") == "other" and get(lab, t, "verdict") == "cannot_judge")
    said = lambda lab, t: CLEAR.get(get(lab, t, "kind"), "other")
    print("\nPRE-LABELS (the model's, never shown to the teachers)")
    held_back = [t for t in first if key[t].get("teachers_page") == "more-rest"]
    print(f"  places held back from the teachers: {len(held_back)} of {len(first)}:", dict(collections.Counter(key[t]["pre_label"] for t in held_back)))
    for name, lab in teachers.items():
        print(f"\n  {name}:")
        for pl in ("clear", "hidden"):
            ts = [t for t in first if key[t]["pre_label"] == pl and judged(lab, t)]
            print(f"   pre-label {pl}: the teacher heard a {HEARD[pl]} noon at")
            rate("all judged places", [heard(lab, t) == HEARD[pl] for t in ts], [readers[t] for t in ts])
            for pg, label in (("first", "first set"), ("more", "second page, kept as a check"), ("more-rest", "page held back, if it was sent")):
                sub = [t for t in ts if key[t].get("teachers_page") == pg]
                if sub:
                    rate(label, [heard(lab, t) == HEARD[pl] for t in sub], [readers[t] for t in sub])
            for call in sorted({key[t]["reader_riwayah_call"] for t in ts}):
                sub = [t for t in ts if key[t]["reader_riwayah_call"] == call]
                rate(f"readers called '{call or 'no call'}'", [heard(lab, t) == HEARD[pl] for t in sub], [readers[t] for t in sub])
            other = sum(get(lab, t, "kind") == "other" for t in ts)
            cannot = sum(key[t]["pre_label"] == pl and get(lab, t, "kind") in KINDS and not judged(lab, t) for t in first)
            if other or cannot:
                print(f"    of these, answered 'something else' (counted as not matching): {other}; left out as 'something else' with 'cannot judge': {cannot}")
        unc = collections.Counter(get(lab, t, "kind") for t in first if key[t]["pre_label"] == "uncertain" and get(lab, t, "kind"))
        print("   at the uncertain places the teacher heard:", dict(unc))
        model = lambda t: key[t].get("model_kind", "")
        ts = [t for t in first if get(lab, t, "kind")]
        kap("the model's call against this teacher, kind", ts, [model(t) for t in ts], [get(lab, t, "kind") for t in ts], KINDS[:3], readers)
        kap("the model's call against this teacher, clear noon or hidden", ts, [CLEAR.get(model(t), "") for t in ts], [heard(lab, t) for t in ts], ["hidden", "clear"], readers)
    if len(teachers) >= 2:
        (na, la), (nb, lb) = list(teachers.items())[:2]
        print(f"\n  does a pre-label stand? (places both teachers judged; line: {STANDS_AT:.0%} with each teacher and between them)")
        for pl in ("clear", "hidden"):
            ts = [t for t in first if key[t]["pre_label"] == pl and judged(la, t) and judged(lb, t)]
            if not ts:
                print(f"   pre-label {pl}: no place judged by both"); continue
            print(f"   pre-label {pl}:")
            g = [readers[t] for t in ts]
            ma = rate(f"{na} matches", [heard(la, t) == HEARD[pl] for t in ts], g)
            mb = rate(f"{nb} matches", [heard(lb, t) == HEARD[pl] for t in ts], g)
            ab = rate("the two teachers agree", [said(la, t) == said(lb, t) for t in ts], g)
            stands = min(ma, mb) >= STANDS_AT and ab >= STANDS_AT
            print(f"    -> the pre-label {pl} {'STANDS' if stands else 'DOES NOT STAND'}"
                  + ("" if stands else ": its places on the page held back go to the teachers"))
        both = [t for t in first if get(la, t, "kind") and get(lb, t, "kind")]
        print("\n  the model as a second teacher (places both teachers judged):")
        for label, f, labels in (("kind", lambda lab, t: get(lab, t, "kind"), KINDS[:3]), ("clear noon or hidden", heard, ["hidden", "clear"])):
            fm = (lambda t: key[t].get("model_kind", "")) if label == "kind" else (lambda t: CLEAR.get(key[t].get("model_kind", ""), ""))
            keep = [t for t in both if f(la, t) in labels and f(lb, t) in labels and fm(t) in labels]
            if len(keep) < 2:
                print(f"   {label}: too few places"); continue
            kap(f"{label}: the two teachers", keep, [f(la, t) for t in keep], [f(lb, t) for t in keep], labels, readers)
            kap(f"{label}: the model and {na}", keep, [fm(t) for t in keep], [f(la, t) for t in keep], labels, readers)
            kap(f"{label}: the model and {nb}", keep, [fm(t) for t in keep], [f(lb, t) for t in keep], labels, readers)


def main(key_csv, *specs):
    key = {r["task_id"]: r for r in csv.DictReader(open(key_csv, encoding="utf-8"))}
    readers = {t: k["speaker"] for t, k in key.items()}
    first = [t for t, k in key.items() if k["repeat"] != "True"]
    teachers = {s: read(s) for s in specs}
    for name, lab in teachers.items():
        get = lambda t, col: (lab.get(t) or {}).get(col, "")
        done = [t for t in first if get(t, "kind") or get(t, "verdict")]
        print(f"\n{name}: {len(done)} of {len(first)} places judged, from {len({readers[t] for t in done})} readers")
        print("  kind:", dict(collections.Counter(get(t, "kind") for t in done)))
        print("  verdict:", dict(collections.Counter(get(t, "verdict") for t in done)))
        for page in ("first", "more"):
            n, of = sum(key[t]["page"] == page for t in done), sum(key[t]["page"] == page for t in first)
            sent = sum(key[t]["page"] == page and key[t].get("teachers_page", page) == page for t in first)
            if of:
                print(f"  {page} set: {n} of {of} judged" + (f" ({sent} were on the teachers' page)" if sent != of else ""))
        where = {(k["file"], k["word_index"]): t for t, k in key.items() if k["repeat"] != "True"}
        pairs = [(where[(k["file"], k["word_index"])], t) for t, k in key.items() if k["repeat"] == "True"]
        ts = [b for _, b in pairs]
        kap("own repeats, kind", ts, [get(a, "kind") for a, _ in pairs], [get(b, "kind") for _, b in pairs], KINDS, readers)
        kap("own repeats, error or not", ts, [ERR.get(get(a, "verdict"), "") for a, _ in pairs], [ERR.get(get(b, "verdict"), "") for _, b in pairs], ["ok", "error"], readers)
        print("  what the teacher heard, by what the module said there (not shown to the teacher):")
        for tier in ("flag", "unsure", "none", "not followed"):       # not followed: a whole recording the model lost
            if tier == "not followed" and not any(key[t]["module"] == tier for t in done):
                continue
            c = collections.Counter(get(t, "kind") for t in done if key[t]["module"] == tier and get(t, "kind") in KINDS)
            v = collections.Counter(ERR.get(get(t, "verdict"), "") for t in done if key[t]["module"] == tier)
            print(f"    module {tier:12s}: {dict(c)} | teacher's verdict: correct {v['ok']}, error {v['error']}")
        flags = [t for t in done if key[t]["module"] == "flag" and get(t, "verdict") in ERR]
        if flags:
            wrong = [t for t in flags if get(t, "verdict") == "correct"]
            print(f"    module flags the teacher calls correct: {len(wrong)} of {len(flags)}, from {len({readers[t] for t in wrong})} readers")
        sh = [t for t in done if key[t]["plain_noon_share"] and get(t, "kind") in CLEAR]
        y = np.array([CLEAR[get(t, "kind")] == "clear" for t in sh]); s = np.array([float(key[t]["plain_noon_share"]) for t in sh])
        if 0 < y.sum() < len(y):
            lo, hi = boot_ci(lambda idx: roc_auc_score(y[idx], s[idx]) if 0 < y[idx].sum() < len(idx) else None, [readers[t] for t in sh])
            above = np.array([key[t]["share_above_anta_limit"] == "True" for t in sh])
            print(f"  plain-noon share, clear noon against hidden: AUC {roc_auc_score(y, s):.2f} ({lo:.2f} to {hi:.2f}), {int(y.sum())} clear and {int((~y).sum())} hidden;"
                  f" above the limit set for «أَنتَ»: {int((above & y).sum())} of {int(y.sum())} clear, {int((above & ~y).sum())} of {int((~y).sum())} hidden")
        per = collections.defaultdict(lambda: [0, 0, ""])
        for t in done:
            per[readers[t]][0] += get(t, "other_riwayah") == "yes"; per[readers[t]][1] += 1; per[readers[t]][2] = key[t]["reader_riwayah_call"]
        print("  readers by the script's call, and the share of their clips ticked 'another riwayah':")
        for call in sorted({v[2] for v in per.values()}):
            rs = [v for v in per.values() if v[2] == call]
            print(f"    {call or 'no call':24s} {len(rs):3d} readers, ticked on {sum(v[0] for v in rs)} of {sum(v[1] for v in rs)} clips")
    if len(teachers) >= 2:
        (na, la), (nb, lb) = list(teachers.items())[:2]
        print(f"\nbetween {na} and {nb}:")
        for page in ("first", "more", None):
            ts = [t for t in first if page is None or key[t]["page"] == page]
            if not ts or (page is None and len({key[t]["page"] for t in first}) < 2):
                continue
            ga = lambda col: [(la.get(t) or {}).get(col, "") for t in ts]; gb = lambda col: [(lb.get(t) or {}).get(col, "") for t in ts]
            print(" both sets:" if page is None else f" {page} set:")
            kap("kind", ts, ga("kind"), gb("kind"), KINDS, readers)
            kap("clear noon or hidden", ts, [CLEAR.get(k, "") for k in ga("kind")], [CLEAR.get(k, "") for k in gb("kind")], ["hidden", "clear"], readers)
            kap("error or not", ts, [ERR.get(v, "") for v in ga("verdict")], [ERR.get(v, "") for v in gb("verdict")], ["ok", "error"], readers)
            kap("verdict", ts, ga("verdict"), gb("verdict"), VERDICTS, readers)
    if any(k.get("pre_label") for k in key.values()):
        prelabels(key, first, readers, teachers)


if __name__ == "__main__":
    main(*sys.argv[1:])
