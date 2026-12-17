"""Does a reader of the new recordings read Warsh?  Evidence from the model's heard script.

Warsh ʿan Nafiʿ drops a hamza in two places where Hafs keeps it:
  naql   a word that begins with a hamza after a word that ends in a consonant without a vowel
         («مِنْ أَهْلِهَا» is read «مِنَ هْلِهَا»), and the hamza after the article («ٱلْأَرْض»);
  ibdal  a hamza without a vowel after a short vowel («يُؤْمِنُونَ» is read «يُومِنُونَ»).
Every other hamza is kept in both.  For each reader this counts, over the recordings the model
could follow, how many expected hamzas of each kind are in the heard script.  A reader who keeps
the control hamzas and loses most of the naql ones reads Warsh there (or another riwayah with naql).
The count comes from the model's script, not from a listener.

    python riwayah.py OUT.json SITES_DIR [SITES_DIR ...]
"""
import collections, glob, json, sys

import Levenshtein

VOWELS = set("َُِ")
LONG = set("اۦۥ")
MARKS = set("ڇ")                       # the qalqalah mark sits between a consonant and what follows
MIN_NAQL = 8                           # places needed before a reader is called either way


def hamzas(expected, words):
    """(index, kind) of every hamza in the expected script: naql, ibdal or control."""
    ch = [c for c, _ in expected]; wd = [w for _, w in expected]
    out = []
    for i, c in enumerate(ch):
        if c != "ء" or i == 0 or i + 1 >= len(ch):
            continue
        j = i - 1
        while j > 0 and ch[j] in MARKS:
            j -= 1
        prev, nxt = ch[j], ch[i + 1]
        consonant = prev not in VOWELS and prev not in LONG and prev != "ں"
        if nxt in VOWELS and consonant and prev != "م" and (wd[j] != wd[i] or (prev == "ل" and "ٱل" in words[wd[i]])):
            out.append((i, "naql"))
        elif prev in VOWELS and nxt not in VOWELS and nxt not in LONG:
            out.append((i, "ibdal"))
        elif nxt in VOWELS:
            out.append((i, "control"))
    return out


def kept(expected, heard):
    """Indices of the expected script that the heard script has unchanged."""
    e = "".join(c for c, _ in expected); h = heard.replace(" ", "")
    lost = {i for op, i, _ in Levenshtein.editops(e, h) if op in ("delete", "replace")}
    return lambda i: i not in lost


def main(out, *dirs):
    per = collections.defaultdict(lambda: dict(clips=0, naql=[0, 0], ibdal=[0, 0], control=[0, 0], dialect=collections.Counter()))
    for d in dirs:
        for f in glob.glob(d + "/*.json"):
            r = json.load(open(f))
            if r.get("status") != "ok":
                continue
            p = per[str(r.get("speaker"))]
            p["clips"] += 1; p["dialect"][r.get("dialect") or ""] += 1
            ok = kept(r["expected"], r["heard"])
            for i, kind in hamzas(r["expected"], r["words"]):
                p[kind][1] += 1; p[kind][0] += ok(i)
    res = {}
    for s, p in per.items():
        n, c = p["naql"], p["control"]
        call = "too few places"
        if n[1] >= MIN_NAQL:
            call = "naql (Warsh-like)" if n[0] / n[1] < 0.5 and c[1] and c[0] / c[1] >= 0.8 else "hamza kept (Hafs-like)" if n[0] / n[1] >= 0.8 else "mixed"
        res[s] = dict(dialect=p["dialect"].most_common(1)[0][0], clips=p["clips"], naql_kept=n[0], naql=n[1], ibdal_kept=p["ibdal"][0], ibdal=p["ibdal"][1],
                      control_kept=c[0], control=c[1], call=call)
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print("%-14s %-6s %5s  %-11s %-11s %-11s %s" % ("reader", "tag", "clips", "naql kept", "ibdal kept", "other kept", "call"))
    for s, v in sorted(res.items(), key=lambda kv: -kv[1]["clips"]):
        print("%-14s %-6s %5d  %4d/%-6d %4d/%-6d %4d/%-6d %s" % (s[:13], v["dialect"][:6], v["clips"], v["naql_kept"], v["naql"], v["ibdal_kept"], v["ibdal"],
                                                               v["control_kept"], v["control"], v["call"]))
    print("readers by call:", dict(collections.Counter(v["call"] for v in res.values())))
    print("recordings by call:", dict(collections.Counter(c for v in res.values() for c in [v["call"]] * v["clips"])))


if __name__ == "__main__":
    main(*sys.argv[1:])
