"""Which rows of the dataset hold a noon sakinah or tanween before a ta (ikhfa) in the verse's reference
script, by the package's own text analysis, and at which words.  No audio is read.

    python part3_select.py COLS.json OUT_LIST.json          (COLS.json from part3_cols.py)
"""
import collections, json, statistics, sys
from tajweed_assessor.rules import analyse_text
from tajweed_assessor.text.loader import load_quran

cols, out = sys.argv[1], sys.argv[2]
d = json.load(open(cols))
q = load_quran()
cache = {}


def places(s, a):
    if (s, a) not in cache:
        an = analyse_text(q[(s, a)].text, s, a)
        ps = []
        for inst in an.instances:
            if inst.rule_id != "noon_ikhfa" or not inst.phone_idx:
                continue
            nx = next((p for p in an.phones[inst.phone_idx[0] + 1:] if not p.deleted), None)
            if nx is not None and nx.sym == "t":
                ps.append(dict(word=inst.word, next_word=nx.word))
        cache[(s, a)] = (ps, list(an.utterance.words))
    return cache[(s, a)]


sel = []
for r in d["rows"]:
    ps, words = places(r["sura"], r["ayah"])
    if ps:
        sel.append(dict(file=f"s{r['shard']}_r{r['row']:04d}.wav", shard=r["shard"], row=r["row"], surah=r["sura"], ayah=r["ayah"],
                        duration=round(r["duration"], 3), cer_nemo=round(r["cer_nemo"], 4), cer_wav=round(r["cer_wav"], 4),
                        completeness=round(r["completeness"], 4),
                        expected=ps, n_words=len(words)))
with open(out, "w", encoding="utf-8") as fh:
    fh.write('{"revision": ' + json.dumps(d["revision"]) + ', "recordings": [\n'
             + ",\n".join(json.dumps(r, ensure_ascii=False) for r in sel) + "\n]}\n")
n_places = sum(len(r["expected"]) for r in sel)
dur = [r["duration"] for r in sel]
print("rows", len(d["rows"]), "| recordings with a noon before ta:", len(sel), "| places:", n_places, "| verses:", len({(r["surah"], r["ayah"]) for r in sel}))
print("audio: %.2f h | duration min %.1f median %.1f max %.1f s" % (sum(dur) / 3600, min(dur), statistics.median(dur), max(dur)))
print("places per recording:", dict(sorted(collections.Counter(len(r["expected"]) for r in sel).items())))
per_verse = collections.Counter((r["surah"], r["ayah"]) for r in sel)
print("recordings per verse:", dict(sorted(collections.Counter(per_verse.values()).items())))
print("by shard:", dict(sorted(collections.Counter(r["shard"] for r in sel).items())))
for name in ("cer_nemo", "cer_wav", "completeness"):
    v = sorted(r[name] for r in sel)
    print(name, "min %.3f q25 %.3f median %.3f q75 %.3f max %.3f" % (v[0], v[len(v) // 4], v[len(v) // 2], v[3 * len(v) // 4], v[-1]))
allv = sorted(r["cer_nemo"] for r in d["rows"])
print("whole dataset cer_nemo median %.3f" % allv[len(allv) // 2])
