"""Third part of the teachers' blind set: every noon before ta in recordings of app users, built as a
sealed test set (docs/BLIND_SET_PART3_PROTOCOL.md).

Every noon sakinah or tanween before a ta that the verses' text holds (part3_list.json) is one task,
whatever the model made of the recording.  Where sites.py (placement mode) placed the nasal, the clip
is cut around it the way kit.py and kit2.py cut (3 s before, 2 s after).  Where it did not (the
recording could not be followed, the place was not located, or a stop was found between the two
words), the clip is the whole recording.  The questions are those of part 2 with one more answer,
"The reader stops between the two words".  No output of the module or the model that judges a noon
is read here: the site files of placement mode do not hold any.

The tasks are dealt onto pages by voice group (voices.py), so that no voice is on two pages; without
groups, by recording.  Each page gets REPEATS of its own tasks a second time.

    python kit3.py OUT SITES_DIR AUDIO_ROOT LIST.json --fetched FETCHED.json [--voices VOICES.json]
                   [--pages 4] [--repeats 10] [--first-name g1000]
                   [--font FONT.woff2 --font-licence LICENSE] [--zips] [--keep-recordings]
Writes OUT/{label_set1.html ..., PROTOCOL_set1.md, PROTOCOL_set1_ar.md ..., clips/, tasks.csv,
labels_TEMPLATE.csv, CREDITS.md} and OUT/_analyst/{PRIVATE_key.csv, counts.json, README.md} (not for
the teachers).  With --zips it also writes, beside OUT, one zip per page, OUT-set1_HOLD_until-approved.zip
and so on, each complete on its own and without _analyst.  The name says what the rules say: no zip
of this set goes to anyone before the owner of the project says so.
With --keep-recordings it writes OUT/_analyst/recordings_16k.zip: every recording of the set as the
module reads it (16 kHz mono, FLAC), with the source's credit, so that the later test does not depend
on the dataset staying online.
Score returned labels with kit3_score.py.
"""
import argparse, collections, csv, hashlib, io, json, shutil, zipfile
from pathlib import Path
import numpy as np, soundfile as sf

from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.rules import analyse_text
from tajweed_assessor.text.loader import load_quran
from kit import KINDS
from kit2 import PROTOCOL, PROTOCOL_AR, page, window, words_shown

SEED = 20261223
SOURCE = "appusers"
KINDS3 = KINDS[:3] + [("stop", "The reader stops between the two words", "وقف القارئ بين الكلمتين")] + KINDS[3:]
assert [k[0] for k in KINDS3] == ["hidden", "short_clear", "held_clear", "stop", "other"]
MAX_GROUP_SHARE = 0.25                 # a voice group larger than this share of the recordings: deal by recording

TITLE = ("# The noon before ta in new readers: blind labelling, part 2",
         "# The noon before ta in recordings of app users: blind labelling, part 3, set {k} of {of}")
TITLE_AR = ("# النون قبل التاء عند قرّاء جدد: تقييم دون معرفة المصدر، الجزء الثاني",
            "# النون قبل التاء في تسجيلات مستخدمي تطبيق قرآني: تقييم دون معرفة المصدر، الجزء الثالث، المجموعة {k} من {of}")
INTRO = "This set has {n} short clips from many verses, read by users of a Quran app, in random order."
INTRO_AR = "في هذه المجموعة {n} مقطعًا قصيرًا من آيات كثيرة، بأصوات مستخدمي تطبيق قرآني، بترتيب عشوائي."
ITEM5 = ("""5. A clip starts about three seconds before the red place. If the place is missing from the clip or
   cut off, choose "Something else" and "Cannot judge" and say so in the note.
""", """5. Most clips start about three seconds before the red place. Some clips are a whole verse: the red
   words show which noon is meant. If the place is missing from the clip or cut off, choose
   "Something else" and "Cannot judge" and say so in the note.
6. If two words are red and the reader stops between them (a waqf on the first word), there is no
   ikhfa to judge: choose "The reader stops between the two words" and "Cannot judge".
7. If the reader says the red words more than once, judge the last time.
""")
ITEM5_AR = ("""٥. يبدأ المقطع قبل الموضع الأحمر بنحو ثلاث ثوانٍ. إذا لم يكن الموضع في المقطع أو كان مبتورًا فاختر «غير ذلك»
   و«لا أستطيع الحكم» واذكر ذلك في الملاحظة.
""", """٥. يبدأ أكثر المقاطع قبل الموضع الأحمر بنحو ثلاث ثوانٍ، وبعض المقاطع آية كاملة، والكلمات الحمراء تبيّن النون المقصودة.
   إذا لم يكن الموضع في المقطع أو كان مبتورًا فاختر «غير ذلك» و«لا أستطيع الحكم» واذكر ذلك في الملاحظة.
٦. إذا كان الموضع الأحمر كلمتين ووقف القارئ بينهما (أي وقف على الكلمة الأولى) فلا إخفاء هنا يُحكم عليه:
   اختر «وقف القارئ بين الكلمتين» و«لا أستطيع الحكم».
٧. إذا أعاد القارئ الكلمات الحمراء أكثر من مرة فاحكم على المرة الأخيرة.
""")
TAIL = "8. Some clips appear twice. Judge each as you hear it.\n9. Press \"Download labels\" and return the file."
TAIL_AR = "٨. بعض المقاطع مكرر. احكم على كل مقطع كما تسمعه.\n٩. اضغط «تنزيل النتائج» وأرسل الملف."
SOURCE_TEXT = """`greentechapps/user_recited_verses_full` on Hugging Face (revision {rev}),
published under the Creative Commons Attribution 4.0 licence (https://creativecommons.org/licenses/by/4.0/).
Its publisher describes the audio as recordings of real users reciting verses of the Quran, cleaned from
an old Tarteel audio dataset that was released publicly."""
CREDITS = "# Where these recordings come from\n\nThe clips are cut from " + SOURCE_TEXT + """

Changes made here: each clip is a few seconds cut from one recording around one word, or the whole
recording, at 16 kHz mono and set to a common peak level.  Nothing else was changed.
"""
KEPT = "# Where these recordings come from\n\nThese recordings are rows of " + SOURCE_TEXT + """

Changes made here: each recording was converted to 16 kHz mono (FLAC, 16 bit).  Nothing else was changed.
`recordings.csv` gives each recording's row in the dataset and its verse.
"""
WHY = dict(unassessable="recording not followed", stop="reader stops between the words",
           outside="place outside the part that was read", lost="place not located")
ZIP_TIME = (2026, 12, 23, 0, 0, 0)     # one date for every zip entry, so that two builds give the same bytes


def name_of(file):
    return hashlib.sha1(file.encode()).hexdigest()[:16]          # as sites.py names its output


def arabic(n):
    return str(n).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def swap(text, pair, **fmt):
    old, new = pair
    assert text.count(old) == 1, old[:40]
    return text.replace(old, new.format(**fmt) if fmt else new)


def instructions(k, of, n):
    en = PROTOCOL.format(intro=INTRO.format(n=n), page="label.html", more="", tail=TAIL)
    ar = PROTOCOL_AR.format(intro=INTRO_AR.format(n=arabic(n)), page="label.html", more="", tail=TAIL_AR)
    return (swap(swap(en, TITLE, k=k, of=of), ITEM5), swap(swap(ar, TITLE_AR, k=arabic(k), of=arabic(of)), ITEM5_AR))


def page3(tasks, k, of, font):
    p = page(tasks, f"{SOURCE}-{k}", f"The noon before ta: part 3, set {k} of {of}",
             f"النون قبل التاء: الجزء الثالث، المجموعة {arabic(k)} من {arabic(of)}", font)
    p = swap(p, (json.dumps(KINDS, ensure_ascii=False), json.dumps(KINDS3, ensure_ascii=False)))
    return swap(p, ("l.download=\"labels2_", "l.download=\"labels3_"))


def tasks_of(lst, sites_dir, fetched):
    """One task per expected place of every recording that is not the same audio as an earlier one."""
    q = load_quran()
    seen, same, recs, tasks, status = set(), [], {}, [], collections.Counter()
    for o in lst:
        h = fetched[o["file"]]["sha1_samples"]
        if h in seen:
            same.append(o["file"]); continue
        seen.add(h)
        r = json.load(open(Path(sites_dir) / (name_of(o["file"]) + ".json"), encoding="utf-8"))
        assert r["file"] == o["file"] and not ({"heard", "flags", "unsure"} & set(r)), o["file"]
        words = list(analyse_text(q[(o["surah"], o["ayah"])].text, o["surah"], o["ayah"]).utterance.words)
        assert len(words) == o["n_words"] and (r["status"] != "ok" or r["words"] == words), o["file"]
        recs[o["file"]] = dict(r, words=words, list=o)
        status[r["status"]] += 1
        for e in o["expected"]:
            w, nw = e["word"], e["next_word"]
            site = dict(whole=True, word=w, next_word=nw)
            if r["status"] != "ok":
                why = WHY.get(r["status"], "recording not read")
            else:
                assert all(not ({"module", "share", "peak", "loose", "around"} & set(s)) for s in r["sites"]), o["file"]
                at = [s for s in r["sites"] if s["word"] == w and s["next"] == "t"]
                assert len(at) <= 1, (o["file"], w)
                if at and at[0]["found"]:
                    assert at[0]["next_word"] == nw, (o["file"], w)
                    site, why = dict(at[0]), ""
                elif at:
                    why = WHY["lost"]
                elif nw != w and w in r["stops"]:
                    why = WHY["stop"]
                elif not (r["first_word"] <= w and nw <= r["last_word"]):
                    why = WHY["outside"]
                else:
                    why = WHY["lost"]
            tasks.append(dict(file=o["file"], site=site, why=why))
    return recs, tasks, same, status


def deal(tasks, unit_of, n_pages, rng):
    """Whole units, in random order, each to the page that holds the fewest tasks so far."""
    by = collections.defaultdict(list)
    for t in tasks:
        by[unit_of(t)].append(t)
    units = sorted(by)
    pages = [[] for _ in range(n_pages)]
    for i in rng.permutation(len(units)):
        k = min(range(n_pages), key=lambda j: (len(pages[j]), j))
        pages[k] += by[units[i]]
    return pages


def put(z, name, data):
    z.writestr(zipfile.ZipInfo(name, date_time=ZIP_TIME), data, compress_type=zipfile.ZIP_DEFLATED)


def zips(out, pages):
    made = []
    rows = {r["task_id"]: r for r in csv.DictReader(open(out / "tasks.csv", encoding="utf-8"))}
    for k, items in enumerate(pages, 1):
        top = f"{out.name}-set{k}"
        ids = [it["task_id"] for it in items]
        with zipfile.ZipFile(out.parent / f"{top}_HOLD_until-approved.zip", "w") as z:
            put(z, f"{top}/label.html", (out / f"label_set{k}.html").read_bytes())
            put(z, f"{top}/PROTOCOL.md", (out / f"PROTOCOL_set{k}.md").read_bytes())
            put(z, f"{top}/PROTOCOL_ar.md", (out / f"PROTOCOL_set{k}_ar.md").read_bytes())
            for name in ("CREDITS.md", "FONT_LICENSE.txt"):
                if (out / name).exists():
                    put(z, f"{top}/{name}", (out / name).read_bytes())
            put(z, f"{top}/tasks.csv", "task_id,clip,verse,place\n" + "".join(
                ",".join([t, rows[t]["clip"], rows[t]["verse"], rows[t]["place"]]) + "\n" for t in ids))
            put(z, f"{top}/labels_TEMPLATE.csv", "task_id,kind,verdict,other_riwayah,notes\n" + "".join(t + ",,,,\n" for t in ids))
            for t in ids:
                put(z, f"{top}/clips/{t}.wav", (out / "clips" / f"{t}.wav").read_bytes())
        made.append(f"{top}_HOLD_until-approved.zip")
    return made


def keep(path, recs, audio_root, rev):
    """Every recording of the set as the module reads it, in one zip beside the key."""
    rows = ["file,flac,shard,row,surah,ayah,seconds"]
    with zipfile.ZipFile(path, "w") as z:
        for f in sorted(recs):
            o = recs[f]["list"]
            y = load_audio(str(Path(audio_root) / f), 16000)
            buf = io.BytesIO(); sf.write(buf, y, 16000, subtype="PCM_16", format="FLAC")
            name = Path(f).stem + ".flac"
            z.writestr(zipfile.ZipInfo(f"recordings/{name}", date_time=ZIP_TIME), buf.getvalue(), compress_type=zipfile.ZIP_STORED)
            rows.append(f"{f},{name},{o['shard']},{o['row']},{o['surah']},{o['ayah']},{len(y) / 16000:.3f}")
        put(z, "recordings.csv", "\n".join(rows) + "\n")
        put(z, "CREDITS.md", KEPT.format(rev=rev))
    return len(rows) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("sites_dir"); ap.add_argument("audio_root"); ap.add_argument("list")
    ap.add_argument("--fetched", required=True); ap.add_argument("--voices")
    ap.add_argument("--pages", type=int, default=4); ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--first-name", default="g1000"); ap.add_argument("--font"); ap.add_argument("--font-licence")
    ap.add_argument("--zips", action="store_true"); ap.add_argument("--keep-recordings", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    d = json.load(open(a.list, encoding="utf-8"))
    fetched = {i["file"]: i for i in json.load(open(a.fetched))}
    recs, tasks, same, status = tasks_of(d["recordings"], a.sites_dir, fetched)
    voices = json.load(open(a.voices)) if a.voices else {}
    groups = voices.get("groups") or {}
    sizes = collections.Counter(groups[f] for f in recs) if groups else {}
    by_voice = bool(groups) and max(sizes.values()) <= MAX_GROUP_SHARE * len(recs)
    unit = (lambda t: groups[t["file"]]) if by_voice else (lambda t: t["file"])
    rng = np.random.default_rng(SEED)
    pages = deal(tasks, unit, a.pages, rng)
    for k, items in enumerate(pages):
        reps = [dict(items[i], repeat=True) for i in sorted(rng.choice(len(items), min(a.repeats, len(items)), replace=False).tolist())]
        pages[k] = [dict(it, page=k + 1) for it in items + reps]
        rng.shuffle(pages[k])
    prefix, first = a.first_name[0], int(a.first_name[1:])
    everything = [it for items in pages for it in items]
    for n, it in zip(rng.permutation(np.arange(first, first + len(everything))), everything):
        it["task_id"] = f"{prefix}{n:04d}"
    if out.exists():
        shutil.rmtree(out)
    (out / "clips").mkdir(parents=True); (out / "_analyst").mkdir()
    by_file = collections.defaultdict(list)
    for it in everything:
        by_file[it["file"]].append(it)
    key = []
    for f in sorted(by_file):
        y = load_audio(str(Path(a.audio_root) / f), 16000)
        rec = recs[f]; o = rec["list"]
        for it in by_file[f]:
            s = it["site"]
            x = window(y, s)
            buf = io.BytesIO(); sf.write(buf, x, 16000, subtype="PCM_16", format="WAV")
            (out / "clips" / f"{it['task_id']}.wav").write_bytes(buf.getvalue())
            it["html"], it["place"] = words_shown(rec, s)
            it["verse"] = f"{o['surah']}:{o['ayah']}"
            whole = bool(s.get("whole"))
            key.append(dict(task_id=it["task_id"], page=it["page"], repeat=bool(it.get("repeat")), source=SOURCE, file=f, shard=o["shard"], row=o["row"],
                            surah=o["surah"], ayah=o["ayah"], place=it["place"], word_index=s["word"], next_word_index=s["next_word"],
                            clip="whole" if whole else "cut", why=it["why"], nasal_start="" if whole else round(s["n0"], 3),
                            nasal_end="" if whole else round(s["n1"], 3), recording_seconds=round(len(y) / 16000, 2), clip_seconds=round(len(x) / 16000, 2),
                            voice_group=groups.get(f, ""), cer_nemo=o["cer_nemo"], cer_wav=o["cer_wav"], completeness=o["completeness"]))
    key.sort(key=lambda r: r["task_id"])
    with open(out / "_analyst" / "PRIVATE_key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    with open(out / "tasks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "clip", "page", "verse", "place"])
        w.writerows([it["task_id"], f"clips/{it['task_id']}.wav", it["page"], it["verse"], it["place"]] for it in everything)
    with open(out / "labels_TEMPLATE.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "kind", "verdict", "other_riwayah", "notes"])
        w.writerows([it["task_id"], "", "", "", ""] for it in everything)
    for k, items in enumerate(pages, 1):
        (out / f"label_set{k}.html").write_text(page3(items, k, len(pages), a.font), encoding="utf-8")
        en, ar = instructions(k, len(pages), len(items))
        (out / f"PROTOCOL_set{k}.md").write_text(en, encoding="utf-8")
        (out / f"PROTOCOL_set{k}_ar.md").write_text(ar, encoding="utf-8")
    credits = CREDITS.format(rev=d["revision"])
    if a.font:
        credits += "\nThe Arabic words are shown in Amiri Quran (SIL Open Font License 1.1, see FONT_LICENSE.txt).\n"
        if a.font_licence:
            shutil.copyfile(a.font_licence, out / "FONT_LICENSE.txt")
    (out / "CREDITS.md").write_text(credits, encoding="utf-8")
    first_time = [r for r in key if not r["repeat"]]
    per_page = [dict(set=k, clips=len(items), of_which_repeats=sum(1 for it in items if it.get("repeat")),
                     recordings=len({it["file"] for it in items}), voice_groups=len({groups[it["file"]] for it in items}) if groups else None,
                     whole=sum(1 for r in first_time if r["page"] == k and r["clip"] == "whole"),
                     minutes=round(sum(r["clip_seconds"] for r in key if r["page"] == k) / 60, 1)) for k, items in enumerate(pages, 1)]
    counts = dict(source=SOURCE, revision=d["revision"], recordings_listed=len(d["recordings"]), left_out_as_identical_audio=len(same),
                  recordings=len(recs), recordings_by_status=dict(sorted(status.items())), places=len(tasks), verses=len({(r["surah"], r["ayah"]) for r in first_time}),
                  clips_cut=sum(1 for t in tasks if not t["why"]), clips_whole=dict(sorted(collections.Counter(t["why"] for t in tasks if t["why"]).items())),
                  dealt_by="voice group" if by_voice else "recording", voice_groups=len(sizes) if groups else None,
                  clips=len(everything), repeats=sum(1 for it in everything if it.get("repeat")), pages=per_page,
                  hours=round(sum(r["clip_seconds"] for r in key) / 3600, 2))
    (out / "_analyst" / "counts.json").write_text(json.dumps(counts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Analyst's notes: noon before ta, part 3 (app users), a sealed test set", "",
             "Not for the teachers.  The rules are docs/BLIND_SET_PART3_PROTOCOL.md: read its section 10 before these",
             "labels or this key are used for anything.  `PRIVATE_key.csv` says which recording, verse and place each",
             "clip is, whether it is cut around the nasal or the whole recording and why, and the voice group.",
             "It holds nothing that judges a noon: no verdict of the module, no share, no score, no heard script.", "",
             f"- recordings listed: {len(d['recordings'])}; left out as the same audio as an earlier one: {len(same)}",
             f"- recordings used: {len(recs)}; the model could follow: {status.get('ok', 0)}; others: { {k: v for k, v in sorted(status.items()) if k != 'ok'} or 'none'}",
             f"- places (tasks): {len(tasks)}, in {counts['verses']} verses",
             f"- clips cut around the nasal: {counts['clips_cut']}; whole recordings: {counts['clips_whole'] or 'none'}",
             f"- dealt onto {len(pages)} pages by {counts['dealt_by']}" + (f" ({len(sizes)} voice groups; an estimate, not people)" if groups else ""),
             f"- clips: {len(everything)}, {counts['repeats']} of them repeats; clip audio: {counts['hours']} hours"]
    lines += [f"- set {p['set']}: {p['clips']} clips ({p['of_which_repeats']} repeats, {p['whole']} whole recordings), {p['recordings']} recordings"
              + (f", {p['voice_groups']} voice groups" if groups else "") + f", {p['minutes']} minutes of audio" for p in per_page]
    if a.keep_recordings:
        lines += ["- `recordings_16k.zip`: the recordings of the set as the module reads them (16 kHz mono, FLAC), for the later test"]
    lines += ["", "Read returned labels with `python scripts/ikhfa/kit3_score.py _analyst/PRIVATE_key.csv labels3_....csv ...`:",
              "it compares the teachers with themselves and with each other, and nothing else."]
    (out / "_analyst" / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.zips:
        counts["zips"] = zips(out, pages)
    if a.keep_recordings:
        counts["recordings_kept"] = keep(out / "_analyst" / "recordings_16k.zip", recs, a.audio_root, d["revision"])
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
