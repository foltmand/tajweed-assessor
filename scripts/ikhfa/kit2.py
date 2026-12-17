"""Second part of the teachers' blind set: the noon before ta in new readers and new words.

Every noon sakinah or tanween before a ta (ikhfa haqiqi) that sites.py found in recordings of people
who are not in QDAT, cut around the nasal the way kit.py cuts «أَنتَ» (3 s before, 2 s after), in
random order under random names.  The teacher gives the same kind and verdict as in the first part and
may tick that the reader reads another riwayah.  Nothing of the module's output is shown.

A reader with many recordings would fill the set, so the clips go on two pages: the first page takes
at most CAP places per reader, one recording at a time, plus REPEATS repeats; the second page holds
the rest.  The first page alone is a complete set in which every reader is heard.

A recording the model could not follow has no place to cut at.  With --whole SEC it is still given,
whole, when it can hold the verse (it lasts at least as long as the shortest followed reading of the
same verse, and at most SEC seconds) and the verse has one noon before ta, so that the set is not
only the readings the model copes with.  Other recordings the model could not follow are left out
and counted.

    python kit2.py OUT SITES_DIR AUDIO_ROOT --source recordquran --cap 20 --repeats 20 --first-name d1000
                   [--whole 15] [--riwayah RIWAYAH.json] [--font FONT.woff2 --font-licence LICENSE]
                   [--prelabels PRELABELS.csv [--thin clear,hidden] [--thin-warsh clear] [--audit 0.2]]
--first-name is a letter and a number: the clips are named d1000, d1001, ... in random order.
--prelabels (prelabel.py places, made from the key of a first build) writes the model's pre-labels
into the key.  With --thin, the second page is split by docs/PRELABEL_PROTOCOL.md: the teachers' page
keeps every place whose pre-label is not named and a random share (--audit) of each named one, drawn
within each reader; the others go on a third page that is held back (label_more_rest.html).  --thin-warsh
names the pre-labels that may leave out clips of readers whose script looks like Warsh or mixed
(default: the same).  Names, clips and the first page do not change.
--font puts a Quran font inside the page, so the words look the same on every computer (the kits in
the project files use Amiri Quran, SIL Open Font License, from the npm package @fontsource/amiri-quran).
Writes OUT/{label.html, label_more.html, clips/, tasks.csv, labels_TEMPLATE.csv, PROTOCOL.md,
PROTOCOL_ar.md, PROTOCOL_more.md, PROTOCOL_more_ar.md, CREDITS.md} and OUT/_analyst/{PRIVATE_key.csv,
counts.json, README.md} (not for the teachers).  With --zips it also writes, beside OUT, what goes to
the teachers: OUT_FOR_TEACHERS.zip with the first set and OUT-more_FOR_TEACHERS.zip with the second,
each complete on its own and without _analyst, and OUT-more-rest_HOLD.zip with the page held back.
Score returned labels with kit2_score.py.
"""
import argparse, base64, collections, csv, glob, html, json, re, shutil, zipfile
from pathlib import Path
import numpy as np, soundfile as sf

from tajweed_assessor.acoustics import load_audio
from kit import AFTER, BEFORE, KINDS, PAGE, VERDICTS

SEED = 20261219
SHARE_AT = 0.0296                      # the limit pushed for «أَنتَ» in 5:109; recorded in the key, not applied
AUDIT_SEED = 20261220                  # the draw of the share of pre-labelled places that the teachers still hear
WARSH_CALLS = ("naql (Warsh-like)", "mixed")

PROTOCOL = """# The noon before ta in new readers: blind labelling, part 2

Thank you for helping. {intro}
In each clip one noon sakinah or tanween stands before a ta (ikhfa haqiqi). The words are shown
above the player with that place in red. Only that noon is judged.

1. Work alone, and do not discuss the clips with the other teacher until both files are returned.
2. Open `{page}` (double-click; it works offline and keeps your progress in the browser).{more}
   Press "Download labels" whenever you stop: the file is also your backup, and "Load a saved file"
   brings its answers back, on this computer or on another one.
3. For each clip, listen as often as you like and give:
   - **what you hear** at the red place: a hidden noon (ikhfa: the ghunnah is heard and the tip of the
     tongue does not rest on the makhraj of the noon); a clear noon, short (the tongue rests on the
     makhraj of the noon, as in izhar); a clear noon held with ghunnah (the tongue rests on the
     makhraj of the noon and the ghunnah is lengthened); or something else.
     A nasal sound is heard in all three. The question is not whether the noon can be heard, but
     whether the tongue closes on the makhraj of the noon;
   - **your verdict** for this rule at this place: correct, lahn khafi, lahn jali, or cannot judge.
   Use the note for anything worth saying.
4. A reader may read Warsh or another riwayah. The ikhfa of the noon before ta is the same in all of
   them, so judge the noon as usual, and tick "another riwayah" when you hear that the reader does
   not read Hafs.
5. A clip starts about three seconds before the red place. If the place is missing from the clip or
   cut off, choose "Something else" and "Cannot judge" and say so in the note.
{tail}

Madd, other ghunnah, the letters and everything else in the clip are not judged here.
"""
INTRO = ("This part has {n} short clips {verses}, read by {people}, in random order.",
         "This is the second set of this part: {n} more short clips {verses}, read by the people who recorded most, in random order.",
         "These are the remaining {n} short clips of this part {verses}, read by the people who recorded most, in random order.")
TAIL = ("6. Some clips appear twice. Judge each as you hear it.\n7. Press \"Download labels\" and return the file.",
        "6. Press \"Download labels\" and return the file.")
MORE = ("\n   A second set of {n} more clips, from the readers who recorded most, comes as its own zip with the page"
        " `label_more.html`. Do it after the first set, as far as your time allows.")
PROTOCOL_AR = """# النون قبل التاء عند قرّاء جدد: تقييم دون معرفة المصدر، الجزء الثاني

جزاكم الله خيرًا على المساعدة. {intro}
في كل مقطع نون ساكنة أو تنوين قبل تاء (إخفاء حقيقي)، وتظهر الكلمات فوق المشغّل وموضع الحكم باللون الأحمر.
المطلوب الحكم على هذه النون فقط.

١. يعمل كل معلّم وحده، ولا يناقش المقاطع مع المعلّم الآخر حتى يُسلَّم الملفان.
٢. افتح الملف `{page}` (يعمل دون إنترنت ويحفظ ما أنجزته في المتصفح).{more}
   واضغط «تنزيل النتائج» كلما توقفت عن العمل، فالملف نسخة احتياطية أيضًا، وزر «فتح ملف محفوظ» يعيد إجاباته على هذا الحاسوب أو على غيره.
٣. لكل مقطع، استمع ما شئت ثم اختر:
   - **ما تسمعه** في الموضع الأحمر: نون مخفاة (إخفاء: تُسمع الغنة وطرف اللسان غير ملتصق بمخرج النون)؛
     نون مظهرة بلا تطويل (طرف اللسان ملتصق بمخرج النون كما في الإظهار)؛ نون مظهرة مع تطويل الغنة
     (اللسان على مخرج النون والغنة مطوّلة)؛ أو غير ذلك.
     والغنة مسموعة في الأحوال الثلاثة، فليس السؤال: هل تُسمع النون؟ بل: هل يلتصق طرف اللسان بمخرج النون أم لا؟
   - **حكمك** في هذا الحكم عند هذا الموضع: صحيح، لحن خفي، لحن جلي، أو لا أستطيع الحكم.
   واكتب في الملاحظة ما تراه مفيدًا.
٤. قد يقرأ بعض القرّاء برواية ورش أو غيرها. إخفاء النون عند التاء واحد في الروايات كلها، فاحكم على النون كالمعتاد،
   وضع علامة «رواية أخرى» إذا سمعت أن القارئ لا يقرأ برواية حفص.
٥. يبدأ المقطع قبل الموضع الأحمر بنحو ثلاث ثوانٍ. إذا لم يكن الموضع في المقطع أو كان مبتورًا فاختر «غير ذلك»
   و«لا أستطيع الحكم» واذكر ذلك في الملاحظة.
{tail}

المدود وسائر الغنن والحروف وبقية ما في المقطع غير مطلوب هنا.
"""
INTRO_AR = ("في هذا الجزء {n} مقطعًا قصيرًا {verses}، بأصوات {people}، بترتيب عشوائي.",
            "هذه هي المجموعة الثانية من هذا الجزء: {n} مقطعًا قصيرًا آخر {verses}، بأصوات القرّاء الأكثر تسجيلًا، بترتيب عشوائي.",
            "هذه هي المقاطع الباقية من هذا الجزء: {n} مقطعًا قصيرًا {verses}، بأصوات القرّاء الأكثر تسجيلًا، بترتيب عشوائي.")
TAIL_AR = ("٦. بعض المقاطع مكرر. احكم على كل مقطع كما تسمعه.\n٧. اضغط «تنزيل النتائج» وأرسل الملف.",
           "٦. اضغط «تنزيل النتائج» وأرسل الملف.")
MORE_AR = ("\n   وتأتي في ملف مضغوط آخر مجموعة ثانية فيها {n} مقطعًا آخر للقرّاء الأكثر تسجيلًا (الصفحة `label_more.html`)،"
           " تُنجَز بعد الأولى بقدر ما يتيسّر.")

CREDITS = dict(
    recordquran="""The clips are cut from RecordQuran (Quran One Button App) by Eng. Adham Zahran, collected, prepared and
indexed by Ali Malas with the Itqan community (community.itqan.dev) and published as
`Alimalas/recordquran-dataset` on Hugging Face under the Creative Commons Attribution 4.0 licence
(https://creativecommons.org/licenses/by/4.0/).""",
    retasy="""The clips are cut from `RetaSy/quranic_audio_dataset` on Hugging Face (R. Salameh, M. Al Mdfaa,
N. Askarbekuly and M. Mazzara, "Quranic Audio Dataset: Crowdsourced and Labeled Recitation from Non-Arabic
Speakers", arXiv 2405.02675).  The dataset states no licence: ask its authors before these clips are passed
to anyone outside the project.""")
CHANGES = """Changes made here: each clip is a few seconds cut from one recording around one word, converted to
16 kHz mono and set to a common peak level.  Nothing else was changed."""


def page(tasks, set_id, title, title_ar, font=None):
    """kit.py's page, with the words of each clip above the player and a tick for another riwayah."""
    p = PAGE
    p = p.replace("<title>Noon of anta: blind labelling</title>", "<title>Noon before ta: blind labelling</title>")
    p = p.replace("<h2>The noon of «أَنتَ» (Al-Ma'idah 109)</h2><h2 dir=\"rtl\" lang=\"ar\">نون «أَنتَ» (المائدة ١٠٩)</h2>",
                  f"<h2>{title}</h2><h2 dir=\"rtl\" lang=\"ar\">{title_ar}</h2>")
    p = p.replace("<div id=\"general\"></div><hr>", "<hr>")
    p = p.replace("<div class=\"ayah\">__AYAH__</div>", "<div class=\"ayah\" id=\"ayah\"></div>")
    p = p.replace("<p>Note / ", "<label><input type=\"checkbox\" id=\"riw\"> The reader reads another riwayah (Warsh, for example) / "
                  "<span class=\"ar\">القارئ يقرأ برواية أخرى (ورش مثلًا)</span></label>\n<p>Note / ")
    p = p.replace("general();show();", "show();")
    p = p.replace("$(\"au\").src=\"clips/\"+t+\".wav\";", "if($(\"au\").dataset.t!==t){$(\"au\").src=\"clips/\"+t+\".wav\";$(\"au\").dataset.t=t}")
    p = p.replace("const t=TASKS[S.i],a=S.a[t]||{};", "const t=TASKS[S.i],a=S.a[t]||{};$(\"ayah\").innerHTML=TEXT[t];"
                  "$(\"riw\").checked=!!a.riw;$(\"riw\").onchange=()=>{S.a[t]=Object.assign(S.a[t]||{},{riw:$(\"riw\").checked});save()};")
    p = p.replace("let rows=[\"task_id,kind,verdict,notes\"];", "let rows=[\"task_id,kind,verdict,other_riwayah,notes\"];")
    p = p.replace("rows.push([t,a.kind||\"\",a.verdict||\"\",q(a.note)].join(\",\"))", "rows.push([t,a.kind||\"\",a.verdict||\"\",a.riw?\"yes\":\"\",q(a.note)].join(\",\"))")
    p = p.replace(" for(const g of GENERAL)rows.push([g[0],\"\",S.g[g[0]]||\"\",q(S.g.note)].join(\",\"));\n", "")
    p = p.replace("l.download=\"labels_\"+", "l.download=\"labels2_" + set_id + "_\"+")
    p = p.replace("KEY=\"anta-kit-__SET__\";", "KEY=\"noon-ta-kit-" + set_id + "\", TEXT=__TEXT__;")
    if font:
        face = "@font-face{font-family:\"Kit Quran\";src:url(data:font/woff2;base64," + base64.b64encode(Path(font).read_bytes()).decode() + ") format(\"woff2\")}"
        p = p.replace("<style>", "<style>" + face + ".ayah{font-family:\"Kit Quran\",\"Amiri Quran\",\"Scheherazade New\",\"Traditional Arabic\",\"Geeza Pro\",serif}", 1)
    for old in ("__AYAH__", "general();", "GENERAL)rows", "src=\"clips/\"+t+\".wav\";$(\"ayah\")"):
        assert old not in p, old
    assert "TEXT[t]" in p and "other_riwayah" in p and "id=\"riw\"" in p and "labels2_" in p
    return (p.replace("__TASKS__", json.dumps([t["task_id"] for t in tasks])).replace("__TEXT__", json.dumps({t["task_id"]: t["html"] for t in tasks}, ensure_ascii=False))
            .replace("__KINDS__", json.dumps(KINDS, ensure_ascii=False)).replace("__VERDICTS__", json.dumps(VERDICTS, ensure_ascii=False)).replace("__GENERAL__", "[]"))


def window(y, site):
    if site.get("whole"):
        a, b = 0, len(y)
    else:
        a, b = max(0, int((site["n0"] - BEFORE) * 16000)), min(len(y), int((site["n1"] + AFTER) * 16000))
    x = y[a:b].astype(np.float32)
    return x / max(1e-6, float(np.abs(x).max())) * 0.9


def words_shown(rec, site):
    """The words whose sounds fall in the clip (the whole verse for a whole recording), the place to judge in red."""
    red = {site["word"], site["next_word"]}
    if site.get("whole"):
        inside = [0, len(rec["words"]) - 1]
    else:
        lo, hi = site["n0"] - BEFORE, site["n1"] + AFTER
        inside = sorted({w for _, s, e, w in rec["segs"] if e > lo and s < hi} | red)
    out = ["…"] if inside[0] > 0 else []
    for w in range(inside[0], inside[-1] + 1):
        t = html.escape(rec["words"][w])
        out.append(f"<b>{t}</b>" if w in red else t)
    if inside[-1] < len(rec["words"]) - 1:
        out.append("…")
    return " ".join(out), " ".join(rec["words"][w] for w in sorted(red))


def places(sites_dir, whole=0.0):
    """One row per noon before ta that the model placed, with what the module says there (for the key),
    and one per recording it could not follow that is given whole (see the first lines)."""
    recs, rows, left, lost = {}, [], collections.Counter(), []
    for f in sorted(glob.glob(sites_dir + "/*.json")):
        r = json.load(open(f))
        if r["status"] != "ok":
            left[r["status"]] += 1; lost.append(r); continue
        recs[r["file"]] = r
        for k, s in enumerate(r["sites"]):
            if s["next"] != "t":
                continue
            if not s["found"]:
                left["place not found"] += 1; continue
            tiers = [m["tier"] for m in s["module"]]
            rows.append(dict(file=r["file"], k=k, speaker=str(r.get("speaker")), site=s,
                             module="flag" if "flag" in tiers else "unsure" if "unsure" in tiers else "none",
                             failure="+".join(sorted({m["failure"] for m in s["module"]}))))
    verse = collections.defaultdict(list)
    for r in recs.values():
        verse[(r["surah"], r["ayah"])].append(r)
    for r in lost if whole > 0 else []:
        same = verse.get((r["surah"], r["ayah"]), [])
        at = {(s["word"], s["next_word"]) for q in same for s in q["sites"] if s["next"] == "t"}
        if r["status"] != "unassessable" or len(at) != 1 or not min(q["duration"] for q in same) <= r["duration"] <= whole:
            continue
        (word, next_word), = at
        recs[r["file"]] = dict(r, words=same[0]["words"])
        why = re.search(r"\((.*?)\)", (r.get("notes") or [""])[0])
        rows.append(dict(file=r["file"], k=-1, speaker=str(r.get("speaker")), site=dict(whole=True, word=word, next_word=next_word),
                         module="not followed", failure=why.group(1) if why else ""))
        left[r["status"]] -= 1
    return recs, rows, +left


def split(rows, cap, rng):
    """First page: at most cap places per reader, going round the reader's recordings; the rest on the second."""
    first, more = [], []
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["speaker"]][r["file"]].append(r)
    for sp in sorted(by):
        files = sorted(by[sp]); rng.shuffle(files)
        order = []
        for f in files:
            rng.shuffle(by[sp][f])
        for depth in range(max(len(v) for v in by[sp].values())):
            order += [by[sp][f][depth] for f in files if depth < len(by[sp][f])]
        unknown = sp.lower().endswith("unknown")          # recordings with no reader id are not one person
        n = len(order) if cap <= 0 or unknown else cap
        first += order[:n]; more += order[n:]
    return first, more


def thin(items, pre, riw, use, use_warsh, share):
    """Which tasks of the second page are held back, and which pre-labelled ones the teachers still hear
    (docs/PRELABEL_PROTOCOL.md, section 5): for each reader and each pre-label that may leave clips out,
    a random share stays on the teachers' page, at least 3 where the reader has that many."""
    rng = np.random.default_rng(AUDIT_SEED)
    groups = collections.defaultdict(list)
    for it in items:
        label = (pre.get(it["task_id"]) or {}).get("pre_label", "uncertain")
        call = (riw.get(it["speaker"]) or {}).get("call", "")
        if label in (use_warsh if call in WARSH_CALLS else use):
            groups[(it["speaker"], label)].append(it["task_id"])
    back, audit = set(), set()
    for g in sorted(groups):
        ids = sorted(groups[g])
        k = min(len(ids), max(3, int(np.ceil(share * len(ids)))))
        keep = set(rng.choice(ids, k, replace=False).tolist())
        audit |= keep; back |= set(ids) - keep
    return back, audit


PAGES = (("first", "label.html", "", "PROTOCOL", "_FOR_TEACHERS"), ("more", "label_more.html", "-more", "PROTOCOL_more", "_FOR_TEACHERS"),
         ("more-rest", "label_more_rest.html", "-more-rest", "PROTOCOL_more_rest", "_HOLD"))


def zips(out, pages):
    """What goes to the teachers: one zip per set, each with its page, its clips and the instructions.
    The page held back gets its own zip, for the day a pre-label does not stand."""
    made = []
    for pg, page_file, suffix, proto, tail in PAGES:
        if not pages.get(pg):
            continue
        top = out.name + suffix
        ids = [it["task_id"] for it in pages[pg]]
        rows = {r["task_id"]: r for r in csv.DictReader(open(out / "tasks.csv", encoding="utf-8"))}
        with zipfile.ZipFile(out.parent / f"{top}{tail}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(out / page_file, f"{top}/{page_file}")
            z.write(out / f"{proto}.md", f"{top}/PROTOCOL.md")
            z.write(out / f"{proto}_ar.md", f"{top}/PROTOCOL_ar.md")
            for name in ("CREDITS.md", "FONT_LICENSE.txt"):
                if (out / name).exists():
                    z.write(out / name, f"{top}/{name}")
            z.writestr(f"{top}/tasks.csv", "task_id,clip,verse,place\n" + "".join(
                ",".join([t, rows[t]["clip"], rows[t]["verse"], rows[t]["place"]]) + "\n" for t in ids))
            z.writestr(f"{top}/labels_TEMPLATE.csv", "task_id,kind,verdict,other_riwayah,notes\n" + "".join(t + ",,,,\n" for t in ids))
            for t in ids:
                z.write(out / "clips" / f"{t}.wav", f"{top}/clips/{t}.wav")
        made.append(f"{top}{tail}.zip")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("sites_dir"); ap.add_argument("audio_root")
    ap.add_argument("--source", required=True); ap.add_argument("--cap", type=int, default=20); ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--first-name", default="d1000"); ap.add_argument("--riwayah"); ap.add_argument("--font"); ap.add_argument("--font-licence")
    ap.add_argument("--whole", type=float, default=0.0); ap.add_argument("--zips", action="store_true")
    ap.add_argument("--prelabels"); ap.add_argument("--thin", default=""); ap.add_argument("--thin-warsh"); ap.add_argument("--audit", type=float, default=0.2)
    a = ap.parse_args()
    out, sites_dir, audio_root, source, cap, repeats, riwayah = Path(a.out), a.sites_dir, a.audio_root, a.source, a.cap, a.repeats, a.riwayah
    prefix, first_name = a.first_name[0], int(a.first_name[1:])
    rng = np.random.default_rng(SEED)
    recs, rows, left = places(sites_dir, a.whole)
    riw = json.load(open(riwayah)) if riwayah else {}
    first, more = split(rows, cap, rng)
    reps = [dict(first[i], repeat=True) for i in sorted(rng.choice(len(first), min(repeats, len(first)), replace=False))]
    items = [dict(r, page="first") for r in first + reps] + [dict(r, page="more") for r in more]
    names = [f"{prefix}{n:04d}" for n in rng.permutation(np.arange(first_name, first_name + len(items)))]
    for name, it in zip(names, items):
        it["task_id"] = name
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "_analyst").mkdir(exist_ok=True)
    by_file = collections.defaultdict(list)
    for it in items:
        by_file[it["file"]].append(it)
    key = []
    for f in sorted(by_file):
        y = load_audio(str(Path(audio_root) / f), 16000)
        rec = recs[f]
        for it in by_file[f]:
            s = it["site"]
            sf.write(out / "clips" / f"{it['task_id']}.wav", window(y, s), 16000, subtype="PCM_16")
            it["html"], it["place"] = words_shown(rec, s)
            share = s.get("share")
            key.append(dict(task_id=it["task_id"], page=it["page"], repeat=bool(it.get("repeat")), source=source, file=f, speaker=it["speaker"],
                            tag=rec.get("dialect") or "", age=rec.get("age") or "", gender=rec.get("gender") or "", surah=rec["surah"], ayah=rec["ayah"],
                            place=it["place"], word_index=s["word"], nasal_start="" if s.get("whole") else round(s["n0"], 3),
                            nasal_end="" if s.get("whole") else round(s["n1"], 3),
                            loose="" if s.get("whole") else bool(s.get("loose")), module=it["module"], module_failure=it["failure"],
                            plain_noon_share="" if share is None else f"{share:.6f}",
                            share_above_anta_limit="" if share is None else share > SHARE_AT,
                            reader_riwayah_call=(riw.get(it["speaker"]) or {}).get("call", ""), source_label=rec.get("label") or ""))
    pages = {}
    for pg in ("first", "more"):
        pages[pg] = [it for it in items if it["page"] == pg]
        rng.shuffle(pages[pg])
    pre = {r["task_id"]: r for r in csv.DictReader(open(a.prelabels, encoding="utf-8"))} if a.prelabels else {}
    use = {x for x in a.thin.split(",") if x}
    use_warsh = use if a.thin_warsh is None else {x for x in a.thin_warsh.split(",") if x}
    back, audit = thin(pages["more"], pre, riw, use, use_warsh, a.audit) if pre and (use or use_warsh) else (set(), set())
    pages["more-rest"] = [it for it in pages["more"] if it["task_id"] in back]
    pages["more"] = [it for it in pages["more"] if it["task_id"] not in back]
    where = {it["task_id"]: pg for pg in pages for it in pages[pg]}
    if pre:
        for k in key:
            r = pre.get(k["task_id"]) or {}
            k.update(pre_label=r.get("pre_label", ""), n_score=r.get("n_score", ""), model_kind=r.get("model_kind", ""),
                     teachers_page=where[k["task_id"]], heard_as_a_check=k["task_id"] in audit)
    key.sort(key=lambda k: k["task_id"])
    with open(out / "_analyst" / "PRIVATE_key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    order = [pg for pg, *_ in PAGES if pages.get(pg)]
    with open(out / "tasks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "clip", "page", "verse", "place"])
        w.writerows([it["task_id"], f"clips/{it['task_id']}.wav", pg, f"{recs[it['file']]['surah']}:{recs[it['file']]['ayah']}", it["place"]]
                    for pg in order for it in pages[pg])
    with open(out / "labels_TEMPLATE.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "kind", "verdict", "other_riwayah", "notes"])
        w.writerows([it["task_id"], "", "", "", ""] for pg in order for it in pages[pg])
    (out / "label.html").write_text(page(pages["first"], f"{source}-first", "The noon before ta: first set", "النون قبل التاء: المجموعة الأولى", a.font), encoding="utf-8")
    if pages["more"]:
        (out / "label_more.html").write_text(page(pages["more"], f"{source}-more", "The noon before ta: second set", "النون قبل التاء: المجموعة الثانية", a.font), encoding="utf-8")
    if pages["more-rest"]:
        (out / "label_more_rest.html").write_text(page(pages["more-rest"], f"{source}-more-rest", "The noon before ta: remaining clips", "النون قبل التاء: المقاطع الباقية", a.font), encoding="utf-8")
    if a.font and a.font_licence:
        shutil.copyfile(a.font_licence, out / "FONT_LICENSE.txt")
    people = len({it["speaker"] for it in items if not it["speaker"].lower().endswith("unknown")})
    who = dict(recordquran=("volunteers of all ages, most of them not trained reciters", "متطوعين من أعمار مختلفة أكثرهم غير متخصصين"),
               retasy=("learners who are not native speakers of Arabic", "متعلمين من غير الناطقين بالعربية")).get(source, ("new readers", "قرّاء جدد"))
    one = len({(recs[it["file"]]["surah"], recs[it["file"]]["ayah"]) for it in items}) == 1
    verses = ("of one verse", "من آية واحدة") if one else ("from many verses", "من آيات كثيرة")
    n1, n2, n3 = len(pages["first"]), len(pages["more"]), len(pages["more-rest"])
    (out / "PROTOCOL.md").write_text(PROTOCOL.format(
        intro=INTRO[0].format(n=n1, verses=verses[0], people=who[0]), page="label.html", more=MORE.format(n=n2) if n2 else "",
        tail=TAIL[0] if reps else TAIL[1]), encoding="utf-8")
    (out / "PROTOCOL_ar.md").write_text(PROTOCOL_AR.format(
        intro=INTRO_AR[0].format(n=n1, verses=verses[1], people=who[1]), page="label.html", more=MORE_AR.format(n=n2) if n2 else "",
        tail=TAIL_AR[0] if reps else TAIL_AR[1]), encoding="utf-8")
    if n2:
        (out / "PROTOCOL_more.md").write_text(PROTOCOL.format(
            intro=INTRO[1].format(n=n2, verses=verses[0]), page="label_more.html", more="", tail=TAIL[1]), encoding="utf-8")
        (out / "PROTOCOL_more_ar.md").write_text(PROTOCOL_AR.format(
            intro=INTRO_AR[1].format(n=n2, verses=verses[1]), page="label_more.html", more="", tail=TAIL_AR[1]), encoding="utf-8")
    if n3:
        (out / "PROTOCOL_more_rest.md").write_text(PROTOCOL.format(
            intro=INTRO[2].format(n=n3, verses=verses[0]), page="label_more_rest.html", more="", tail=TAIL[1]), encoding="utf-8")
        (out / "PROTOCOL_more_rest_ar.md").write_text(PROTOCOL_AR.format(
            intro=INTRO_AR[2].format(n=n3, verses=verses[1]), page="label_more_rest.html", more="", tail=TAIL_AR[1]), encoding="utf-8")
    n_whole = sum(1 for r in rows if r["site"].get("whole"))
    counts = dict(source=source, recordings_followed=len(recs) - n_whole, recordings_given_whole=n_whole, recordings_left_out=dict(left),
                  places=len(rows), readers_with_id=people,
                  first_page=len(pages["first"]), of_which_repeats=len(reps), second_page=len(pages["more"]), held_back=len(pages["more-rest"]),
                  clips=len(items),
                  module=dict(collections.Counter(r["module"] for r in rows)),
                  hours=round(sum(sf.info(str(p)).duration for p in (out / "clips").glob("*.wav")) / 3600, 2))
    if pre:
        counts["pre_labels"] = {pg: dict(collections.Counter(k["pre_label"] for k in key if k["teachers_page"] == pg and not k["repeat"])) for pg in order}
        counts["pre_labels_used_to_leave_clips_out"] = dict(readers=sorted(use), readers_called_warsh_or_mixed=sorted(use_warsh), share_still_heard=a.audit)
        counts["second_page_heard_as_a_check"] = dict(collections.Counter(k["pre_label"] for k in key if k["heard_as_a_check"]))
    (out / "_analyst" / "counts.json").write_text(json.dumps(counts, indent=1, ensure_ascii=False), encoding="utf-8")
    font_line = ("\n\nThe Arabic words are shown in Amiri Quran (SIL Open Font License 1.1, see FONT_LICENSE.txt)." if a.font else "")
    (out / "CREDITS.md").write_text("# Where these recordings come from\n\n" + CREDITS.get(source, "Source: " + source) + "\n\n" + CHANGES
                                    + font_line + "\n", encoding="utf-8")
    calls = collections.Counter((riw.get(sp) or {}).get("call", "not checked") for sp in {it["speaker"] for it in items})
    clips_by_call = collections.Counter(k["reader_riwayah_call"] or "not checked" for k in key)
    lines = [f"# Analyst's notes: noon before ta, {source}", "",
             "Not for the teachers.  `PRIVATE_key.csv` says which recording, reader and place each clip is, what the",
             "module says there (never shown to the teachers) and the model's plain-noon share at the nasal.",
             "The share's limit of 0.0296 was set for «أَنتَ» in 5:109 only; the column that compares against it is a",
             "description here, not a rule.", "",
             f"- recordings the model followed: {len(recs) - n_whole}; left out: {dict(left) or 'none'}",
             f"- recordings the model could not follow that are given whole (module column: not followed): {n_whole}",
             f"- places with a noon before ta: {len(rows)}, from {people} readers with an id",
             f"- first page: {len(pages['first'])} clips, {len(reps)} of them repeats; second page: {len(pages['more'])} clips"
             + (f"; held back: {n3} clips" if n3 else ""),
             f"- what the module says at these places: {dict(collections.Counter(r['module'] for r in rows))}",
             f"- readers by riwayah call (riwayah.py, from the heard script, not from a listener): {dict(sorted(calls.items()))}",
             f"- clips by their reader's riwayah call: {dict(sorted(clips_by_call.items()))}",
             f"- clip audio: {counts['hours']} hours"]
    if pre:
        lines += [f"- the model's pre-labels (docs/PRELABEL_PROTOCOL.md; never shown to the teachers), by page: {counts['pre_labels']}",
                  f"- pre-labels that leave clips out of the second page: {sorted(use) or 'none'}"
                  + (f" (for readers called Warsh-like or mixed: {sorted(use_warsh) or 'none'})" if use_warsh != use else ""),
                  f"- pre-labelled places the teachers still hear on the second page, unmarked: {counts['second_page_heard_as_a_check']}",
                  "- columns added to the key: pre_label, n_score, model_kind (the model's own reading of the kind),",
                  "  teachers_page (first, more, more-rest) and heard_as_a_check"]
    lines += ["",
              "Score returned labels with `python scripts/ikhfa/kit2_score.py _analyst/PRIVATE_key.csv labels2_....csv ...`."]
    (out / "_analyst" / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if riwayah:
        shutil.copyfile(riwayah, out / "_analyst" / "riwayah.json")
    if a.zips:
        counts["zips"] = zips(out, pages)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
