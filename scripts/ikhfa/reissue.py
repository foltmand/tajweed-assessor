"""Re-issue the teachers' blind sets for another teacher: the same places under new names and in a new order.

The first teacher worked through four sets in one order and the last of them is the one that matters
most here («أَنتَ»).  A second teacher gets every set again with

  - the sets in another order, under new set numbers ("Set 1 of 4" ...), stated in the pages and the
    instructions;
  - every clip under a new name and in a new random order on its page;
  - new repeats: as many as the first copy had, drawn by the same rule from clips that were not
    repeated in an earlier copy, and at least GAP clips away from their first hearing;
  - its own storage key in the browser and its own name for the downloaded label file.

The clips themselves are copied byte for byte from the zip the first teacher received, and the pages
keep their text, answers and behaviour.  So both teachers judge the same places, and a returned label
file is turned back into the first copy's names with `translate` and scored with the scorers that
exist (kit_kappa.py, kit2_score.py, `tajweed kappa`).

    python scripts/ikhfa/reissue.py build OUT --copy 2 --seed 20261224 --order anta,first,more,r5 \
        --anta ZIP KEY --first ZIP KEY --more ZIP KEY --r5 ZIP KEY [--avoid EARLIER_MAP.csv ...] [--listen]
    python scripts/ikhfa/reissue.py translate OUT/_analyst/MAP_PRIVATE.csv RETURNED.csv TRANSLATED.csv
    python scripts/ikhfa/reissue.py listening [OUT/_analyst/MAP_PRIVATE.csv] RETURNED.csv SET.zip
    python scripts/ikhfa/reissue.py add-listening SET.zip OUT.zip

ZIP is a set's zip as the first teacher received it, KEY its private key.  `build` writes into OUT

    teacher<copy>-set<n>.zip          one per set, for the teacher (a folder set<n>/ with the page, the
                                      instructions and the clips; no key and no map)
    _analyst/MAP_PRIVATE.csv          set, position on the page, new name, first copy's name, repeat or not
    _analyst/KEY_<sets>.csv           the first copy's private key plus this copy's repeats: the key to
                                      give the scorers, for both teachers at once
    _analyst/counts.json              counts, the seed, checksums of what went in and what came out

`--listen` adds a record of listening to the pages (how often each clip was started and how many
seconds of it were played), saved as two more columns of the label file and stated on the page and in
the instructions.  Without it the pages are the first copy's pages.  `listening` reads that record in
a returned file beside the lengths of the set's clips: how many clips were never started, how many
were played for less than half or less than the whole of their length, and the same by quarter of the
page.  The record counts what was played in the page.  It does not say how well anyone listened.
SET.zip is the set as the teacher received it; with the map of a copy made here, the clips are also
checked against it.

`add-listening` writes a set's zip again with that record added, for a set that was not made here (a
set of kit.py, kit2.py, kit3.py or the all-rules kit): the page and the two instruction files change
as under `--listen`, and every other file is copied byte for byte.

A third copy passes the second copy's map with --avoid, so that its repeats are new again.
"""
import argparse, collections, csv, hashlib, io, json, re, statistics, sys, wave, zipfile
from pathlib import Path

import numpy as np

GAP = 10                                 # the two hearings of a repeated clip are at least this many clips apart
KITS = ("anta", "first", "more", "r5")   # fixed order: a set's draw does not depend on where the set comes
STAMP = (2026, 12, 24, 0, 0, 0)          # one time for every zip entry, so a second build gives the same zips
SHORT = 0.3                              # seconds a record may fall short of a clip's length and still count as the whole clip
AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

# What a set's zip looks like: its folder inside the zip, its page, and the column of the private key by
# which its repeats were drawn (None: all at random).
SOURCE = {
    "anta": dict(folder="anta-blind-set/", page="label.html", strata="kind_qdat_bench", download='l.download="labels_"+',
                 title="<title>Noon of anta: blind labelling</title>",
                 head=("<h2>The noon of «أَنتَ» (Al-Ma'idah 109)</h2><h2 dir=\"rtl\" lang=\"ar\">نون «أَنتَ» (المائدة ١٠٩)</h2>",
                       "<h2>Set {n} of {of}: the noon of «أَنتَ» (Al-Ma'idah 109)</h2><h2 dir=\"rtl\" lang=\"ar\">المجموعة {n_ar} من {of_ar}: نون «أَنتَ» (المائدة ١٠٩)</h2>")),
    "first": dict(folder="noon-ta-blind-set/", page="label.html", strata=None, download='l.download="labels2_recordquran-first_"+',
                  title="<title>Noon before ta: blind labelling</title>",
                  head=("<h2>The noon before ta: first set</h2><h2 dir=\"rtl\" lang=\"ar\">النون قبل التاء: المجموعة الأولى</h2>",
                        "<h2>Set {n} of {of}: the noon before ta</h2><h2 dir=\"rtl\" lang=\"ar\">المجموعة {n_ar} من {of_ar}: النون قبل التاء</h2>")),
    "more": dict(folder="noon-ta-blind-set-more/", page="label_more.html", strata=None, download='l.download="labels2_recordquran-more_"+',
                 title="<title>Noon before ta: blind labelling</title>",
                 head=("<h2>The noon before ta: second set</h2><h2 dir=\"rtl\" lang=\"ar\">النون قبل التاء: المجموعة الثانية</h2>",
                       "<h2>Set {n} of {of}: the noon before ta</h2><h2 dir=\"rtl\" lang=\"ar\">المجموعة {n_ar} من {of_ar}: النون قبل التاء</h2>")),
    "r5": dict(folder="", page="label.html", strata=None, download='a.download = "labels_" + name + ".csv";',
               title="<title>Tajweed labelling</title>",
               head=("<main>\n<header>",
                     "<main>\n<p class=\"muted\">Set {n} of {of} / <span class=\"ar\">المجموعة {n_ar} من {of_ar}</span></p>\n<header>")),
}

ORDER_EN = "This is set {n} of {of}. Please work through the sets in their order, set 1 first.\n"
ORDER_AR = "هذه هي المجموعة {n_ar} من {of_ar}. يُرجى إنجاز المجموعات بترتيبها، بدءًا بالمجموعة ١.\n"
LISTEN_EN = "\nThe page also notes how often and for how long each clip was played, and saves that in your file.\n"
LISTEN_AR = "\nوتسجّل الصفحة أيضًا عدد مرات تشغيل كل مقطع ومدة الاستماع إليه، ويُحفظ ذلك في ملفك.\n"

# The instructions: (old, new) pairs, each of which must stand in the file exactly once.  The texts lose what
# named the first copy's order ("part 2", "first set", "second set", `label_more.html`) and gain the set
# number and the name of the file to return.
NOON_AR_TITLE = "# النون قبل التاء عند قرّاء جدد: تقييم دون معرفة المصدر، الجزء الثاني\n"
TEXTS = {
    "anta": {
        "PROTOCOL.md": [
            ("# How the noon of «أَنتَ» is read: blind labelling\n",
             "# Set {n} of {of}. How the noon of «أَنتَ» is read: blind labelling\n\n" + ORDER_EN),
            ("return the file `labels_<your name>.csv`.", "return the file `set{n}_labels_<your name>.csv`."),
        ],
        "PROTOCOL_ar.md": [
            ("# كيفية أداء نون «أَنتَ»: تقييم دون معرفة المصدر\n",
             "# المجموعة {n_ar} من {of_ar}. كيفية أداء نون «أَنتَ»: تقييم دون معرفة المصدر\n\n" + ORDER_AR),
            ("وأرسل الملف `labels_<اسمك>.csv`.", "وأرسل الملف `set{n}_labels_<اسمك>.csv`."),
        ],
    },
    "first": {
        "PROTOCOL.md": [
            ("# The noon before ta in new readers: blind labelling, part 2\n",
             "# Set {n} of {of}. The noon before ta in new readers: blind labelling\n\n" + ORDER_EN),
            ("Thank you for helping. This part has ", "Thank you for helping. This set has "),
            ("   A second set of 403 more clips, from the readers who recorded most, comes as its own zip with the page"
             " `label_more.html`. Do it after the first set, as far as your time allows.\n", ""),
            ("7. Press \"Download labels\" and return the file.\n",
             "7. Press \"Download labels\" and return the file `set{n}_labels_<your name>.csv`.\n"),
        ],
        "PROTOCOL_ar.md": [
            (NOON_AR_TITLE, "# المجموعة {n_ar} من {of_ar}. النون قبل التاء عند قرّاء جدد: تقييم دون معرفة المصدر\n\n" + ORDER_AR),
            ("في هذا الجزء ", "في هذه المجموعة "),
            ("   وتأتي في ملف مضغوط آخر مجموعة ثانية فيها 403 مقطعًا آخر للقرّاء الأكثر تسجيلًا (الصفحة `label_more.html`)،"
             " تُنجَز بعد الأولى بقدر ما يتيسّر.\n", ""),
            ("٧. اضغط «تنزيل النتائج» وأرسل الملف.\n", "٧. اضغط «تنزيل النتائج» وأرسل الملف `set{n}_labels_<اسمك>.csv`.\n"),
        ],
    },
    "more": {
        "PROTOCOL.md": [
            ("# The noon before ta in new readers: blind labelling, part 2\n",
             "# Set {n} of {of}. The noon before ta in new readers: blind labelling\n\n" + ORDER_EN),
            ("This is the second set of this part: 403 more short clips from many verses, read by the people who recorded most,"
             " in random order.",
             "This set has 403 short clips from many verses, read by volunteers, most of them not trained reciters,"
             " in random order."),
            ("Open `label_more.html`", "Open `label.html`"),
            ("6. Press \"Download labels\" and return the file.\n",
             "6. Press \"Download labels\" and return the file `set{n}_labels_<your name>.csv`.\n"),
        ],
        "PROTOCOL_ar.md": [
            (NOON_AR_TITLE, "# المجموعة {n_ar} من {of_ar}. النون قبل التاء عند قرّاء جدد: تقييم دون معرفة المصدر\n\n" + ORDER_AR),
            ("هذه هي المجموعة الثانية من هذا الجزء: 403 مقطعًا قصيرًا آخر من آيات كثيرة، بأصوات القرّاء الأكثر تسجيلًا، بترتيب عشوائي.",
             "في هذه المجموعة 403 مقطعًا قصيرًا من آيات كثيرة، بأصوات متطوعين أكثرهم غير متخصصين، بترتيب عشوائي."),
            ("افتح الملف `label_more.html`", "افتح الملف `label.html`"),
            ("٦. اضغط «تنزيل النتائج» وأرسل الملف.\n", "٦. اضغط «تنزيل النتائج» وأرسل الملف `set{n}_labels_<اسمك>.csv`.\n"),
        ],
    },
    "r5": {
        "PROTOCOL.md": [
            ("# Blind labelling protocol\n", "# Set {n} of {of}. Blind labelling protocol\n\n" + ORDER_EN),
            ("return the file `labels_<your name>.csv`.", "return the file `set{n}_labels_<your name>.csv`."),
        ],
        "PROTOCOL_ar.md": [
            ("# تعليمات التقييم (كل معلّم يقيّم منفردًا دون اطلاع على تقييم غيره)\n",
             "# المجموعة {n_ar} من {of_ar}. تعليمات التقييم (كل معلّم يقيّم منفردًا دون اطلاع على تقييم غيره)\n\n" + ORDER_AR),
            ("وأرسل الملف `labels_<اسمك>.csv`.", "وأرسل الملف `set{n}_labels_<اسمك>.csv`."),
        ],
    },
}

# The record of listening (--listen).  [starts, seconds played] per clip, kept beside the answers under its
# own storage key, written as two more columns of the label file and read back by "Load a saved file".
# Seconds are the sum of the steps of the playback position while the clip plays (a jump back or a jump of
# 1.5 s or more is not counted), credited to the clip that was started.
LISTEN_NOON = """const LKEY=KEY+"-listen";let L={};try{L=JSON.parse(localStorage.getItem(LKEY))||{}}catch(e){}
function keepL(){try{localStorage.setItem(LKEY,JSON.stringify(L))}catch(e){}}
(function(){const au=$("au");let last=null,cur=null;
 const add=()=>{const now=au.currentTime;if(cur!==null&&last!==null&&now>last&&now-last<1.5)L[cur][1]+=now-last;last=au.paused||au.ended?null:now};
 au.addEventListener("play",()=>{cur=TASKS[S.i];(L[cur]||(L[cur]=[0,0]))[0]++;last=au.ended?0:au.currentTime;keepL()});
 au.addEventListener("timeupdate",add);au.addEventListener("pause",()=>{add();keepL()});au.addEventListener("ended",()=>{add();keepL()});
 au.addEventListener("emptied",()=>{last=null;cur=null;keepL()});window.addEventListener("pagehide",keepL)})();
"""
LISTEN_R5 = """const LKEY = KEY + "-listen"; let listen = {};
try { listen = JSON.parse(localStorage.getItem(LKEY)) || {}; } catch (e) {}
function keepListen() { try { localStorage.setItem(LKEY, JSON.stringify(listen)); } catch (e) {} }
(function () {
  const au = $("audio"); let last = null, cur = null;
  const add = () => {
    const now = au.currentTime;
    if (cur !== null && last !== null && now > last && now - last < 1.5) listen[cur][1] += now - last;
    last = au.paused || au.ended ? null : now;
  };
  au.addEventListener("play", () => {
    cur = TASKS[state.at].task_id; (listen[cur] || (listen[cur] = [0, 0]))[0]++; last = au.ended ? 0 : au.currentTime; keepListen();
  });
  au.addEventListener("timeupdate", add);
  au.addEventListener("pause", () => { add(); keepListen(); });
  au.addEventListener("ended", () => { add(); keepListen(); });
  au.addEventListener("emptied", () => { last = null; cur = null; keepListen(); });
  window.addEventListener("pagehide", keepListen);
})();
"""
NOTE_EN = " The file also notes how often and for how long each clip was played."
NOTE_AR = " ويُسجَّل في الملف أيضًا عدد مرات تشغيل كل مقطع ومدة الاستماع إليه."
LOAD_NOON = ('for(const r of R.slice(1)){const t=r[0];if(TASKS.includes(t)){const a={};',
             'for(const r of R.slice(1)){const t=r[0];if(TASKS.includes(t)){const hp=+col(r,"plays")||0,hs=+col(r,"seconds_played")||0;'
             'if(hp||hs){const h=L[t]||[0,0];L[t]=[Math.max(h[0],hp),Math.max(h[1],hs)]}const a={};')
LISTEN = {
    "anta": [
        ('let rows=["task_id,kind,verdict,notes"];for(const t of TASKS){const a=S.a[t]||{};rows.push([t,a.kind||"",a.verdict||"",q(a.note)].join(","))}',
         'let rows=["task_id,kind,verdict,notes,plays,seconds_played"];for(const t of TASKS){const a=S.a[t]||{},h=L[t]||[0,0];'
         'rows.push([t,a.kind||"",a.verdict||"",q(a.note),h[0],Math.round(h[1]*10)/10].join(","))}'),
        ('for(const g of GENERAL)rows.push([g[0],"",S.g[g[0]]||"",q(S.g.note)].join(","));',
         'for(const g of GENERAL)rows.push([g[0],"",S.g[g[0]]||"",q(S.g.note)].join(",")+",,");'),
        LOAD_NOON,
        ('save();$("lf").value="";', 'save();keepL();$("lf").value="";'),
        ("general();show();\n</script>", "general();show();\n" + LISTEN_NOON + "</script>"),
    ],
    "first": [
        ('let rows=["task_id,kind,verdict,other_riwayah,notes"];for(const t of TASKS){const a=S.a[t]||{};'
         'rows.push([t,a.kind||"",a.verdict||"",a.riw?"yes":"",q(a.note)].join(","))}',
         'let rows=["task_id,kind,verdict,other_riwayah,notes,plays,seconds_played"];for(const t of TASKS){const a=S.a[t]||{},h=L[t]||[0,0];'
         'rows.push([t,a.kind||"",a.verdict||"",a.riw?"yes":"",q(a.note),h[0],Math.round(h[1]*10)/10].join(","))}'),
        LOAD_NOON,
        ('save();$("lf").value="";', 'save();keepL();$("lf").value="";'),
        ("\nshow();\n</script>", "\nshow();\n" + LISTEN_NOON + "</script>"),
    ],
    "r5": [
        ('  return "task_id,label,notes\\r\\n" + TASKS.map(t => {\n'
         '    const c = state.labels[t.task_id] || {}; return [t.task_id, c.label || "", c.notes || ""].map(cell).join(",");',
         '  return "task_id,label,notes,plays,seconds_played\\r\\n" + TASKS.map(t => {\n'
         '    const c = state.labels[t.task_id] || {}, h = listen[t.task_id] || [0, 0];\n'
         '    return [t.task_id, c.label || "", c.notes || "", h[0], Math.round(h[1] * 10) / 10].map(cell).join(",");'),
        ('      if (known.has(x[0]) && (ok.has(x[1]) || x[2])) state.labels[x[0]] = {label: ok.has(x[1]) ? x[1] : "", notes: x[2] || ""};\n    });\n',
         '      if (known.has(x[0]) && (ok.has(x[1]) || x[2])) state.labels[x[0]] = {label: ok.has(x[1]) ? x[1] : "", notes: x[2] || ""};\n'
         '      if (known.has(x[0]) && (+x[3] || +x[4])) {\n'
         '        const h = listen[x[0]] || [0, 0]; listen[x[0]] = [Math.max(h[0], +x[3] || 0), Math.max(h[1], +x[4] || 0)];\n'
         '      }\n    });\n    keepListen();\n'),
        ("if (TASKS.length) show(state.at || 0, false);\n</script>", LISTEN_R5 + "if (TASKS.length) show(state.at || 0, false);\n</script>"),
        ("download the file when you finish (or at any time, as a backup).</p>",
         "download the file when you finish (or at any time, as a backup)." + NOTE_EN
         + '<span class="ar" dir="rtl" style="display:block">' + NOTE_AR.strip() + "</span></p>"),
    ],
}
for _k in ("anta", "first"):
    LISTEN[_k] = LISTEN[_k] + [
        ('brings the answers of such a file back, here or on another computer.<br>',
         'brings the answers of such a file back, here or on another computer.' + NOTE_EN + '<br>'),
        ("هنا أو على حاسوب آخر.</span></p>", "هنا أو على حاسوب آخر." + NOTE_AR + "</span></p>"),
    ]
LISTEN["more"] = LISTEN["first"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def page_listens(kit, page):
    """The page with the record of listening."""
    for old, new in LISTEN[kit]:
        page = swap(page, old, new, kit + " page, record of listening")
    return page


def text_listens(name, text):
    """The instructions with the line that says what the page records."""
    return text.rstrip("\n") + "\n" + (LISTEN_AR if name.endswith("_ar.md") else LISTEN_EN)


def swap(text, old, new, what):
    """Replace old by new; old must stand in the text exactly once."""
    if text.count(old) != 1:
        sys.exit(f"{what}: expected once, found {text.count(old)} times: {old[:70]!r}")
    return text.replace(old, new)


def read_csv(b):
    """Rows and line ending of a CSV file, after a check that writing them again gives the same bytes."""
    text = b.decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if write_csv(rows, nl) != b:
        sys.exit("a CSV file of the source is not written the way this tool writes")
    return rows, nl


def write_csv(rows, nl):
    f = io.StringIO(newline="")
    csv.writer(f, lineterminator=nl).writerows(rows)
    return f.getvalue().encode("utf-8")


def page_tasks(kit, page):
    """The clips of a page in its order, and what the page shows for each (the words of a noon clip, the
    whole task of an all-rules clip, nothing for «أَنتَ»).  Returns also the exact text to replace."""
    if kit == "r5":
        m = re.search(r"^const TASKS = (\[.*\]);$", page, re.M)
        tasks = json.loads(m.group(1))
        if json.dumps(tasks, ensure_ascii=False) != m.group(1):
            sys.exit("r5: the page's task list is not written the way this tool writes it")
        return [t["task_id"] for t in tasks], {t["task_id"]: t for t in tasks}, [(m.group(1), "tasks")]
    m = re.search(r"const TASKS=(\[[^\]]*\]), KINDS=", page)
    order = json.loads(m.group(1))
    if json.dumps(order) != m.group(1):
        sys.exit(f"{kit}: the page's clip list is not written the way this tool writes it")
    parts, text = [(m.group(1), "order")], {}
    t = re.search(r", TEXT=(\{.*\});\n", page)
    if t:
        text = json.loads(t.group(1))
        if json.dumps(text, ensure_ascii=False) != t.group(1) or list(text) != order:
            sys.exit(f"{kit}: the page's words are not written the way this tool writes them")
        parts.append((t.group(1), "text"))
    return order, text, parts


def first_names(kit, key, order):
    """Clip name -> the name under which the same clip stands for the first time in the first copy."""
    if kit == "r5":
        return {t: key[t]["repeat_of"] or t for t in order}
    ident = (lambda r: r["clip"]) if kit == "anta" else (lambda r: (r["file"], r["word_index"]))
    first = {ident(key[t]): t for t in order if key[t]["repeat"] != "True"}
    return {t: first[ident(key[t])] for t in order}


def draw_repeats(rng, key, firsts, old_repeats, taken, strata):
    """As many repeats as the first copy had, in each stratum, from clips not repeated before."""
    stratum = (lambda t: key[t][strata]) if strata else (lambda t: "")
    want = collections.Counter(stratum(t) for t in old_repeats)
    out = []
    for s in sorted(want):
        pool = sorted(t for t in firsts if stratum(t) == s and t not in taken)
        if len(pool) < want[s]:
            sys.exit(f"too few clips left to draw {want[s]} new repeats" + (f" of {s}" if s else ""))
        out += [pool[i] for i in sorted(rng.choice(len(pool), want[s], replace=False).tolist())]
    return out, dict(want)


def page_order(rng, n, pairs):
    """A random order of n items in which the two items of every pair are at least GAP apart."""
    for _ in range(100000):
        order = rng.permutation(n).tolist()
        pos = {j: i for i, j in enumerate(order)}
        if all(abs(pos[a] - pos[b]) >= GAP for a, b in pairs):
            return order
    sys.exit("no order found that keeps the repeats apart")


def zip_bytes(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=STAMP)
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, files[name])
    return buf.getvalue()


def build_set(kit, zip_path, key_path, n, of, copy, prefix, seed, avoid, listen):
    src = SOURCE[kit]
    raw = Path(zip_path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if any(not i.filename.startswith(src["folder"]) for i in z.infolist()):
            sys.exit(f"{kit}: the zip is not the folder {src['folder']}")
        files = {i.filename[len(src["folder"]):]: z.read(i) for i in z.infolist() if not i.is_dir()}
    key_rows = list(csv.DictReader(open(key_path, encoding="utf-8", newline="")))
    key = {r["task_id"]: r for r in key_rows}
    page = files[src["page"]].decode("utf-8")
    order, shown, parts = page_tasks(kit, page)
    if sorted(f"clips/{t}.wav" for t in order) != sorted(f for f in files if f.startswith("clips/")) or any(t not in key for t in order):
        sys.exit(f"{kit}: the page, the clips and the private key do not name the same clips")
    first_of = first_names(kit, key, order)
    firsts = sorted(t for t in order if first_of[t] == t)
    old_repeats = sorted(first_of[t] for t in order if first_of[t] != t)
    for t in order:                      # a repeat is the same audio, so leaving the old repeats out loses nothing
        if files[f"clips/{t}.wav"] != files[f"clips/{first_of[t]}.wav"]:
            sys.exit(f"{kit}: {t} is not the audio of {first_of[t]}")
    rng = np.random.default_rng([seed, KITS.index(kit)])
    repeats, by_stratum = draw_repeats(rng, key, firsts, old_repeats, set(old_repeats) | avoid, src["strata"])
    items = [(t, False) for t in firsts] + [(t, True) for t in repeats]
    names = [f"{prefix}{k}" for k in rng.permutation(np.arange(1000, 1000 + len(items))).tolist()]
    at = {t: i for i, (t, rep) in enumerate(items) if not rep}
    pairs = [(at[t], i) for i, (t, rep) in enumerate(items) if rep]
    new_order = page_order(rng, len(items), pairs)
    fmt = dict(n=n, of=of, n_ar=str(n).translate(AR), of_ar=str(of).translate(AR))

    out = {}
    for i in new_order:
        out[f"clips/{names[i]}.wav"] = files[f"clips/{items[i][0]}.wav"]
    # the page
    ids = [names[i] for i in new_order]
    olds = [items[i][0] for i in new_order]
    for old_text, what in parts:
        if what == "order":
            page = swap(page, "const TASKS=" + old_text + ", KINDS=", "const TASKS=" + json.dumps(ids) + ", KINDS=", kit + " page")
        elif what == "text":
            page = swap(page, ", TEXT=" + old_text + ";\n", ", TEXT=" + json.dumps({a: shown[b] for a, b in zip(ids, olds)}, ensure_ascii=False) + ";\n", kit + " page")
        else:
            tasks = [dict(shown[b], task_id=a, clip=f"clips/{a}.wav") for a, b in zip(ids, olds)]
            page = swap(page, "const TASKS = " + old_text + ";", "const TASKS = " + json.dumps(tasks, ensure_ascii=False) + ";", kit + " page")
    store = f"copy{copy}-set{n}"
    if kit == "r5":
        m = re.findall(r'const SET = "[^"]+";', page)
        page = swap(page, m[0] if len(m) == 1 else "const SET = ", f'const SET = "{store}";', kit + " page")
        page = swap(page, src["download"], f'a.download = "set{n}_labels_" + name + ".csv";', kit + " page")
    else:
        m = re.findall(r'KEY="[^"]+"', page)
        page = swap(page, m[0] if len(m) == 1 else 'KEY="', f'KEY="tajweed-{store}"', kit + " page")
        page = swap(page, src["download"], f'l.download="set{n}_labels_"+', kit + " page")
    page = swap(page, src["title"], "<title>" + f"Set {n} of {of}: " + ("Tajweed labelling" if kit == "r5" else "blind labelling") + "</title>", kit + " page")
    page = swap(page, src["head"][0], src["head"][1].format(**fmt), kit + " page")
    if listen:
        page = page_listens(kit, page)
    out["label.html"] = page.encode("utf-8")
    # the instructions
    for name, pairs_ in TEXTS[kit].items():
        text = files[name].decode("utf-8")
        for old, new in pairs_:
            text = swap(text, old, new.format(**fmt), f"{kit} {name}")
        if listen:
            text = text_listens(name, text)
        out[name] = text.encode("utf-8")
    # the list of clips and the empty label file, as the source wrote them
    rows, nl = read_csv(files["tasks.csv"])
    head, by = rows[0], {r[0]: r for r in rows[1:]}
    if sorted(by) != sorted(order):
        sys.exit(f"{kit}: tasks.csv does not list the page's clips")
    c = head.index("clip")
    out["tasks.csv"] = write_csv([head] + [[a if j == 0 else (f"clips/{a}.wav" if j == c else v) for j, v in enumerate(by[b])]
                                            for a, b in zip(ids, olds)], nl)
    rows, nl = read_csv(files["labels_TEMPLATE.csv"])
    rest = [r for r in rows[1:] if r[0] not in key]             # the general questions of «أَنتَ»
    if [r[0] for r in rows[1:] if r[0] in key] != order or any(v for r in rows[1:] for v in r[1:]):
        sys.exit(f"{kit}: labels_TEMPLATE.csv is not the page's clips with empty answers")
    out["labels_TEMPLATE.csv"] = write_csv([rows[0]] + [[a] + [""] * (len(rows[0]) - 1) for a in ids] + rest, nl)
    for name in files:                   # credits, licences and fonts go along unchanged
        if not name.startswith("clips/") and name not in out and name != src["page"]:
            out[name] = files[name]
    # the private side
    first_pos = {t: i + 1 for i, t in enumerate(order)}
    rows_map = [dict(copy=copy, set=n, kit=kit, position=p + 1, task_id=names[i], original_task_id=items[i][0], repeat=items[i][1],
                     first_copy_position=first_pos[items[i][0]], sha256=sha(files[f"clips/{items[i][0]}.wav"]))
                for p, i in enumerate(new_order)]
    new_key = []
    for i in new_order:
        t, rep = items[i]
        if rep:
            new_key.append(dict(key[t], task_id=names[i], **({"repeat_of": t} if kit == "r5" else {"repeat": "True"})))
    pos = {i: p for p, i in enumerate(new_order)}
    counts = dict(kit=kit, clips=len(items), first_time=len(firsts), repeats=len(repeats), repeats_drawn_by=src["strata"] or "at random",
                  repeats_by_stratum=by_stratum if src["strata"] else None, repeats_in_first_copy=len(old_repeats),
                  smallest_gap_between_hearings=min((abs(pos[a] - pos[b]) for a, b in pairs), default=None),
                  names=f"{prefix}1000 to {prefix}{999 + len(items)}", source_zip=Path(zip_path).name, source_zip_sha256=sha(raw),
                  label_file=f"set{n}_labels_<name>.csv", storage_key=("tajweed-labels-" if kit == "r5" else "tajweed-") + store)
    return {f"set{n}/{k}": v for k, v in out.items()}, rows_map, new_key, key_rows, counts


def build(a):
    out = Path(a.out)
    order = a.order.split(",")
    prefixes = a.prefixes.split(",")
    given = {k: getattr(a, k) for k in KITS if getattr(a, k)}
    if sorted(order) != sorted(given) or len(prefixes) != len(order) or len(set(prefixes)) != len(prefixes):
        sys.exit("--order must name exactly the sets given, and --prefixes one letter for each")
    avoid = set()
    for m in a.avoid or []:
        avoid |= {r["original_task_id"] for r in csv.DictReader(open(m, encoding="utf-8", newline="")) if r["repeat"] == "True"}
    (out / "_analyst").mkdir(parents=True, exist_ok=True)
    maps, keys, counts = [], collections.OrderedDict(), collections.OrderedDict()
    for n, (kit, prefix) in enumerate(zip(order, prefixes), 1):
        zip_path, key_path = given[kit]
        files, rows_map, new_key, key_rows, c = build_set(kit, zip_path, key_path, n, len(order), a.copy, prefix, a.seed, avoid, a.listen)
        blob = zip_bytes(files)
        name = f"teacher{a.copy}-set{n}.zip"
        (out / name).write_bytes(blob)
        c.update(zip=name, zip_sha256=sha(blob), zip_megabytes=round(len(blob) / 1e6, 1))
        counts[str(n)] = c
        maps += rows_map
        k = keys.setdefault(str(Path(key_path).resolve()), dict(kits=[], rows=key_rows, new=[]))
        k["kits"].append(kit); k["new"] += new_key
        print(f"set {n}: {kit}, {c['clips']} clips ({c['first_time']} first-time, {c['repeats']} repeats), {name}, {c['zip_megabytes']} MB")
    ids = [r["task_id"] for r in maps]
    known = {r["task_id"] for k in keys.values() for r in k["rows"]}
    if len(set(ids)) != len(ids) or set(ids) & known:
        sys.exit("a new clip name is used twice or stands in a private key already")
    with open(out / "_analyst" / "MAP_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(maps[0])); w.writeheader(); w.writerows(maps)
    key_files = {}
    for k in keys.values():
        name = "KEY_" + "+".join(x for x in KITS if x in k["kits"]) + ".csv"
        with open(out / "_analyst" / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(k["rows"][0])); w.writeheader(); w.writerows(k["rows"] + k["new"])
        key_files[name] = dict(first_copy_rows=len(k["rows"]), added_repeats=len(k["new"]))
    (out / "_analyst" / "counts.json").write_text(json.dumps(dict(
        copy=a.copy, seed=a.seed, gap=GAP, order=order, record_of_listening=bool(a.listen), sets=counts, keys=key_files,
        clips=sum(c["clips"] for c in counts.values()), first_time=sum(c["first_time"] for c in counts.values()),
        repeats=sum(c["repeats"] for c in counts.values())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def translate(a):
    rows = list(csv.DictReader(open(a.map, encoding="utf-8", newline="")))
    back = {r["task_id"]: r for r in rows}
    src = list(csv.reader(open(a.returned, encoding="utf-8-sig", newline="")))
    head, body = src[0], [r for r in src[1:] if r and r[0].strip()]
    if head[0] != "task_id":
        sys.exit("the first column of the returned file is not task_id")
    unknown = [r[0] for r in body if r[0] not in back and not r[0].startswith("g_")]
    if unknown:
        sys.exit(f"{len(unknown)} names are not of this copy (wrong file or wrong copy?), the first: {unknown[:5]}")
    sets = collections.Counter(back[r[0]]["set"] for r in body if r[0] in back)
    if len(sets) != 1:
        sys.exit(f"the file holds clips of more than one set: {dict(sets)}")
    (n, _), = sets.items()
    expected = {r["task_id"] for r in rows if r["set"] == n}
    seen = [r[0] for r in body if r[0] in back]
    if len(set(seen)) != len(seen):
        sys.exit("a clip stands in the file twice")
    out = [head]
    for r in body:
        m = back.get(r[0])
        out.append(r if m is None or m["repeat"] == "True" else [m["original_task_id"]] + r[1:])   # a repeat keeps its name: the key holds it
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)
    answered = sum(bool(r[1].strip()) for r in body if r[0] in back and len(r) > 1)
    kit = next(r["kit"] for r in rows if r["set"] == n)
    print(f"set {n} ({kit}): {len(seen)} of {len(expected)} clips in the file, {answered} answered, "
          f"{sum(back[t]['repeat'] == 'True' for t in seen)} repeats; written with the first copy's names to {a.out}")
    if expected - set(seen):
        print(f"  missing from the file: {len(expected - set(seen))} clips")


def add_listening(a):
    """A set's zip again, with the record of listening in its page and its instructions and nothing else changed."""
    with zipfile.ZipFile(a.zip) as z:
        files = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    pages = [n for n in files if n.endswith(".html")]
    if len(pages) != 1:
        sys.exit("the zip must hold exactly one page")
    page = files[pages[0]].decode("utf-8")
    if "seconds_played" in page:
        sys.exit("the page records listening already")
    kits = [k for k in ("anta", "first", "r5") if LISTEN[k][0][0] in page]
    if len(kits) != 1:
        sys.exit("the page is none of the three kinds of page this tool knows")
    folder = pages[0][:pages[0].rfind("/") + 1]
    texts = sorted(n for n in files if n.startswith(folder + "PROTOCOL") and n.endswith(".md"))
    if len(texts) != 2 or sum(n.endswith("_ar.md") for n in texts) != 1:
        sys.exit("the zip must hold the instructions in English and in Arabic beside the page")
    files[pages[0]] = page_listens(kits[0], page).encode("utf-8")
    for n in texts:
        files[n] = text_listens(n, files[n].decode("utf-8")).encode("utf-8")
    blob = zip_bytes(files)
    Path(a.out).write_bytes(blob)
    print(f"{Path(a.zip).name}: a page of the kind '{kits[0]}', {sum('/clips/' in '/' + n for n in files)} clips; the page and {len(texts)} instruction "
          f"files now carry the record of listening, {len(files) - 3} other files copied unchanged; {a.out}, sha256 {sha(blob)[:16]}")


def listening(a):
    """What the record of listening in a returned file says, against the lengths of the set's clips."""
    if len(a.files) not in (2, 3):
        sys.exit("give [MAP_PRIVATE.csv] RETURNED.csv SET.zip")
    map_path, returned, zip_path = a.files if len(a.files) == 3 else [None] + a.files
    src = list(csv.DictReader(open(returned, encoding="utf-8-sig", newline="")))
    if not src or "plays" not in src[0] or "seconds_played" not in src[0]:
        sys.exit("the file holds no record of listening: its page did not keep one, or the file was filled in by hand")
    length, shas = {}, {}
    with zipfile.ZipFile(zip_path) as z:
        pages = [n for n in z.namelist() if n.endswith(".html")]
        if len(pages) != 1:
            sys.exit("the zip must hold exactly one page")
        html = z.read(pages[0]).decode("utf-8")
        m = re.search(r"^const TASKS = (\[.*\]);$", html, re.M)        # the all-rules page; else a page of the noon
        autoplay = m is not None
        order = [t["task_id"] for t in json.loads(m.group(1))] if m else json.loads(re.search(r"const TASKS=(\[[^\]]*\]), KINDS=", html).group(1))
        unknown = [r["task_id"] for r in src if r["task_id"] not in order and not r["task_id"].startswith("g_")]
        if unknown:
            sys.exit(f"{len(unknown)} names are not on this zip's page (give the file as it was returned, before translate, "
                     f"and the zip of its set), the first: {unknown[:5]}")
        folder = pages[0][:pages[0].rfind("/") + 1]
        for t in order:
            clip = z.read(f"{folder}clips/{t}.wav")
            shas[t] = sha(clip)
            with wave.open(io.BytesIO(clip)) as w:
                length[t] = w.getnframes() / w.getframerate()
    what = Path(zip_path).name
    if map_path:
        back = {r["task_id"]: r for r in csv.DictReader(open(map_path, encoding="utf-8", newline=""))}
        if any(t not in back or back[t]["sha256"] != shas[t] for t in order):
            sys.exit("the zip is not a set of the copy this map belongs to")
        what = f"set {back[order[0]]['set']} ({back[order[0]]['kit']})"
    pos = {t: i + 1 for i, t in enumerate(order)}
    body = [r for r in src if r["task_id"] in pos]

    def num(x):
        try:
            return float(x or 0)
        except ValueError:
            return 0.0

    def kind(c):
        if not c["plays"] and not c["secs"]:
            return "never"
        if c["secs"] < 0.5 * c["length"]:
            return "half"
        return "whole" if c["secs"] >= c["length"] - SHORT else "part"

    clips = [dict(t=r["task_id"], pos=pos[r["task_id"]], plays=num(r["plays"]), secs=num(r["seconds_played"]),
                  length=length[r["task_id"]], answered=any((r.get(c) or "").strip() for c in ("kind", "verdict", "label")))
             for r in body]
    if len({c["t"] for c in clips}) != len(clips):
        sys.exit("a clip stands in the file twice")
    for c in clips:
        c["kind"] = kind(c)
    print(f"{what}: {len(clips)} of {len(order)} clips in the file, {sum(c['answered'] for c in clips)} answered")
    for k, text in (("never", "never started in the page"), ("half", "played for less than half of the clip"),
                    ("part", "played for half or more, but less than the whole clip"), ("whole", "played for the whole clip or longer")):
        some = [c for c in clips if c["kind"] == k]
        line = f"  {text + ':':<56}{len(some):>5}"
        if k != "whole" and some:
            ans = sorted((c for c in some if c["answered"]), key=lambda c: c["pos"])
            line += f"   of them answered: {len(ans)}"
            if ans and k == "never":
                line += "  (" + " ".join(c["t"] for c in ans[:12]) + (" ..." if len(ans) > 12 else "") + ")"
        print(line)
    total, played = sum(c["length"] for c in clips), sum(c["secs"] for c in clips)
    print(f"  the clips last {total:.0f} s together; {played:.0f} s were played in the page ({played / total:.2f} times the audio); "
          f"starts per clip: median {statistics.median(c['plays'] for c in clips):g}, most {max(c['plays'] for c in clips):g}")
    print("  by quarter of the page, in the order of the page:")
    for q in range(4):
        lo, hi = q * len(order) // 4 + 1, (q + 1) * len(order) // 4
        part = [c for c in clips if lo <= c["pos"] <= hi]
        if part:
            print(f"    clips {lo:>3} to {hi:>3}: never started {sum(c['kind'] == 'never' for c in part):>3}, under half "
                  f"{sum(c['kind'] == 'half' for c in part):>3}, {sum(c['secs'] for c in part) / sum(c['length'] for c in part):.2f} times the audio, "
                  f"median starts {statistics.median(c['plays'] for c in part):g}")
    print(f"  Seconds are what the page counted while a clip played in it; up to about {SHORT} s can be missing when a clip is left while it plays.")
    print("  A clip played in another player leaves no record, so an empty record does not show that a clip was not heard.")
    if autoplay:
        print("  On this page \"Next\" starts the clip by itself, so every clip that was opened has at least one start.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out"); b.add_argument("--copy", type=int, required=True); b.add_argument("--seed", type=int, required=True)
    b.add_argument("--order", required=True, help="the sets in their new order, e.g. anta,first,more,r5")
    b.add_argument("--prefixes", default="p,q,r,s", help="first letter of the new clip names, one for each set in its new order")
    for k in KITS:
        b.add_argument("--" + k, nargs=2, metavar=("ZIP", "KEY"))
    b.add_argument("--avoid", action="append", help="MAP_PRIVATE.csv of an earlier copy: its repeats are not drawn again")
    b.add_argument("--listen", action="store_true", help="the pages record how often and how long each clip was played")
    t = sub.add_parser("translate")
    t.add_argument("map"); t.add_argument("returned"); t.add_argument("out")
    h = sub.add_parser("listening")
    h.add_argument("files", nargs="+", metavar="FILE", help="[MAP_PRIVATE.csv] RETURNED.csv SET.zip")
    g = sub.add_parser("add-listening")
    g.add_argument("zip"); g.add_argument("out")
    a = ap.parse_args()
    {"build": build, "translate": translate, "listening": listening, "add-listening": add_listening}[a.cmd](a)


if __name__ == "__main__":
    main()
