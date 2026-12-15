"""Blind labelling protocol for ijazah-holding teachers.

``export_tasks`` turns rule instances in a set of recordings into listening
tasks.  Teachers see only: a short audio clip, the ayah with the target word
marked, and the rule to judge.  They never see the system's output, the other
teacher's labels, or which recordings are learners vs reciters.  Task order and
ids are randomised; the mapping back to recordings and rule instances is kept
in a separate private key file for the analyst.

Output (in out_dir):
  clips/<task_id>.wav        audio from ``pad`` seconds before to ``pad`` seconds after the target
  tasks.csv                  for teachers: task_id, clip, surah, ayah, ayah_text,
                             word_number, word, rule_ar, rule_en, question, question_ar
  labels_TEMPLATE.csv        task_id,label,notes
                             (label: correct | khafi | jali | other_route | cannot_judge)
  label.html                 the same tasks as a page that plays each clip, records the label and
                             saves ``labels_<name>.csv``; it works offline, from the folder
  PRIVATE_key.csv            task_id, recording, rule_id, instance_key, start, end, stratum,
                             repeat_of, stratum_population   (do not share)
  PROTOCOL.md, PROTOCOL_ar.md  instructions for the teachers, in English and in Arabic
"""
from __future__ import annotations

import csv
import json
import random
import secrets
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from ..rules import REGISTRY

PROTOCOL = """# Blind labelling protocol

Thank you for helping validate this tajweed assessor (Hafs ʿan ʿAsim, Shatibiyyah route).

1. Work alone. Do not discuss items with the other teacher until all labels are in.
2. Open `label.html` in a browser (double-click it; it works offline and keeps your progress),
   or work from `tasks.csv` and play `clips/<task_id>.wav` yourself. Listen as often as you like.
   The target word is marked in the ayah text. The clip carries some of the recitation before
   and after it, so that the reader's pace can be heard.
3. Judge ONLY the rule named in the task, at the marked word, and give one label:
   - `correct`: the rule is applied acceptably for the Shatibiyyah route
     (any permitted wajh counts as correct, e.g. munfasil 4 or 5, ʿarid 2/4/6).
   - `khafi`: lahn khafi in this rule (e.g. ghunnah short, madd length off, ra colouring wrong).
   - `jali`: lahn jali (a letter or haraka changed, added or dropped; natural madd dropped;
     shadda dropped; a heavy letter turned into its light counterpart).
   - `other_route`: sound in another established route of Hafs (e.g. qasr al-munfasil from the
     Tayyibah) but not in the Shatibiyyah.
   - `cannot_judge`: audio unclear or the clip cuts the word.
4. Use the notes field for anything worth explaining. Do not change task ids.
5. When you finish, press "Download labels" in the page (or rename your copy of
   `labels_TEMPLATE.csv`) and return the file `labels_<your name>.csv`.

Recordings include learners and established reciters, in random order. A few clips appear
twice; judge each one as you hear it.
"""

PROTOCOL_AR = """# تعليمات التقييم (كل معلّم يقيّم منفردًا دون اطلاع على تقييم غيره)

نشكركم على المساعدة في التحقق من صحة برنامج لتقييم التجويد (رواية حفص عن عاصم من طريق الشاطبية).

١. يعمل كل معلّم منفردًا، ولا يتشاور مع المعلّم الآخر في أي مقطع حتى تُسلَّم جميع التقييمات.
٢. افتح الملف `label.html` في المتصفح (بالنقر عليه مرتين، وهو يعمل دون اتصال بالشبكة ويحفظ ما أنجزته)،
   أو اعمل من الجدول `tasks.csv` مع الملفات الصوتية في المجلد `clips`. استمع إلى المقطع ما شئت من المرات.
   الكلمة المقصودة مُعلَّمة في نص الآية، وفي المقطع شيء مما قبلها وما بعدها ليُعرف إيقاع القارئ.
٣. احكم على الحكم المذكور وحده، في الكلمة المعلَّمة وحدها، واختر واحدًا مما يأتي:
   - `correct` (صحيح): الحكم مؤدًّى أداءً مقبولًا من طريق الشاطبية، وكل وجه جائز يُعدّ صحيحًا
     (مثل توسط المنفصل أربع حركات أو خمسًا، والعارض للسكون حركتين أو أربعًا أو ستًّا).
   - `khafi` (لحن خفي): خلل في هذا الحكم (مثل نقص الغنة، أو اختلال مقدار المد، أو خطأ في تفخيم الراء وترقيقها).
   - `jali` (لحن جلي): تغيير حرف أو حركة، أو زيادة أو حذف، أو ترك المد الطبيعي، أو ترك التشديد،
     أو قلب حرف مفخَّم إلى نظيره المرقَّق.
   - `other_route` (وجه من طريق آخر): الأداء صحيح في طريق معتبر آخر لحفص (مثل قصر المنفصل من طريق الطيبة)
     لكنه ليس من طريق الشاطبية.
   - `cannot_judge` (لا يمكن الحكم): الصوت غير واضح، أو المقطع يقطع الكلمة.
٤. اكتب في خانة الملاحظات ما ترى فائدة في بيانه، ولا تغيّر أرقام المقاطع.
٥. عند الانتهاء اضغط «تنزيل التقييمات» في الصفحة وأرسل الملف `labels_<اسمك>.csv`.

المقاطع تجمع بين متعلمين وقرّاء معروفين بترتيب عشوائي. بعض المقاطع مكرر، فاحكم على كل مقطع بحسب ما تسمع.
"""

QUESTION = {
    "duration": "Is the length correct?",
    "nasal_duration": "Is the ghunnah held for its due length?",
    "nasalisation": "Is the ghunnah / nasalisation as required (present or absent)?",
    "f2": "Is the letter's tafkhim/tarqiq correct?",
    "burst": "Is the qalqalah clear (without turning into a vowel)?",
    "gemination": "Is the shadda held?",
    "pause": "Is the sakt observed (short pause without breath)?",
    "phone_identity": "Is the letter/haraka pronounced correctly?",
    "glottal_closure": "Is the tashil done correctly?",
}

QUESTION_DEFAULT = "Is the rule applied correctly?"
QUESTION_AR = {
    "duration": "هل مقدار المد أو الحركة صحيح؟",
    "nasal_duration": "هل الغنة بمقدارها الواجب؟",
    "nasalisation": "هل الغنة كما ينبغي (موجودة حيث تجب، ومنتفية حيث لا تجب)؟",
    "f2": "هل تفخيم الحرف أو ترقيقه صحيح؟",
    "burst": "هل القلقلة واضحة (دون أن تتحول إلى حركة)؟",
    "gemination": "هل التشديد مُحقَّق؟",
    "pause": "هل السكت صحيح (وقفة لطيفة بلا تنفس)؟",
    "phone_identity": "هل نُطق الحرف وحركته صحيح؟",
    "glottal_closure": "هل التسهيل صحيح؟",
}
QUESTION_AR_DEFAULT = "هل طُبِّق الحكم على الوجه الصحيح؟"
LABELS = ("correct", "khafi", "jali", "other_route", "cannot_judge")

DEFAULT_RULES = [
    "noon_ikhfa", "noon_idgham_ghunnah", "noon_idgham_no_ghunnah", "noon_iqlab", "noon_izhar",
    "meem_ikhfa_shafawi", "meem_idgham_mithlayn", "meem_izhar_shafawi", "ghunnah_mushaddadah",
    "madd_tabii", "madd_muttasil", "madd_munfasil", "madd_lazim_kalimi", "madd_arid", "madd_badal",
    "madd_silah_kubra", "qalqalah_sughra", "qalqalah_kubra", "ra_tafkhim_tarqiq", "lam_jalalah",
    "tafkhim_itbaq", "tafkhim_istila", "shaddah", "short_vowel",
]


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tajweed labelling</title>
<style>
body { font-family: system-ui, "Segoe UI", Tahoma, sans-serif; margin: 0; background: #f6f5f1; color: #1f2328; }
main { max-width: 880px; margin: 0 auto; padding: 16px; }
header, nav, .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 10px 0; }
header { justify-content: space-between; }
input[type=text] { font: inherit; padding: 6px 8px; border: 1px solid #b9b6ad; border-radius: 6px; }
#notes { width: 100%; box-sizing: border-box; }
button { font: inherit; padding: 8px 12px; border: 1px solid #b9b6ad; border-radius: 6px; background: #fff; cursor: pointer; }
button:focus-visible, input:focus-visible { outline: 3px solid #1a5fb4; outline-offset: 1px; }
/*FONT*/
.ayah { direction: rtl; font-family: "Kit Quran", "Amiri Quran", Amiri, "Scheherazade New", "Noto Naskh Arabic", "Traditional Arabic", serif;
        font-size: 2rem; line-height: 2.3; background: #fff; border: 1px solid #d9d6cc; border-radius: 10px; padding: 10px 18px; }
.ayah mark { background: #ffe27a; border-radius: 6px; padding: 0 6px; }
.rule { font-size: 1.15rem; font-weight: 600; margin-top: 12px; }
.q { margin: 6px 0 12px; }
.ar { direction: rtl; font-family: "Noto Naskh Arabic", Amiri, "Traditional Arabic", Tahoma, serif; font-size: 1.15rem; }
audio { width: 100%; }
#labels button { flex: 1 1 150px; min-height: 58px; }
#labels button.on { background: #1a5fb4; color: #fff; border-color: #1a5fb4; }
#labels small, kbd { opacity: .75; }
.muted { color: #5c5f66; font-size: .92rem; }
#bar { height: 8px; background: #e3e0d6; border-radius: 4px; overflow: hidden; }
#bar div { height: 100%; background: #2e7d32; width: 0; }
</style>
</head>
<body>
<main>
<header>
  <label>Your name / <span class="ar">الاسم</span> <input type="text" id="name" autocomplete="off"></label>
  <span id="progress" class="muted"></span>
  <span>
    <button id="download">Download labels / <span class="ar">تنزيل التقييمات</span></button>
    <button id="load">Load a saved file / <span class="ar">فتح ملف محفوظ</span></button>
    <input type="file" id="file" accept=".csv" hidden>
  </span>
</header>
<div id="bar"><div></div></div>
<p class="muted" id="where"></p>
<div class="ayah" id="ayah"></div>
<div class="rule"><span class="ar" id="rule_ar"></span> &middot; <span id="rule_en"></span></div>
<div class="q"><div class="ar" id="q_ar"></div><div id="q_en"></div></div>
<audio id="audio" controls preload="auto"></audio>
<div class="row" id="labels"></div>
<input type="text" id="notes" placeholder="Notes / ملاحظات">
<nav>
  <button id="prev">&larr; Previous / <span class="ar">السابق</span></button>
  <button id="next">Next / <span class="ar">التالي</span> &rarr;</button>
  <button id="todo">First unlabelled / <span class="ar">أول مقطع لم يُقيَّم</span></button>
  <span class="muted">Keys: <kbd>1</kbd>-<kbd>5</kbd> label, <kbd>Space</kbd> play, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> move</span>
</nav>
<p class="muted">Judge only the named rule at the marked word. Your answers are kept in this browser as you go;
download the file when you finish (or at any time, as a backup).</p>
</main>
<script>
const TASKS = /*TASKS*/[];
const SET = /*SET*/"";
const LABELS = [["correct", "Correct", "صحيح"], ["khafi", "Lahn khafi", "لحن خفي"], ["jali", "Lahn jali", "لحن جلي"],
                ["other_route", "Another route", "وجه من طريق آخر"], ["cannot_judge", "Cannot judge", "لا يمكن الحكم"]];
const KEY = "tajweed-labels-" + SET, BOM = String.fromCharCode(0xFEFF);
const $ = id => document.getElementById(id);
let state = {name: "", at: 0, labels: {}};
try { const s = JSON.parse(localStorage.getItem(KEY)); if (s && s.labels) state = s; } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function done() { return TASKS.filter(t => (state.labels[t.task_id] || {}).label).length; }
function show(i, play) {
  state.at = Math.max(0, Math.min(TASKS.length - 1, i));
  const t = TASKS[state.at], cur = state.labels[t.task_id] || {};
  $("where").textContent = "Task " + (state.at + 1) + " of " + TASKS.length + "   (" + t.task_id + ")   " + t.surah + ":" + t.ayah + ", word " + t.word_number;
  const box = $("ayah"); box.textContent = "";
  t.ayah_text.split(" ").forEach((w, k) => {
    const m = /^⟨(.*)⟩$/.exec(w);
    if (k) box.appendChild(document.createTextNode(" "));
    if (m) { const e = document.createElement("mark"); e.textContent = m[1]; box.appendChild(e); }
    else box.appendChild(document.createTextNode(w));
  });
  $("rule_ar").textContent = t.rule_ar; $("rule_en").textContent = t.rule_en;
  $("q_ar").textContent = t.question_ar || ""; $("q_en").textContent = t.question;
  $("notes").value = cur.notes || "";
  document.querySelectorAll("#labels button").forEach(b => b.classList.toggle("on", b.dataset.label === cur.label));
  document.querySelectorAll("#labels button").forEach(b => b.setAttribute("aria-pressed", b.dataset.label === cur.label));
  const au = $("audio"); au.src = t.clip; if (play) au.play().catch(() => {});
  const n = done(); $("progress").textContent = n + " / " + TASKS.length + " labelled";
  document.querySelector("#bar div").style.width = (100 * n / Math.max(1, TASKS.length)) + "%";
  save();
}
function setLabel(label) {
  const t = TASKS[state.at], cur = state.labels[t.task_id] || {};
  cur.label = cur.label === label ? "" : label; cur.notes = $("notes").value;
  state.labels[t.task_id] = cur; show(state.at, false);
}
LABELS.forEach((l, k) => {
  const b = document.createElement("button"); b.dataset.label = l[0];
  const en = document.createElement("div"); en.textContent = (k + 1) + "  " + l[1];
  const ar = document.createElement("div"); ar.className = "ar"; ar.textContent = l[2];
  b.appendChild(en); b.appendChild(ar); b.addEventListener("click", () => setLabel(l[0])); $("labels").appendChild(b);
});
$("notes").addEventListener("input", () => {
  const t = TASKS[state.at], cur = state.labels[t.task_id] || {}; cur.notes = $("notes").value; state.labels[t.task_id] = cur; save();
});
$("name").value = state.name || "";
$("name").addEventListener("input", () => { state.name = $("name").value; save(); });
$("prev").addEventListener("click", () => show(state.at - 1, true));
$("next").addEventListener("click", () => show(state.at + 1, true));
$("todo").addEventListener("click", () => {
  const i = TASKS.findIndex(t => !(state.labels[t.task_id] || {}).label); show(i < 0 ? TASKS.length - 1 : i, true);
});
function cell(v) { v = String(v == null ? "" : v); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function csvText() {
  return "task_id,label,notes\r\n" + TASKS.map(t => {
    const c = state.labels[t.task_id] || {}; return [t.task_id, c.label || "", c.notes || ""].map(cell).join(",");
  }).join("\r\n") + "\r\n";
}
$("download").addEventListener("click", () => {
  const name = (state.name || "teacher").trim().replace(/[^\p{L}\p{N}_-]+/gu, "_") || "teacher";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([BOM + csvText()], {type: "text/csv;charset=utf-8"}));
  a.download = "labels_" + name + ".csv"; document.body.appendChild(a); a.click(); a.remove();
});
function parseCsv(text) {
  const rows = []; let row = [], v = "", q = false;
  if (text.startsWith(BOM)) text = text.slice(1);
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { v += '"'; i++; } else q = false; } else v += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(v); v = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(v); rows.push(row); row = []; v = ""; }
    else v += c;
  }
  if (v !== "" || row.length) { row.push(v); rows.push(row); }
  return rows;
}
$("load").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", ev => {
  const f = ev.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => {
    const known = new Set(TASKS.map(t => t.task_id)), ok = new Set(LABELS.map(l => l[0]));
    parseCsv(String(r.result)).slice(1).forEach(x => {
      if (known.has(x[0]) && (ok.has(x[1]) || x[2])) state.labels[x[0]] = {label: ok.has(x[1]) ? x[1] : "", notes: x[2] || ""};
    });
    show(state.at, false);
  };
  r.readAsText(f); ev.target.value = "";
});
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = "12345".indexOf(ev.key);
  if (k >= 0 && ev.key.length === 1) { setLabel(LABELS[k][0]); ev.preventDefault(); }
  else if (ev.key === " ") { const au = $("audio"); if (au.paused) au.play().catch(() => {}); else au.pause(); ev.preventDefault(); }
  else if (ev.key === "ArrowRight") show(state.at + 1, true);
  else if (ev.key === "ArrowLeft") show(state.at - 1, true);
});
if (TASKS.length) show(state.at || 0, false);
</script>
</body>
</html>
"""


def write_page(tasks: List[Dict], path, set_id: str, font_file: Optional[str] = None) -> None:
    """The offline labelling page for ``tasks`` (the rows of tasks.csv).  Nothing in it says where
    a clip comes from or what the system made of it.  ``font_file``: a font beside the page (a
    relative path) for the ayah text, for computers whose own fonts lack the Quranic marks."""
    blob = json.dumps(tasks, ensure_ascii=False).replace("<", "\\u003c")
    face = (f'@font-face {{ font-family: "Kit Quran"; src: url("{font_file}"); }}' if font_file else "")
    Path(path).write_text(PAGE.replace("/*FONT*/", face).replace("/*TASKS*/[]", blob)
                          .replace('/*SET*/""', json.dumps(set_id)), encoding="utf-8")


def _cap(per_stratum_max, rule: str) -> Optional[int]:
    if isinstance(per_stratum_max, dict):
        return per_stratum_max.get(rule, per_stratum_max.get("*"))
    return per_stratum_max


def export_tasks(items: Iterable, out_dir, rules: Sequence[str] = DEFAULT_RULES,
                 per_rule_max: Optional[int] = 60, seed: Optional[int] = None, pad: float = 0.6,
                 stratum_of=None, per_stratum_max: Union[int, Dict[str, int], None] = None,
                 repeat_share: float = 0.0, page: bool = True, font=None, font_licence=None) -> int:
    """items: iterable of (recording_id, wav_path, analysis, segments, sr, y).  ``y`` is the
    samples, or a function that returns them (called only for the recordings that are sampled).

    Returns the number of tasks written.  ``per_rule_max`` caps tasks per rule
    (sampled uniformly) so the teachers' workload stays bounded.

    ``stratum_of(recording_id, instance) -> str`` (e.g. "reciter/flag", "learner/pass") samples
    up to ``per_stratum_max`` per rule and stratum instead, so the rare system flags and
    "unsure" findings are not drowned by the many clear passes.  ``per_stratum_max`` is one
    number, or a dict rule -> number with ``"*"`` for the other rules.  The key file records how
    many instances each stratum held (``stratum_population``), for weighting afterwards.
    ``repeat_share`` adds that share of tasks a second time under new ids, spread through the
    list, to measure each teacher's agreement with themselves.  ``pad`` is the audio kept either
    side of the target: about 2 s lets the reader's pace be heard, which a length needs.
    ``font`` (a .ttf/.woff2 file, with ``font_licence`` when its licence asks for the text to
    travel with it) is copied into ``fonts/`` and used for the ayah text in the page.
    """
    import soundfile as sf

    rng = random.Random(seed)
    out = Path(out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    # a teacher judges a rule at a marked word, so one task is (recording, rule, word): a word
    # that holds the rule twice (two natural madds, every letter for makharij) is one task
    merged: dict = {}
    for rec_id, wav_path, an, segs, sr, y in items:
        pos = {s.phone_index: s for s in segs}
        u = an.utterance
        for inst in an.instances:
            if inst.rule_id not in rules:
                continue
            sg = [pos[i] for i in inst.phone_idx if i in pos]
            if not sg:
                continue
            k = (rec_id, inst.rule_id, inst.word)
            if k in merged:
                c = merged[k]
                c[4], c[5] = min(c[4], sg[0].start), max(c[5], sg[-1].end)
            else:
                merged[k] = [rec_id, wav_path, u, inst, sg[0].start, sg[-1].end, sr, y]
    cands = [tuple(c) for c in merged.values()]
    by_rule = {}
    for c in cands:
        by_rule.setdefault(c[3].rule_id, []).append(c)
    chosen = []
    population = {}
    for r, lst in sorted(by_rule.items()):
        rng.shuffle(lst)
        if stratum_of is None:
            chosen += lst[:per_rule_max] if per_rule_max else lst
            continue
        by_s: dict = {}
        for c in lst:
            by_s.setdefault(stratum_of(c[0], c[3]), []).append(c)
        cap = _cap(per_stratum_max, r)
        for st, l2 in sorted(by_s.items()):
            population[(r, st)] = len(l2)
            chosen += l2[:cap] if cap else l2
    strata = {id(c): (stratum_of(c[0], c[3]) if stratum_of else "") for c in chosen}
    rng.shuffle(chosen)
    repeats = rng.sample(chosen, int(round(repeat_share * len(chosen)))) if repeat_share else []
    chosen = [(c, False) for c in chosen] + [(c, True) for c in repeats]
    rng.shuffle(chosen)
    tids = []
    while len(tids) < len(chosen):
        t = secrets.token_hex(4)
        if t not in tids:
            tids.append(t)
    first_id = {id(c): t for (c, rep), t in zip(chosen, tids) if not rep}
    audio: dict = {}
    rows: List[Dict] = []
    fields = ["task_id", "clip", "surah", "ayah", "ayah_text", "word_number", "word", "rule_ar",
              "rule_en", "question", "question_ar"]
    with open(out / "tasks.csv", "w", newline="", encoding="utf-8") as ft, \
            open(out / "PRIVATE_key.csv", "w", newline="", encoding="utf-8") as fk, \
            open(out / "labels_TEMPLATE.csv", "w", newline="", encoding="utf-8") as fl:
        wt, wk, wl = csv.DictWriter(ft, fieldnames=fields), csv.writer(fk), csv.writer(fl)
        wt.writeheader()
        wk.writerow(["task_id", "recording", "rule_id", "instance_key", "start", "end", "stratum", "repeat_of",
                     "stratum_population"])
        wl.writerow(["task_id", "label", "notes"])
        for (c, is_rep), tid in zip(chosen, tids):
            rec_id, wav_path, u, inst, t0, t1, sr, y = c
            rep_of = first_id[id(c)] if is_rep else ""
            if callable(y):
                if rec_id not in audio:
                    audio.clear()                       # tasks of one recording are rarely adjacent: keep one
                    audio[rec_id] = y()
                y = audio[rec_id]
            a, b = max(0, int((t0 - pad) * sr)), min(len(y), int((t1 + pad) * sr))
            sf.write(out / "clips" / f"{tid}.wav", np.asarray(y[a:b]), sr)
            rule = REGISTRY[inst.rule_id]
            words = list(u.words)
            word = words[inst.word] if inst.word < len(words) else ""
            marked = " ".join(f"⟨{w}⟩" if i == inst.word else w for i, w in enumerate(words))
            row = dict(task_id=tid, clip=f"clips/{tid}.wav", surah=u.surah, ayah=u.ayah, ayah_text=marked,
                       word_number=inst.word + 1, word=word, rule_ar=rule.name_ar, rule_en=rule.name_en,
                       question=QUESTION.get(inst.measures[0], QUESTION_DEFAULT),
                       question_ar=QUESTION_AR.get(inst.measures[0], QUESTION_AR_DEFAULT))
            rows.append(row)
            wt.writerow(row)
            st = strata.get(id(c), "")
            wk.writerow([tid, rec_id, inst.rule_id, inst.key(u.surah, u.ayah), f"{t0:.3f}", f"{t1:.3f}",
                         st, rep_of, population.get((inst.rule_id, st), "")])
            wl.writerow([tid, "", ""])
    (out / "PROTOCOL.md").write_text(PROTOCOL, encoding="utf-8")
    (out / "PROTOCOL_ar.md").write_text(PROTOCOL_AR, encoding="utf-8")
    font_file = None
    if font:
        import shutil
        (out / "fonts").mkdir(exist_ok=True)
        for f in (font, font_licence):
            if f:
                shutil.copyfile(f, out / "fonts" / Path(f).name)
        font_file = f"fonts/{Path(font).name}"
    if page:
        write_page(rows, out / "label.html", secrets.token_hex(4), font_file)
    return len(chosen)


def system_labels(key_csv, reports_by_recording, out_csv) -> int:
    """Write the system's labels for the same tasks (for system-vs-teacher kappa).

    reports_by_recording: recording_id -> Report (run in teacher mode so both
    lahn classes are visible).  A task is labelled with the most severe error
    the system reported for that rule in that word, else 'correct'.  ``verdict`` is flag, unsure or
    pass; for an unsure finding ``unsure_lahn`` is the class it would have had as a flag.
    ``confidence``, ``p_reciters`` and ``detector`` are those of the finding (empty for a pass).
    """
    order = {"correct": 0, "khafi": 1, "jali": 2}
    num = lambda v: "" if v is None else f"{v:.4f}"
    n = 0
    with open(key_csv, newline="", encoding="utf-8") as f, open(out_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["task_id", "label", "verdict", "unsure_lahn", "confidence", "p_reciters", "detector"])
        for row in csv.DictReader(f):
            rep = reports_by_recording.get(row["recording"])
            if rep is None:
                continue
            _, _, rule_id, word, char = row["instance_key"].split(":")
            lab, found = "correct", None
            for e in rep.errors:
                if e.rule_id == rule_id and e.word_index == int(word):
                    if order[e.lahn] > order[lab]:
                        lab, found = e.lahn, e
            maybe = [e for e in getattr(rep, "unsure", []) if e.rule_id == rule_id and e.word_index == int(word)]
            verdict = "flag" if lab != "correct" else ("unsure" if maybe else "pass")
            if found is None and maybe:
                found = max(maybe, key=lambda e: order[e.lahn])
            w.writerow([row["task_id"], lab, verdict, found.lahn if verdict == "unsure" else "",
                        num(found.confidence) if found else "", num(found.p_reciters) if found else "",
                        found.detector if found else ""])
            n += 1
    return n
