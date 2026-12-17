"""Blind set for two ijazah teachers: how is the noon of «أَنتَ» (5:109) read in each clip?

159 annotated learner clips (one per QDAT speaker), 20 certified readings and 20 repeats, in random
order under random names.  For each clip the teacher gives a kind (hidden noon, short clear noon,
held clear noon, other) and a verdict (correct, lahn khafi, lahn jali, cannot judge), and answers
two general questions once.  Nothing of the module's output or of either earlier annotation is shown.

    python kit.py FEAT QDAT_DIR EVERYAYAH_DIR MQ_CLIPS_DIR OUT
Writes OUT/{label.html, clips/, tasks.csv, labels_TEMPLATE.csv, PROTOCOL.md, PROTOCOL_ar.md} and
OUT/_analyst/PRIVATE_key.csv (not for the teachers).  Score returned labels with kit_kappa.py.
"""
import csv, json, sys
from pathlib import Path
import numpy as np, soundfile as sf

import lib
from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.validation import qdat as Q

SEED = 20261218
BEFORE, AFTER = 3.0, 2.0
AYAH = "قَالُوا۟ لَا عِلْمَ لَنَآ ۖ إِنَّكَ <b>أَنتَ</b> عَلَّـٰمُ ٱلْغُيُوبِ"

KINDS = [("hidden", "Hidden noon (ikhfa)", "نون مخفاة (إخفاء)"),
         ("short_clear", "Clear noon, short", "نون مظهرة بلا تطويل"),
         ("held_clear", "Clear noon, held with ghunnah", "نون مظهرة مع تطويل الغنة"),
         ("other", "Something else", "غير ذلك")]
VERDICTS = [("correct", "Correct", "صحيح"), ("khafi", "Lahn khafi", "لحن خفي"), ("jali", "Lahn jali", "لحن جلي"),
            ("cannot_judge", "Cannot judge", "لا أستطيع الحكم")]
GENERAL = [("g_held_is_error", "A reader pronounces the noon of «أَنتَ» clearly, tongue on its makhraj, but holds it "
            "with ghunnah for as long as an ikhfa. Is that an error?",
            "قارئ ينطق نون «أَنتَ» مظهرةً من مخرجها ويطيل غنتها بمقدار غنة الإخفاء. هل هذا خطأ؟",
            [("yes", "Yes / نعم"), ("no", "No / لا"), ("depends", "It depends (explain) / فيه تفصيل")]),
           ("g_held_lahn", "If it is an error, of which kind?", "إن كان خطأ، فمن أي نوع؟",
            [("jali", "Lahn jali / لحن جلي"), ("khafi", "Lahn khafi / لحن خفي"), ("not_error", "Not an error / ليس خطأ")])]

PROTOCOL = """# How the noon of «أَنتَ» is read: blind labelling

Thank you for helping. The set has 199 short clips of the end of Al-Ma'idah 109,
«قَالُوا۟ لَا عِلْمَ لَنَآ ۖ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ», read by learners and by established reciters, in random order.
Only one thing is judged: the noon sakinah of «أَنتَ» before the ta (ikhfa haqiqi).

1. Work alone, and do not discuss the clips with the other teacher until both files are returned.
2. Open `label.html` (double-click; it works offline and keeps your progress in the browser).
   Press "Download labels" whenever you stop: the file is also your backup, and "Load a saved file"
   brings its answers back, on this computer or on another one.
3. First answer the two general questions at the top.
4. For each clip, listen as often as you like and give:
   - **what you hear**: a hidden noon (ikhfa: the ghunnah is heard and the tip of the tongue does not
     rest on the makhraj of the noon); a clear noon, short (the tongue rests on the makhraj of the
     noon, as in izhar); a clear noon held with ghunnah (the tongue rests on the makhraj of the noon
     and the ghunnah is lengthened); or something else.
     A nasal sound is heard in all three. The question is not whether the noon can be heard, but
     whether the tongue closes on the makhraj of the noon;
   - **your verdict** for this rule at this word: correct, lahn khafi, lahn jali, or cannot judge.
   Use the note for anything worth saying (for example "ikhfa, but the ghunnah is short").
5. Some clips appear twice. Judge each as you hear it.
6. Press "Download labels" and return the file `labels_<your name>.csv`.

Judge by the Shatibiyyah route of Hafs. Madd, the other ghunnah and everything else in the clip are
not judged here.
"""
PROTOCOL_AR = """# كيفية أداء نون «أَنتَ»: تقييم دون معرفة المصدر

جزاكم الله خيرًا على المساعدة. في هذه المجموعة ١٩٩ مقطعًا قصيرًا من آخر الآية ١٠٩ من سورة المائدة:
«قَالُوا۟ لَا عِلْمَ لَنَآ ۖ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ»، بأصوات متعلمين وقرّاء معروفين، بترتيب عشوائي.
المطلوب الحكم على شيء واحد فقط: النون الساكنة في «أَنتَ» قبل التاء (الإخفاء الحقيقي).

١. يعمل كل معلّم وحده، ولا يناقش المقاطع مع المعلّم الآخر حتى يُسلَّم الملفان.
٢. افتح الملف `label.html` (يعمل دون إنترنت ويحفظ ما أنجزته في المتصفح).
   واضغط «تنزيل النتائج» كلما توقفت عن العمل، فالملف نسخة احتياطية أيضًا، وزر «فتح ملف محفوظ» يعيد إجاباته على هذا الحاسوب أو على غيره.
٣. أجب أولًا عن السؤالين العامّين في أعلى الصفحة.
٤. لكل مقطع، استمع ما شئت ثم اختر:
   - **ما تسمعه**: نون مخفاة (إخفاء: تُسمع الغنة وطرف اللسان غير ملتصق بمخرج النون)؛ نون مظهرة بلا تطويل
     (طرف اللسان ملتصق بمخرج النون كما في الإظهار)؛ نون مظهرة مع تطويل الغنة (اللسان على مخرج النون
     والغنة مطوّلة)؛ أو غير ذلك.
     والغنة مسموعة في الأحوال الثلاثة، فليس السؤال: هل تُسمع النون؟ بل: هل يلتصق طرف اللسان بمخرج النون أم لا؟
   - **حكمك** في هذا الحكم عند هذه الكلمة: صحيح، لحن خفي، لحن جلي، أو لا أستطيع الحكم.
   واكتب في الملاحظة ما تراه مفيدًا (مثل: «إخفاء لكن الغنة قصيرة»).
٥. بعض المقاطع مكرر. احكم على كل مقطع كما تسمعه.
٦. اضغط «تنزيل النتائج» وأرسل الملف `labels_<اسمك>.csv`.

الحكم على طريق الشاطبية برواية حفص. المدود وسائر الغنن وبقية ما في المقطع غير مطلوب هنا.
"""

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Noon of anta: blind labelling</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:1.5em auto;padding:0 1em;color:#1b1b1b}
.ayah{font-size:1.7em;direction:rtl;text-align:center;line-height:2;margin:.4em 0}.ayah b{color:#b3261e}
fieldset{margin:.8em 0;border:1px solid #c9c9c9;border-radius:6px}label{display:block;padding:.25em 0}
.ar{direction:rtl;unicode-bidi:isolate;color:#444}button{font-size:1em;padding:.5em 1em;margin:.3em .3em .3em 0}
textarea,input[type=text]{width:100%;box-sizing:border-box;font-size:1em}audio{width:100%}#prog{color:#555}.hint{color:#555;font-size:.92em;margin:.2em 0 .5em}
</style></head><body>
<h2>The noon of «أَنتَ» (Al-Ma'idah 109)</h2><h2 dir="rtl" lang="ar">نون «أَنتَ» (المائدة ١٠٩)</h2>
<p>Your name / <span class="ar">الاسم</span>: <input type="text" id="who"></p>
<div id="general"></div><hr>
<p id="prog"></p><div class="ayah">__AYAH__</div><audio id="au" controls></audio>
<fieldset><legend>What do you hear? / <span class="ar">ماذا تسمع؟</span></legend>
<p class="hint">A nasal sound is heard in all of these. Hidden: the tip of the tongue does not rest on the makhraj of the noon. Clear: it does.<br>
<span class="ar">الغنة مسموعة في الجميع. المخفاة: طرف اللسان غير ملتصق بمخرج النون. المظهرة: ملتصق به.</span></p><div id="kind"></div></fieldset>
<fieldset><legend>Verdict / <span class="ar">الحكم</span></legend><div id="verdict"></div></fieldset>
<p>Note / <span class="ar">ملاحظة</span>:<textarea id="note" rows="2"></textarea></p>
<button id="prev">◀ Previous / السابق</button><button id="next">Next / التالي ▶</button>
<button id="todo">First unanswered / أول مقطع بلا إجابة</button><button id="dl">Download labels / تنزيل النتائج</button>
<button id="ld">Load a saved file / فتح ملف محفوظ</button><input type="file" id="lf" accept=".csv,text/csv" style="display:none">
<p class="hint">Your answers are kept in this browser. "Download labels" also saves them as a file, at any time: keep the latest one as a backup. "Load a saved file" brings the answers of such a file back, here or on another computer.<br>
<span class="ar">إجاباتك محفوظة في هذا المتصفح. زر «تنزيل النتائج» يحفظها في ملف في أي وقت، فاحتفظ بآخر ملف احتياطًا. وزر «فتح ملف محفوظ» يعيد إجابات ذلك الملف، هنا أو على حاسوب آخر.</span></p>
<script>
const TASKS=__TASKS__, KINDS=__KINDS__, VERDICTS=__VERDICTS__, GENERAL=__GENERAL__, KEY="anta-kit-__SET__";
let S=JSON.parse(localStorage.getItem(KEY)||'{"i":0,"a":{},"g":{},"who":""}');
const $=id=>document.getElementById(id), save=()=>localStorage.setItem(KEY,JSON.stringify(S));
function radios(box,name,opts,val,on){box.innerHTML="";for(const o of opts){const l=document.createElement("label");
 const r=document.createElement("input");r.type="radio";r.name=name;r.value=o[0];r.checked=val===o[0];r.onchange=()=>on(o[0]);
 l.append(r," "+o[1]+(o[2]?" / ":""));if(o[2]){const s=document.createElement("span");s.className="ar";s.textContent=o[2];l.append(s)}box.append(l)}}
function general(){const g=$("general");g.innerHTML="";for(const q of GENERAL){const f=document.createElement("fieldset");
 const lg=document.createElement("legend");lg.textContent="General question / سؤال عام";f.append(lg);
 const p=document.createElement("p");p.textContent=q[1];const pa=document.createElement("p");pa.className="ar";pa.textContent=q[2];
 const d=document.createElement("div");f.append(p,pa,d);g.append(f);radios(d,q[0],q[3],S.g[q[0]],v=>{S.g[q[0]]=v;save()})}
 const t=document.createElement("textarea");t.rows=2;t.placeholder="Explanation / توضيح";t.value=S.g.note||"";t.oninput=()=>{S.g.note=t.value;save()};g.append(t)}
function show(){const t=TASKS[S.i],a=S.a[t]||{};$("au").src="clips/"+t+".wav";
 const done=TASKS.filter(x=>S.a[x]&&S.a[x].kind&&S.a[x].verdict).length;
 $("prog").textContent="Clip "+(S.i+1)+" of "+TASKS.length+" ("+t+") · answered "+done;
 const set=(k,v)=>{S.a[t]=Object.assign(S.a[t]||{},{[k]:v});save();show()};
 radios($("kind"),"kind",KINDS,a.kind,v=>set("kind",v));radios($("verdict"),"verdict",VERDICTS,a.verdict,v=>set("verdict",v));
 $("note").value=a.note||"";$("note").oninput=()=>{S.a[t]=Object.assign(S.a[t]||{},{note:$("note").value});save()}}
$("who").value=S.who;$("who").oninput=()=>{S.who=$("who").value;save()};
$("prev").onclick=()=>{S.i=Math.max(0,S.i-1);save();show()};$("next").onclick=()=>{S.i=Math.min(TASKS.length-1,S.i+1);save();show()};
$("todo").onclick=()=>{const k=TASKS.findIndex(x=>!(S.a[x]&&S.a[x].kind&&S.a[x].verdict));if(k>=0){S.i=k;save();show()}};
const q=s=>'"'+String(s||"").replace(/"/g,'""')+'"';
$("dl").onclick=()=>{let rows=["task_id,kind,verdict,notes"];for(const t of TASKS){const a=S.a[t]||{};rows.push([t,a.kind||"",a.verdict||"",q(a.note)].join(","))}
 for(const g of GENERAL)rows.push([g[0],"",S.g[g[0]]||"",q(S.g.note)].join(","));
 const b=new Blob(["\\ufeff"+rows.join("\\n")],{type:"text/csv"}),l=document.createElement("a");l.href=URL.createObjectURL(b);
 l.download="labels_"+(S.who||"teacher").replace(/[^\\w\\u0600-\\u06FF-]+/g,"_")+".csv";l.click()};
function csv(s){const R=[];let r=[],f="",iq=false;s=s.replace(/^\\ufeff/,"");for(let i=0;i<s.length;i++){const c=s[i];
 if(iq){if(c==='"'){if(s[i+1]==='"'){f+='"';i++}else iq=false}else f+=c}
 else if(c==='"')iq=true;else if(c===","){r.push(f);f=""}else if(c==="\\n"){r.push(f);R.push(r);r=[];f=""}else if(c!=="\\r")f+=c}
 r.push(f);R.push(r);return R}
$("ld").onclick=()=>$("lf").click();
$("lf").onchange=()=>{const fl=$("lf").files[0];if(!fl)return;const rd=new FileReader();rd.onload=()=>{const R=csv(String(rd.result)),H=R[0]||[];
 const col=(r,n)=>H.indexOf(n)<0?"":(r[H.indexOf(n)]||"");let n=0;
 for(const r of R.slice(1)){const t=r[0];if(TASKS.includes(t)){const a={};if(col(r,"kind"))a.kind=col(r,"kind");if(col(r,"verdict"))a.verdict=col(r,"verdict");
   if(col(r,"other_riwayah"))a.riw=true;if(col(r,"notes"))a.note=col(r,"notes");if(Object.keys(a).length){S.a[t]=a;n++}}
  else if(GENERAL.some(g=>g[0]===t)){if(col(r,"verdict"))S.g[t]=col(r,"verdict");if(col(r,"notes"))S.g.note=col(r,"notes")}}
 save();$("lf").value="";general();show();alert("Answers loaded for "+n+" clips / تم فتح إجابات "+n+" مقطعًا")};rd.readAsText(fl)};
general();show();
</script></body></html>"""


def window(y, n0, n1):
    a, b = max(0, int((n0 - BEFORE) * 16000)), min(len(y), int((n1 + AFTER) * 16000))
    x = y[a:b].astype(np.float32)
    return x / max(1e-6, float(np.abs(x).max())) * 0.9


def main(feat, qdat_dir, ea_dir, mq_dir, out):
    feat, out = Path(feat), Path(out)
    rng = np.random.default_rng(SEED)
    rows = lib.clips(feat, "everyone", bench_only=True)
    learners = [r for r in rows if r["kind"] != "certified"]
    cert = [r for r in rows if r["kind"] == "certified"]
    cert = [cert[i] for i in sorted(rng.choice(len(cert), 20, replace=False))]
    reps = []
    for kind, n in (("held_clear", 7), ("hidden", 7), ("short_clear", 6)):
        pool = [r for r in learners if r["kind"] == kind]
        reps += [dict(pool[i], repeat=True) for i in sorted(rng.choice(len(pool), n, replace=False))]
    items = learners + cert + reps
    names = [f"c{n:03d}" for n in rng.permutation(np.arange(100, 100 + len(items)))]
    need = {r["clip"] for r in items if r["kind"] != "certified"}
    audio = {row["id"]: Q.decode_audio(row["audio"])[0] for row in Q.iter_parquet(qdat_dir) if row["id"] in need}
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "_analyst").mkdir(exist_ok=True)
    key = []
    for name, r in sorted(zip(names, items)):
        d = np.load(r["path"])
        n0, n1 = float(d["seg"][2, 0]), float(d["seg"][2, 1])
        if r["kind"] == "certified":
            src = Path(ea_dir) / f"{r['clip']}_005109.mp3"
            src = src if src.exists() else Path(mq_dir) / f"{r['clip']}_005109.wav"
            y = load_audio(str(src), 16000)
        else:
            y = audio[r["clip"]]
        sf.write(out / "clips" / f"{name}.wav", window(y, n0, n1), 16000, subtype="PCM_16")
        key.append(dict(task_id=name, clip=r["clip"], speaker=r["speaker"], group="certified" if r["kind"] == "certified" else "learner",
                        kind_qdat_bench="" if r["kind"] == "certified" else r["kind"],
                        qdat_label="" if r["qdat_wrong"] is None else ("wrong" if r["qdat_wrong"] else "correct"),
                        sealed=r["speaker"] in lib.SEALED, repeat=bool(r.get("repeat")), person=r["person"],
                        same_audio_as=lib.SAME_AUDIO.get(r["clip"], "")))
    with open(out / "_analyst" / "PRIVATE_key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    order = [k["task_id"] for k in key]
    rng.shuffle(order)
    with open(out / "tasks.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["task_id", "clip", "word"]); w.writerows([t, f"clips/{t}.wav", "أَنتَ"] for t in order)
    with open(out / "labels_TEMPLATE.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["task_id", "kind", "verdict", "notes"]); w.writerows([t, "", "", ""] for t in order)
        w.writerows([g[0], "", "", ""] for g in GENERAL)
    page = (PAGE.replace("__AYAH__", AYAH).replace("__TASKS__", json.dumps(order))
            .replace("__KINDS__", json.dumps(KINDS, ensure_ascii=False)).replace("__VERDICTS__", json.dumps(VERDICTS, ensure_ascii=False))
            .replace("__GENERAL__", json.dumps(GENERAL, ensure_ascii=False)).replace("__SET__", str(SEED)))
    (out / "label.html").write_text(page, encoding="utf-8")
    (out / "PROTOCOL.md").write_text(PROTOCOL, encoding="utf-8")
    (out / "PROTOCOL_ar.md").write_text(PROTOCOL_AR, encoding="utf-8")
    print(len(key), "clips:", len(learners), "learners,", len(cert), "certified,", len(reps), "repeats")


if __name__ == "__main__":
    main(*sys.argv[1:6])
