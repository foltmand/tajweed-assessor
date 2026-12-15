"""The blind teacher set: sampling, what the teacher's files show, the system's labels."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from tajweed_assessor.rules import analyse
from tajweed_assessor.text.phonemizer import phonemize
from tajweed_assessor.validation import kappa, labeling

from .synth import SR, render

S, A = 5, 109
RULES = ["madd_munfasil", "ghunnah_mushaddadah", "madd_tabii"]


def recordings(quran, n=4):
    an = analyse(phonemize(quran[(S, A)].text, S, A))
    out = []
    for r in range(n):
        y, segs = render(an.phones, unit=0.1 + 0.01 * r, seed=r)
        out.append((f"SECRET-{'reciter' if r % 2 else 'learner'}-{r}/005109", None, an, segs, SR, y))
    return an, out


def stratum(rec_id, inst):
    kind = "reciter" if "reciter" in rec_id else "learner"
    return f"{kind}/{'flag' if inst.rule_id == 'madd_munfasil' and kind == 'learner' else 'pass'}"


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_export_samples_each_stratum_and_keeps_the_teacher_files_blind(quran, tmp_path):
    an, recs = recordings(quran)
    loads = []

    def lazy(y, rec_id):
        def load():
            loads.append(rec_id)
            return y
        return load

    items = [(rid, w, a, segs, sr, lazy(y, rid)) for rid, w, a, segs, sr, y in recs]
    n = labeling.export_tasks(items, tmp_path, rules=RULES, seed=3, pad=2.0, stratum_of=stratum,
                              per_stratum_max={"madd_munfasil": 3, "*": 2}, repeat_share=0.25)
    tasks, key = read(tmp_path / "tasks.csv"), read(tmp_path / "PRIVATE_key.csv")
    assert n == len(tasks) == len(key) == len(read(tmp_path / "labels_TEMPLATE.csv"))
    first = [k for k in key if not k["repeat_of"]]
    per = {}
    for k in first:
        per[(k["rule_id"], k["stratum"])] = per.get((k["rule_id"], k["stratum"]), 0) + 1
    assert per[("madd_munfasil", "learner/flag")] == 3 and per[("madd_munfasil", "reciter/pass")] == 3
    assert per[("madd_tabii", "learner/pass")] == 2 and per[("ghunnah_mushaddadah", "reciter/pass")] == 2
    munf = sum(i.rule_id == "madd_munfasil" for i in an.instances)
    assert all(int(k["stratum_population"]) == 2 * munf for k in first if k["rule_id"] == "madd_munfasil")
    # repeats point at a first copy of the same instance, under another id
    by_id = {k["task_id"]: k for k in key}
    reps = [k for k in key if k["repeat_of"]]
    assert len(reps) == round(0.25 * len(first)) and len(by_id) == len(key)
    assert all(by_id[k["repeat_of"]]["instance_key"] == k["instance_key"] for k in reps)
    # what the teacher receives says nothing about the source or the system's verdict
    page = (tmp_path / "label.html").read_text(encoding="utf-8")
    seen = (tmp_path / "tasks.csv").read_text(encoding="utf-8") + page
    for secret in ("SECRET", "reciter/", "learner/", "flag", "unsure"):
        assert secret not in seen.replace("cannot_judge", ""), secret
    assert all(t["task_id"] in page and t["question_ar"] for t in tasks)
    embedded = json.loads(page.split("const TASKS = ", 1)[1].split(";\n", 1)[0])
    assert [t["task_id"] for t in embedded] == [t["task_id"] for t in tasks]
    assert (tmp_path / "PROTOCOL.md").exists() and "الشاطبية" in (tmp_path / "PROTOCOL_ar.md").read_text(encoding="utf-8")
    # clips: the target with up to 2 s either side, and audio is loaded only when needed
    k = first[0]
    info = sf.info(str(tmp_path / "clips" / f"{k['task_id']}.wav"))
    span = float(k["end"]) - float(k["start"])
    assert info.samplerate == SR and span < info.duration <= span + 4.0 + 1e-3
    assert set(loads) <= {r[0] for r in recs} and loads


def report(errors=(), unsure=()):
    return SimpleNamespace(errors=list(errors), unsure=list(unsure))


def finding(rule, word, char, lahn, **kw):
    return SimpleNamespace(rule_id=rule, word_index=word, char_offset=char, lahn=lahn,
                           confidence=kw.get("confidence"), p_reciters=kw.get("p_reciters"), detector=kw.get("detector", "acoustic"))


def test_system_labels_carry_the_verdict_and_its_confidence(tmp_path):
    key = tmp_path / "key.csv"
    with open(key, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "recording", "rule_id", "instance_key", "start", "end", "stratum", "repeat_of"])
        w.writerow(["t1", "A", "madd_munfasil", "5:109:madd_munfasil:10:70", 0, 1, "", ""])
        w.writerow(["t2", "A", "ghunnah_mushaddadah", "5:109:ghunnah_mushaddadah:11:80", 0, 1, "", ""])
        w.writerow(["t3", "A", "noon_ikhfa", "5:109:noon_ikhfa:12:90", 0, 1, "", ""])
        w.writerow(["t4", "missing", "noon_ikhfa", "5:109:noon_ikhfa:12:90", 0, 1, "", ""])
    rep = report(errors=[finding("madd_munfasil", 10, 70, "khafi", confidence=0.97, p_reciters=0.0, detector="both")],
                 unsure=[finding("ghunnah_mushaddadah", 11, 80, "khafi", confidence=0.71, p_reciters=0.012)])
    assert labeling.system_labels(key, {"A": rep}, tmp_path / "sys.csv") == 3
    rows = {r["task_id"]: r for r in read(tmp_path / "sys.csv")}
    assert (rows["t1"]["label"], rows["t1"]["verdict"], rows["t1"]["detector"], rows["t1"]["confidence"]) == ("khafi", "flag", "both", "0.9700")
    assert (rows["t2"]["label"], rows["t2"]["verdict"], rows["t2"]["unsure_lahn"], rows["t2"]["p_reciters"]) == ("correct", "unsure", "khafi", "0.0120")
    assert (rows["t3"]["label"], rows["t3"]["verdict"], rows["t3"]["confidence"]) == ("correct", "pass", "")


def test_kappa_report_counts_unsure_both_ways_and_reads_other_route(tmp_path, capsys):
    n = 40
    with open(tmp_path / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "recording", "rule_id", "instance_key", "start", "end", "stratum", "repeat_of"])
        for i in range(n):
            w.writerow([f"t{i}", "r", "madd_munfasil", f"5:109:madd_munfasil:10:{i}", 0, 1, "", ""])
        w.writerow(["rep0", "r", "madd_munfasil", "5:109:madd_munfasil:10:0", 0, 1, "", "t0"])
        w.writerow(["rep1", "r", "madd_munfasil", "5:109:madd_munfasil:10:1", 0, 1, "", "t1"])
    truth = ["khafi" if i < 20 else "correct" for i in range(n)]
    for name, bom in (("A", chr(0xFEFF)), ("B", "")):                 # the labelling page writes a byte-order mark
        with open(tmp_path / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            f.write(bom)
            w = csv.writer(f)
            w.writerow(["task_id", "label", "notes"])
            for i in range(n):
                w.writerow([f"t{i}", "other_route" if i >= 36 else truth[i], ""])
            w.writerow(["rep0", truth[0], ""])
            w.writerow(["rep1", truth[1], ""])
    with open(tmp_path / "sys.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "label", "verdict", "unsure_lahn"])
        for i in range(n):                                             # flags 10 of the 20 errors, unsure on the other 10
            v = "flag" if i < 10 else ("unsure" if i < 20 else "pass")
            w.writerow([f"t{i}", "khafi" if v == "flag" else "correct", v, "khafi" if v == "unsure" else ""])
    args = ["--key", str(tmp_path / "key.csv"), "--teacher", f"A={tmp_path / 'A.csv'}", "--teacher", f"B={tmp_path / 'B.csv'}",
            "--system", str(tmp_path / "sys.csv"), "--json", str(tmp_path / "out.json")]
    kappa.main(args)
    out = capsys.readouterr().out
    assert "A: 42 labels, 0 cannot_judge, 4 other_route, 0 tasks without a label" in out
    assert "counted as errors" in out and "unsure n=  10  teachers call it an error: 100%" in out
    res = json.loads((tmp_path / "out.json").read_text())
    lenient = res["unsure_as_correct"][0]["system_vs_teacher"][0]["kappa"]
    strict = res["unsure_as_error"][0]["system_vs_teacher"][0]["kappa"]
    assert res["unsure_as_correct"][0]["n_items"] == n                 # the repeats stay out of the per-rule kappa
    assert strict == 1.0 and 0.4 < lenient < 0.6
    # read strictly for the Shatibiyyah, the four other-route items are errors the system passed
    kappa.main(args[:-2] + ["--other-route", "khafi"])
    assert "counted as khafi" in capsys.readouterr().out
