"""Blind labelling protocol for ijazah-holding teachers.

``export_tasks`` turns rule instances in a set of recordings into listening
tasks.  Teachers see only: a short audio clip, the ayah with the target word
marked, and the rule to judge.  They never see the system's output, the other
teacher's labels, or which recordings are learners vs reciters.  Task order and
ids are randomised; the mapping back to recordings and rule instances is kept
in a separate private key file for the analyst.

Output (in out_dir):
  clips/<task_id>.wav        audio from 0.6 s before to 0.6 s after the target
  tasks.csv                  for teachers: task_id, clip, surah, ayah, ayah_text,
                             word_number, word, rule_ar, rule_en, question
  labels_TEMPLATE.csv        task_id,label,notes  (label: correct | khafi | jali | cannot_judge)
  PRIVATE_key.csv            task_id, recording, rule_id, instance_key, start, end   (do not share)
  PROTOCOL.md                instructions for the teachers
"""
from __future__ import annotations

import csv
import random
import secrets
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from ..rules import REGISTRY

PROTOCOL = """# Blind labelling protocol

Thank you for helping validate this tajweed assessor (Hafs ʿan ʿAsim, Shatibiyyah route).

1. Work alone. Do not discuss items with the other teacher until all labels are in.
2. For each row of `tasks.csv`, play `clips/<task_id>.wav` (as many times as you like).
   The clip contains the marked word with a little context either side.
3. Judge ONLY the rule named in the row, at the marked word, and write one label in
   your copy of `labels_TEMPLATE.csv`:
   - `correct`: the rule is applied acceptably for the Shatibiyyah route
     (any permitted wajh counts as correct, e.g. munfasil 4 or 5, ʿarid 2/4/6).
   - `khafi`: lahn khafi in this rule (e.g. ghunnah short, madd length off, ra colouring wrong).
   - `jali`: lahn jali (a letter or haraka changed, added or dropped; natural madd dropped;
     shadda dropped; a heavy letter turned into its light counterpart).
   - `cannot_judge`: audio unclear or the clip cuts the word.
4. Use the notes column for anything worth explaining. Do not change task ids.
5. Rename your file `labels_<your name>.csv` and return it.

Recordings include learners and established reciters, in random order.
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

DEFAULT_RULES = [
    "noon_ikhfa", "noon_idgham_ghunnah", "noon_idgham_no_ghunnah", "noon_iqlab", "noon_izhar",
    "meem_ikhfa_shafawi", "meem_idgham_mithlayn", "meem_izhar_shafawi", "ghunnah_mushaddadah",
    "madd_tabii", "madd_muttasil", "madd_munfasil", "madd_lazim_kalimi", "madd_arid", "madd_badal",
    "madd_silah_kubra", "qalqalah_sughra", "qalqalah_kubra", "ra_tafkhim_tarqiq", "lam_jalalah",
    "tafkhim_itbaq", "tafkhim_istila", "shaddah", "short_vowel",
]


def export_tasks(items: Iterable, out_dir, rules: Sequence[str] = DEFAULT_RULES,
                 per_rule_max: Optional[int] = 60, seed: Optional[int] = None, pad: float = 0.6,
                 stratum_of=None, per_stratum_max: Optional[int] = None, repeat_share: float = 0.0) -> int:
    """items: iterable of (recording_id, wav_path, analysis, segments, sr, y).

    Returns the number of tasks written.  ``per_rule_max`` caps tasks per rule
    (sampled uniformly) so the teachers' workload stays bounded.

    ``stratum_of(recording_id, instance) -> str`` (e.g. "reciter/flag", "learner/pass") samples
    up to ``per_stratum_max`` per rule and stratum instead, so the rare system flags and
    "unsure" findings are not drowned by the many clear passes.  ``repeat_share`` adds that
    share of tasks a second time under new ids, spread through the list, to measure each
    teacher's agreement with themselves.
    """
    import soundfile as sf

    rng = random.Random(seed)
    out = Path(out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    cands = []
    for rec_id, wav_path, an, segs, sr, y in items:
        pos = {s.phone_index: s for s in segs}
        u = an.utterance
        for inst in an.instances:
            if inst.rule_id not in rules:
                continue
            sg = [pos[i] for i in inst.phone_idx if i in pos]
            if not sg:
                continue
            cands.append((rec_id, wav_path, u, inst, sg[0].start, sg[-1].end, sr, y))
    by_rule = {}
    for c in cands:
        by_rule.setdefault(c[3].rule_id, []).append(c)
    chosen = []
    for r, lst in by_rule.items():
        rng.shuffle(lst)
        if stratum_of is None:
            chosen += lst[:per_rule_max] if per_rule_max else lst
            continue
        by_s: dict = {}
        for c in lst:
            by_s.setdefault(stratum_of(c[0], c[3]), []).append(c)
        for st, l2 in sorted(by_s.items()):
            chosen += l2[:per_stratum_max] if per_stratum_max else l2
    strata = {id(c): (stratum_of(c[0], c[3]) if stratum_of else "") for c in chosen}
    rng.shuffle(chosen)
    repeats = rng.sample(chosen, int(round(repeat_share * len(chosen)))) if repeat_share else []
    chosen = [(c, False) for c in chosen] + [(c, True) for c in repeats]
    rng.shuffle(chosen)
    tids = [secrets.token_hex(4) for _ in chosen]
    first_id = {id(c): t for (c, rep), t in zip(chosen, tids) if not rep}
    with open(out / "tasks.csv", "w", newline="", encoding="utf-8") as ft, \
            open(out / "PRIVATE_key.csv", "w", newline="", encoding="utf-8") as fk, \
            open(out / "labels_TEMPLATE.csv", "w", newline="", encoding="utf-8") as fl:
        wt, wk, wl = csv.writer(ft), csv.writer(fk), csv.writer(fl)
        wt.writerow(["task_id", "clip", "surah", "ayah", "ayah_text", "word_number", "word", "rule_ar",
                     "rule_en", "question"])
        wk.writerow(["task_id", "recording", "rule_id", "instance_key", "start", "end", "stratum", "repeat_of"])
        wl.writerow(["task_id", "label", "notes"])
        for (c, is_rep), tid in zip(chosen, tids):
            rec_id, wav_path, u, inst, t0, t1, sr, y = c
            rep_of = first_id[id(c)] if is_rep else ""
            a, b = max(0, int((t0 - pad) * sr)), min(len(y), int((t1 + pad) * sr))
            sf.write(out / "clips" / f"{tid}.wav", np.asarray(y[a:b]), sr)
            rule = REGISTRY[inst.rule_id]
            words = list(u.words)
            word = words[inst.word] if inst.word < len(words) else ""
            marked = " ".join(f"⟨{w}⟩" if i == inst.word else w for i, w in enumerate(words))
            q = QUESTION.get(inst.measures[0], "Is the rule applied correctly?")
            wt.writerow([tid, f"clips/{tid}.wav", u.surah, u.ayah, marked, inst.word + 1, word,
                         rule.name_ar, rule.name_en, q])
            wk.writerow([tid, rec_id, inst.rule_id, inst.key(u.surah, u.ayah), f"{t0:.3f}", f"{t1:.3f}",
                         strata.get(id(c), ""), rep_of])
            wl.writerow([tid, "", ""])
    (out / "PROTOCOL.md").write_text(PROTOCOL, encoding="utf-8")
    return len(chosen)


def system_labels(key_csv, reports_by_recording, out_csv) -> int:
    """Write the system's labels for the same tasks (for system-vs-teacher kappa).

    reports_by_recording: recording_id -> Report (run in teacher mode so both
    lahn classes are visible).  A task is labelled with the most severe error
    the system reported for that rule instance, else 'correct'.
    """
    order = {"correct": 0, "khafi": 1, "jali": 2}
    n = 0
    with open(key_csv, newline="", encoding="utf-8") as f, open(out_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["task_id", "label", "verdict"])
        for row in csv.DictReader(f):
            rep = reports_by_recording.get(row["recording"])
            if rep is None:
                continue
            _, _, rule_id, word, char = row["instance_key"].split(":")
            lab = "correct"
            for e in rep.errors:
                if e.rule_id == rule_id and e.word_index == int(word) and e.char_offset == int(char):
                    if order[e.lahn] > order[lab]:
                        lab = e.lahn
            unsure = any(e.rule_id == rule_id and e.word_index == int(word) for e in getattr(rep, "unsure", []))
            w.writerow([row["task_id"], lab, "flag" if lab != "correct" else ("unsure" if unsure else "pass")])
            n += 1
    return n
