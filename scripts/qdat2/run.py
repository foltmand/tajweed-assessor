"""Run the module once on every new QDAT2 clip and keep what it says, above all about the doubled noon.

    python run.py MODEL CACHE INDEX.json DATA OUT_DIR [PART OF] [--measure-only]

INDEX.json comes from index.py.  One JSON per clip under OUT_DIR (<folder>__<id>.json): status, the heard
script, each doubled noon of the verse (found or not, its seconds and its place among the certified
reciters' lengths), the teacher-mode and learner-mode reports, and every hidden noon with the model's
plain-noon share.  Resumable.  PART OF (for example 0 2 and 1 2) lets two processes share the work.
The module is the package as it is: nothing is fitted or set here.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

from tajweed_assessor import norms as N
from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.align.muaalem import muaalem_aligner
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector
from tajweed_assessor.scoring import score_norms

RULE = "ghunnah_mushaddadah"
FEMALE_OR_CHILD_FORMANT, MALE_FORMANT = 5500.0, 5000.0      # the package's own advice (cli.py --max-formant)


def ceiling(rec):
    """Formant ceiling for the clip: QDAT's gender code 0 is female (checked on QDAT2 by voice pitch); readers under 13."""
    child = rec["age"].isdigit() and int(rec["age"]) < 13
    return FEMALE_OR_CHILD_FORMANT if rec["gender"] == "0" or child else MALE_FORMANT


def num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def finding(e):
    return dict(rule=e.rule_id, word=e.word_index, letter=e.letter, failure=e.failure, lahn=e.lahn, detector=e.detector,
                measure=e.measure, value=num(e.value), z=num(e.z), confidence=num(e.confidence), start=num(e.start), end=num(e.end),
                ph_failure=e.ph_failure, ph_len=num(e.ph_len), heard=e.heard, expected=e.expected_ph)


def record(asrs, det, al, y, s, a):
    asr = asrs["teacher"]
    ms = asr.measure(y, s, a, 16000)
    out = dict(status=ms.status, notes=list(ms.notes), duration=len(y) / 16000, heard=ms.heard)
    if ms.status != "ok":
        return out
    an, words = ms.an, ms.an.utterance.words
    pos = {g.phone_index: g for g in ms.segs}
    unit = asr.reader_unit(ms)
    doubled = []
    for inst in an.instances:
        if inst.rule_id != RULE or not inst.phone_idx or an.phones[inst.phone_idx[0]].letter != "ن":
            continue
        m = ms.measured.get(inst.key(s, a), {})
        v = score_norms(inst, m, asr.norms, asr.mode, unit, asr.route)[1].get("seconds") if m else None
        g = [pos[i] for i in inst.phone_idx if i in pos]
        doubled.append(dict(word=inst.word, word_text=words[inst.word], found=bool(g), measured=bool(m),
                            start=num(g[0].start) if g else None, end=num(g[-1].end) if g else None,
                            seconds=num(m.get("seconds")), z=None if v is None else num(v.z),
                            length_verdict=None if v is None else v.status, cut=bool(m.get("cut")),
                            before_pause=bool(m.get("before_pause"))))
    reports = {}
    for mode, A in asrs.items():
        rep = A.judge(ms)
        reports[mode] = dict(errors=[finding(e) for e in rep.errors], unsure=[finding(e) for e in rep.unsure])
    share = det.ikhfa_posterior(an, ms.segs, ms.emission, al.inv_vocab, ms.duration) if ms.emission is not None else {}
    hidden = []
    for k, inst in enumerate(an.instances):
        if inst.rule_id == "noon_ikhfa" and inst.phone_idx:
            g = pos.get(inst.phone_idx[0])
            hidden.append(dict(word=inst.word, word_text=words[inst.word], found=g is not None, share=num(share.get(k)),
                               start=None if g is None else num(g.start), end=None if g is None else num(g.end)))
    out.update(doubled=doubled, reports=reports, hidden=hidden, words=list(words), stops=list(ms.pauses),
               first_word=getattr(ms.span, "first_word", None), last_word=getattr(ms.span, "last_word", None),
               harakah=num(unit), padded=any("silence added" in n for n in ms.notes))
    return out


def main(model, cache, index, data, out, part="0", of="1", *flags):
    torch.set_num_threads(max(1, 4 // int(of)))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    al = muaalem_aligner(model, cache_dir=None if cache == "none" else cache)
    det = PhonemeDetector()
    nm = N.Norms.load()
    asrs = {m: Assessor(al, mode=m, phonemes=det, norms=nm, route="shatibiyyah", abstain=None) for m in ("teacher", "learner")}
    items = [r for i, r in enumerate(json.load(open(index))) if i % int(of) == int(part)]
    t0, n = time.time(), 0
    for r in items:
        f = out / f"{r['folder']}__{r['id']}.json"
        if f.exists():
            continue
        rec = {k: r[k] for k in ("split", "folder", "id", "surah", "ayah", "label", "gender", "age", "person")}
        try:
            y = load_audio(str(Path(data) / r["file"]), 16000)
            for A in asrs.values():
                A.max_formant = ceiling(r)
            if "--measure-only" in flags:
                ms = asrs["teacher"].measure(y, r["surah"], r["ayah"], 16000)
                rec.update(status=ms.status)
            else:
                rec.update(record(asrs, det, al, y, r["surah"], r["ayah"]))
        except Exception as e:                  # noqa: BLE001  (one bad clip must not stop the run; it is counted)
            rec.update(status="failed", notes=[f"{type(e).__name__}: {e}"])
        if "--measure-only" not in flags:
            f.write_text(json.dumps(rec, ensure_ascii=False))
        n += 1
        if n % 50 == 0:
            print(n, "of", len(items), "%.0f s" % (time.time() - t0), flush=True)
    print("done", n, "clips in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
