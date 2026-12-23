"""One model pass per recording of an ayah: every hidden noon (noon sakinah or tanween, ikhfa haqiqi)
the reader reached, where its nasal lies, the letter after it, what the module says there, and the
heard script.  One JSON per recording under OUT; a recording the model cannot follow is kept with its
status.  Resumable.

    python sites.py MODEL CACHE LIST.json AUDIO_ROOT OUT [MAX_SEC [THREADS [placement]]]
LIST.json: [{"file": relative path, "surah": s, "ayah": a, ...}], or {"recordings": [the same]}

With the word "placement" at the end, only where the sounds lie is found and written: the module's
judge step is not run, no plain-noon share is computed and the heard script is not made, so the
output says nothing about how a noon is read (docs/BLIND_SET_PART3_PROTOCOL.md, section 5).
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

from tajweed_assessor import norms as N
from tajweed_assessor import reading
from tajweed_assessor.acoustics import load_audio
from tajweed_assessor.align.muaalem import muaalem_aligner
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector


def name_of(file):
    return hashlib.sha1(file.encode()).hexdigest()[:16]


def next_sound(phones, i):
    for q in phones[i + 1:]:
        if not q.deleted:
            return q
    return None


def record(asr, al, det, y, s, a, placement=False):
    ms = asr.measure(y, s, a, 16000)
    dur = len(y) / 16000
    out = dict(status=ms.status, notes=list(ms.notes), duration=dur)
    if not placement:
        out["heard"] = ms.heard
    if ms.status != "ok":
        return out
    if placement:
        return dict(out, **placed(ms))
    an = ms.an
    words = an.utterance.words
    order = sorted(ms.segs, key=lambda g: g.start)
    pos = {g.phone_index: j for j, g in enumerate(order)}
    lp = al.emission_fn(y)                      # the clip's own pass (the module may keep a padded copy's)
    share = det.ikhfa_posterior(an, ms.segs, lp, al.inv_vocab, dur)
    rep = asr.judge(ms)
    tier = {}
    for lst, t in ((rep.unsure, "unsure"), (rep.errors, "flag")):
        for e in lst:
            if e.rule_id == "noon_ikhfa":
                tier.setdefault(e.word_index, []).append(dict(tier=t, failure=e.failure, detector=e.detector, measure=e.measure,
                                                             value=None if e.value is None else float(e.value)))
    sites = []
    for k, inst in enumerate(an.instances):
        if inst.rule_id != "noon_ikhfa" or not inst.phone_idx:
            continue
        i = inst.phone_idx[0]
        nx = next_sound(an.phones, i)
        d = dict(word=inst.word, char=inst.char, word_text=words[inst.word], next=None if nx is None else nx.sym,
                 next_word=None if nx is None else nx.word, next_word_text=None if nx is None else words[nx.word],
                 found=i in pos, module=tier.get(inst.word, []), share=share.get(k))
        if i in pos:
            j = pos[i]
            g = order[j]
            d.update(n0=float(g.start), n1=float(g.end), peak=None if g.peak is None else float(g.peak),
                     loose=bool(g.loose_start or g.loose_end),
                     around=[[order[m].label, float(order[m].start), float(order[m].end)]
                             for m in range(max(0, j - 3), min(len(order), j + 4))])
        sites.append(d)
    out.update(sites=sites, words=list(words), expected=reading.expected_chars(an), stops=list(ms.pauses),
               first_word=getattr(ms.span, "first_word", None), last_word=getattr(ms.span, "last_word", None),
               flags=len(rep.errors), unsure=len(rep.unsure),
               segs=[[g.label, round(float(g.start), 3), round(float(g.end), 3), an.phones[g.phone_index].word] for g in order])
    return out


def placed(ms):
    """Placement only: every hidden noon of the reading as performed, the letter after it and where its
    nasal lies; the words, the stops and every sound's start and end.  Nothing that judges."""
    an = ms.an
    words = an.utterance.words
    order = sorted(ms.segs, key=lambda g: g.start)
    pos = {g.phone_index: g for g in order}
    sites = []
    for inst in an.instances:
        if inst.rule_id != "noon_ikhfa" or not inst.phone_idx:
            continue
        i = inst.phone_idx[0]
        nx = next_sound(an.phones, i)
        d = dict(word=inst.word, char=inst.char, word_text=words[inst.word], next=None if nx is None else nx.sym,
                 next_word=None if nx is None else nx.word, next_word_text=None if nx is None else words[nx.word], found=i in pos)
        if i in pos:
            d.update(n0=float(pos[i].start), n1=float(pos[i].end))
        sites.append(d)
    return dict(sites=sites, words=list(words), expected=reading.expected_chars(an), stops=list(ms.pauses),
                first_word=getattr(ms.span, "first_word", None), last_word=getattr(ms.span, "last_word", None),
                segs=[[g.label, round(float(g.start), 3), round(float(g.end), 3), an.phones[g.phone_index].word] for g in order])


def main(model, cache, lst, root, out, max_sec="75", threads="4", mode=""):
    assert mode in ("", "placement"), mode
    placement = mode == "placement"
    torch.set_num_threads(int(threads))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    al = muaalem_aligner(model, cache_dir=cache)
    det = None if placement else PhonemeDetector()
    asr = Assessor(al, mode="teacher", phonemes=det, norms=N.Norms.load(), route="shatibiyyah", abstain=None)
    items = json.load(open(lst))
    items = items["recordings"] if isinstance(items, dict) else items
    t0 = time.time(); n = 0
    for o in items:
        f = out / (name_of(o["file"]) + ".json")
        if f.exists():
            continue
        rec = dict(o)
        try:
            y = load_audio(str(Path(root) / o["file"]), 16000)
            if len(y) / 16000 > float(max_sec):
                rec.update(status="too long", duration=len(y) / 16000, notes=[f"longer than {max_sec} s: not read"])
            else:
                rec.update(record(asr, al, det, y, o["surah"], o["ayah"], placement))
        except Exception as e:                  # noqa: BLE001  (one bad recording must not stop the run)
            rec.update(status="failed", notes=[f"{type(e).__name__}: {e}"])
        f.write_text(json.dumps(rec, ensure_ascii=False))
        n += 1
        print(n, o["file"][-40:], rec["status"], len(rec.get("sites", [])), "sites", "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
