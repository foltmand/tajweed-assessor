"""Command line interface.

  tajweed phonemize 1 7                     phonemes and rule instances of an ayah
  tajweed rules [--markdown]                list every rule with its sources
  tajweed download-everyayah --ayat 1:1-7 --out data/reciters
  tajweed build-reference --audio data/reciters --aligner ctc:MODEL:map.json --out ref.json
  tajweed assess learner.wav 1 2 --reference ref.json --aligner ... --mode teacher
  tajweed false-flags --audio data/reciters --reference ref.json --aligner ...
  tajweed qdat --parquet data/qdat --reference ref.json --aligner ... --mode teacher
  tajweed tune-phonemes --audio data/reciters --aligner muaalem --ayat 1:1-7,2:1-5
  tajweed export-labeling --audio rec_dir --aligner ... --out labeling/
  tajweed kappa --key labeling/PRIVATE_key.csv --teacher A=a.csv --teacher B=b.csv [--system s.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _aligner(spec: str, cache=None):
    if spec.startswith("ctc:"):
        from .align import CTCAligner
        _, model, mp = spec.split(":", 2)
        return CTCAligner.from_pretrained(model, mp)
    if spec == "muaalem" or spec.startswith("muaalem:"):
        from .align.muaalem import DEFAULT_MODEL, muaalem_aligner
        return muaalem_aligner(spec[8:] or DEFAULT_MODEL, cache_dir=cache)
    if spec.startswith("mfa:"):
        from .align import MFAAligner
        return MFAAligner(spec[4:])
    raise SystemExit("aligner must be muaalem[:<model-dir-or-id>], ctc:<hf-model-id>:<phone_map.json> or mfa:<acoustic_model.zip>")


def _phonemes(a):
    """PhonemeDetector unless --detectors excludes it (needs quran-transcript: pip install -e .[phonemes])."""
    dets = tuple(a.detectors.split(","))
    if "phonemes" not in dets:
        return None, dets
    from .phonemes import PhonemeDetector
    return PhonemeDetector(strict=a.phonemes_strict), dets


def _detector_args(p):
    p.add_argument("--detectors", default="acoustic,phonemes",
                   help="comma-separated: acoustic (measured against reciters), phonemes (heard vs expected script)")
    p.add_argument("--phonemes-strict", action="store_true",
                   help="phonemes detector accepts only the default length (as the app server does), not every route-permitted one")
    p.add_argument("--cache", help="folder for cached model outputs (one model pass per recording)")


def _ayat(spec: str):
    out = []
    for part in spec.split(","):
        s, a = part.split(":")
        if "-" in a:
            lo, hi = a.split("-")
            out += [(int(s), x) for x in range(int(lo), int(hi) + 1)]
        else:
            out.append((int(s), int(a)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tajweed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("phonemize"); p.add_argument("surah", type=int); p.add_argument("ayah", type=int)
    p.add_argument("--kfgqpc", help="path to the KFGQPC Hafs text file")
    p = sub.add_parser("rules"); p.add_argument("--markdown", action="store_true")
    p = sub.add_parser("download-everyayah"); p.add_argument("--ayat", required=True); p.add_argument("--out", required=True)
    p.add_argument("--reciters", help="comma-separated EveryAyah folder names")
    p = sub.add_parser("build-reference"); p.add_argument("--audio", required=True)
    p.add_argument("--aligner", required=True); p.add_argument("--out", required=True)
    p.add_argument("--max-formant", type=float, default=5000.0)
    p = sub.add_parser("assess"); p.add_argument("audio"); p.add_argument("surah", type=int); p.add_argument("ayah", type=int)
    p.add_argument("--reference", required=True); p.add_argument("--aligner", required=True)
    p.add_argument("--mode", default="learner", choices=["learner", "teacher"])
    p.add_argument("--max-formant", type=float, default=5000.0, help="5000 adult male, 5500 female/child")
    p.add_argument("--json", action="store_true"); _detector_args(p)
    p = sub.add_parser("false-flags"); p.add_argument("--audio", required=True); p.add_argument("--reference", required=True)
    p.add_argument("--aligner", required=True); p.add_argument("--ayat", help="only these ayat, e.g. 5:109,112:1-4")
    _detector_args(p)
    p = sub.add_parser("qdat"); p.add_argument("--parquet", required=True); p.add_argument("--reference", required=True)
    p.add_argument("--aligner", required=True); p.add_argument("--mode", default="teacher"); p.add_argument("--limit", type=int)
    _detector_args(p)
    p = sub.add_parser("tune-phonemes"); p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True)
    p.add_argument("--ayat", default="1:1-7,2:1-5", help="tuning ayat only"); p.add_argument("--cache")
    p = sub.add_parser("export-labeling"); p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True)
    p.add_argument("--out", required=True); p.add_argument("--per-rule", type=int, default=60); p.add_argument("--seed", type=int)
    sub.add_parser("kappa", add_help=False)

    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "kappa":
        from .validation.kappa import main as kmain
        return kmain(argv[1:])
    a = ap.parse_args(argv)

    if a.cmd == "phonemize":
        from .rules import analyse
        from .text.loader import load_quran
        from .text.phonemizer import phone_string, phonemize
        q = load_quran(a.kfgqpc)
        ay = q[(a.surah, a.ayah)]
        an = analyse(phonemize(ay.text, a.surah, a.ayah))
        print(ay.text)
        print("underlying:", phone_string(an.utterance.phones, surface=False))
        print("surface:   ", phone_string(an.phones))
        for i in an.instances:
            if i.rule_id in ("makharij", "short_vowel"):
                continue
            print(f"  word {i.word + 1:2d} {an.utterance.words[i.word]:>14s}  {i.rule_id:34s} {i.expected}"
                  + (f"  [variant {i.variant_id}]" if i.variant_id else ""))
    elif a.cmd == "rules":
        from .rules import REGISTRY
        for r in sorted(REGISTRY.values(), key=lambda r: r.order):
            if a.markdown:
                src = "; ".join(f"{s.work} ({s.ref})" + (f": {s.quote}" if s.quote else "") for s in r.sources)
                sev = ", ".join(f"{k}={v}" for k, v in r.severity.items())
                print(f"| `{r.id}` | {r.name_en} | {r.name_ar} | {sev} | {src} |")
            else:
                print(f"{r.id:36s} {r.name_en}")
    elif a.cmd == "download-everyayah":
        from .reference import DEFAULT_RECITERS, download
        recs, fails = download(_ayat(a.ayat), a.out, a.reciters.split(",") if a.reciters else DEFAULT_RECITERS)
        print(f"{len(recs)} files ready, {len(fails)} failed")
        for f in fails:
            print("  FAIL", f)
    elif a.cmd == "build-reference":
        from .assess import build_reference
        from .reference import local_recordings
        ref = build_reference(local_recordings(a.audio), _aligner(a.aligner), max_formant=a.max_formant)
        ref.save(a.out)
        print(f"reference with {len(ref.meta['reciters'])} reciters, {len(ref.instances)} instances -> {a.out}")
    elif a.cmd == "assess":
        from .assess import Assessor
        from .scoring import Reference
        ph, dets = _phonemes(a)
        rep = Assessor(_aligner(a.aligner, a.cache), Reference.load(a.reference), a.mode, max_formant=a.max_formant,
                       phonemes=ph, detectors=dets).assess(a.audio, a.surah, a.ayah)
        print(rep.to_json() if a.json else rep.summary())
        if a.aligner.startswith("muaalem"):
            from .align.muaalem import AI_ADVISORY_NOTICE
            print("\n" + AI_ADVISORY_NOTICE, file=sys.stderr if a.json else sys.stdout)
    elif a.cmd == "false-flags":
        from .reference import local_recordings
        from .scoring import Reference
        from .validation import false_flags
        recs = list(local_recordings(a.audio))
        if a.ayat:
            keep = set(_ayat(a.ayat))
            recs = [r for r in recs if (r[1], r[2]) in keep]
        ph, dets = _phonemes(a)
        res = false_flags.run(recs, _aligner(a.aligner, a.cache), Reference.load(a.reference),
                              phonemes=ph, detectors=dets)
        print(false_flags.format_results(res))
    elif a.cmd == "qdat":
        from .assess import Assessor
        from .scoring import Reference
        from .validation import qdat
        ph, dets = _phonemes(a)
        asr = Assessor(_aligner(a.aligner, a.cache), Reference.load(a.reference), a.mode, phonemes=ph, detectors=dets)
        print(qdat.format_results(qdat.evaluate(a.parquet, asr, a.limit), a.mode))
    elif a.cmd == "tune-phonemes":
        from .assess import Assessor
        from .reference import local_recordings
        from .validation import phoneme_tune
        al = _aligner(a.aligner, a.cache)
        keep = set(_ayat(a.ayat))
        recs = [r for r in local_recordings(a.audio) if (r[1], r[2]) in keep]
        items = phoneme_tune.heard_strings(recs, al, Assessor(al))
        res = phoneme_tune.fit(items)
        res["ikhfa"] = phoneme_tune.fit_ikhfa(phoneme_tune.ikhfa_shares(recs, al, Assessor(al)))
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "export-labeling":
        from .acoustics import load_audio
        from .assess import Assessor
        from .reference import local_recordings
        from .validation.labeling import export_tasks
        asr = Assessor(_aligner(a.aligner))

        def items():
            for rec, s, ay, path in local_recordings(a.audio):
                y = load_audio(path)
                an = asr.analysis(s, ay)
                yield f"{rec}/{path.name}", path, an, asr.align(an, y, 16000, path), 16000, y
        n = export_tasks(items(), a.out, per_rule_max=a.per_rule, seed=a.seed)
        print(f"{n} blind tasks written to {a.out}")


if __name__ == "__main__":
    main()
