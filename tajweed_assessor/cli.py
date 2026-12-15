"""Command line interface.

  tajweed phonemize 1 7                     phonemes and rule instances of an ayah
  tajweed rules [--markdown]                list every rule with its sources
  tajweed download-everyayah --ayat 1:1-7 --out data/reciters
  tajweed build-reference --audio data/reciters --aligner ctc:MODEL:map.json --out ref.json
  tajweed assess learner.wav 1 2 --reference ref.json --aligner ... --mode teacher
  tajweed false-flags --audio data/reciters --reference ref.json --aligner ...
  tajweed qdat --parquet data/qdat --aligner muaalem --mode teacher [--speakers by_speaker.csv]
  tajweed zero-flags --audio data/reciters --aligner muaalem --tuning A,B,... --held X,Y,... [--qdat data/qdat] --out norms.json
  tajweed tune-phonemes --audio data/reciters --aligner muaalem --ayat 1:1-7,2:1-5
  tajweed export-labeling --audio rec_dir --aligner ... --out labeling/
  tajweed kappa --key labeling/PRIVATE_key.csv --teacher A=a.csv --teacher B=b.csv [--system s.csv]
  tajweed heldout --audio data/reciters --aligner muaalem --out abstain.json
  tajweed export-gold --audio data/reciters --aligner muaalem --out gold/ --n 200
  tajweed boundary-error --gold gold/ --pred gold/_aligner/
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
    p.add_argument("--route", default="shatibiyyah", choices=["shatibiyyah", "qasr_munfasil", "unknown"],
                   help="shatibiyyah (default); qasr_munfasil: a route that shortens the separated madd; "
                        "unknown: the reader's route is not known, a short separated madd is listed as unsure")
    p.add_argument("--abstain", default="default",
                   help="abstain table (JSON), 'default' for the bundled one, or 'none' to flag every finding")


def _abstain(spec):
    if spec == "none":
        return None
    if spec == "default":
        return "default"
    from .abstain import Abstain
    return Abstain.load(spec)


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
    p.add_argument("--reference", help="per-instance reference (not needed with the Quran Muʿallim aligner, which carries pooled norms)")
    p.add_argument("--aligner", required=True)
    p.add_argument("--mode", default="learner", choices=["learner", "teacher"])
    p.add_argument("--max-formant", type=float, default=5000.0, help="5000 adult male, 5500 female/child")
    p.add_argument("--json", action="store_true"); _detector_args(p)
    p = sub.add_parser("false-flags"); p.add_argument("--audio", required=True); p.add_argument("--reference", required=True)
    p.add_argument("--aligner", required=True); p.add_argument("--ayat", help="only these ayat, e.g. 5:109,112:1-4")
    _detector_args(p)
    p = sub.add_parser("qdat"); p.add_argument("--parquet", required=True); p.add_argument("--reference")
    p.add_argument("--aligner", required=True); p.add_argument("--mode", default="teacher"); p.add_argument("--limit", type=int)
    p.add_argument("--speakers", help="write the speaker-by-speaker table here (CSV; pooled-norms path)")
    _detector_args(p)
    p = sub.add_parser("tune-phonemes"); p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True)
    p.add_argument("--ayat", default="1:1-7,2:1-5", help="tuning ayat only"); p.add_argument("--cache")
    p = sub.add_parser("heldout", help="zero-false-flag test on reciters never used for tuning")
    p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True); p.add_argument("--cache")
    p.add_argument("--tune-ayat", default="1:1-7,2:1-5"); p.add_argument("--eval-ayat", default="5:109,112:1-4,113:1-5,114:1-6")
    p.add_argument("--fixed-tuning", default=",".join([
        "Husary_128kbps", "Minshawy_Murattal_128kbps", "Alafasy_128kbps", "Abdul_Basit_Murattal_192kbps",
        "Muhammad_Ayyoub_128kbps", "Ayman_Sowaid_64kbps", "Hudhaify_128kbps", "Abdullah_Basfar_192kbps"]),
        help="reciters always in the tuning set (the 8 used since round 1)")
    p.add_argument("--n-extra", type=int, default=9); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the fitted abstain table here")
    p = sub.add_parser("zero-flags", help="pooled norms from tuning reciters, leave-one-reciter-out, held-out test")
    p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True); p.add_argument("--cache")
    p.add_argument("--tuning", required=True, help="comma-separated reciter folders used for the norms")
    p.add_argument("--held", default="", help="comma-separated reciter folders tested once against the norms")
    p.add_argument("--tune-ayat", default="1:1-7,2:1-5,78:1-20,87:1-19,97:1-5,108:1-3,111:1-5")
    p.add_argument("--eval-ayat", default="5:109,112:1-4,113:1-5,114:1-6")
    p.add_argument("--route", default="unknown", choices=["unknown", "shatibiyyah", "detected"],
                   help="how the certified reciters are judged: unknown (default; their routes are not declared, a "
                        "short separated madd is unsure), shatibiyyah (strictly), or detected (each reader's route "
                        "is read from --route-ayat)")
    p.add_argument("--route-ayat", default="1:1-7,2:1-5", help="ayat a held-out reader's route is read from (--route detected)")
    p.add_argument("--qdat", help="folder with the QDAT parquet files: fits the confidence curves and stores them with the norms")
    p.add_argument("--out", help="write the fitted norms here (JSON)")
    p = sub.add_parser("export-gold", help="TextGrids for hand-correcting phone boundaries")
    p.add_argument("--audio", required=True); p.add_argument("--aligner", required=True)
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=200); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("boundary-error"); p.add_argument("--gold", required=True); p.add_argument("--pred", required=True)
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
        al = _aligner(a.aligner, a.cache)
        if not a.reference and getattr(al, "norms", None) is None:
            raise SystemExit("this aligner has no pooled norms: pass --reference")
        rep = Assessor(al, Reference.load(a.reference) if a.reference else None, a.mode, max_formant=a.max_formant,
                       phonemes=ph, detectors=dets, abstain=_abstain(a.abstain), route=a.route).assess(a.audio, a.surah, a.ayah)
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
    elif a.cmd == "heldout":
        from .assess import Assessor
        from .phonemes import PhonemeDetector
        from .reference import local_recordings
        from .validation import heldout as H
        al = _aligner(a.aligner, a.cache)
        ph = PhonemeDetector()
        tune_ay, eval_ay = set(_ayat(a.tune_ayat)), set(_ayat(a.eval_ayat))
        recs = [r for r in local_recordings(a.audio) if (r[1], r[2]) in tune_ay | eval_ay]
        meas = H.measure_recordings(recs, Assessor(al, phonemes=ph, abstain=None),
                                    on_error=lambda *x: print("  FAIL", *x))
        reciters = sorted({r for r, *_ in meas})
        tune, held = H.split_reciters(reciters, a.fixed_tuning.split(","), a.n_extra, a.seed)
        routes = {r: H.route_of(meas, r, tune_ay) for r in reciters}
        print(f"tuning reciters ({len(tune)}): {', '.join(tune)}\nheld-out ({len(held)}): {', '.join(held)}")
        print("qasr al-munfasil (from tuning ayat):", ", ".join(r for r in reciters if routes[r] != "shatibiyyah") or "none")

        def asr_for(mode, ref, route, abst):
            return Assessor(al, ref, mode, phonemes=ph, abstain=abst, route=route)
        ab, _ = H.fit_abstain(meas, asr_for, set(tune), tune_ay, routes)
        if a.out:
            ab.save(a.out)
        ref = H.build_reference(meas, set(tune), eval_ay)
        for mode in ("learner", "teacher"):
            for label, rts in (("route-aware", routes), ("Shatibiyyah for all", None)):
                print(H.format_result(H.judge(meas, asr_for, mode, set(held), eval_ay, ref, routes=rts, abstain=ab), label))
    elif a.cmd == "zero-flags":
        from .assess import Assessor
        from .norms import Norms
        from .phonemes import PhonemeDetector
        from .reference import local_recordings
        from .validation import zero_flags as Z
        al = _aligner(a.aligner, a.cache)
        ph = PhonemeDetector()
        tune_ay, eval_ay, route_ay = set(_ayat(a.tune_ayat)), set(_ayat(a.eval_ayat)), set(_ayat(a.route_ayat))
        tune, held = set(a.tuning.split(",")), set(x for x in a.held.split(",") if x)
        if tune & held:
            raise SystemExit("a reciter cannot be in both --tuning and --held")
        asr = Assessor(al, phonemes=ph, abstain=None, norms=None)
        recs = []
        for rec, s_, ay, path in local_recordings(a.audio):
            if rec in tune | held and (s_, ay) in tune_ay | eval_ay:
                try:
                    recs.append((rec, s_, ay, asr.measure(str(path), s_, ay)))
                except Exception as e:                      # reported, not hidden
                    print("  FAIL", rec, s_, ay, repr(e))

        def asr_for(mode, norms, route):
            return Assessor(al, mode=mode, phonemes=ph, norms=norms, route=route, abstain=None)
        rts = Z.routes(recs, tune)
        # judged with the norms as the file holds them (pool values are rounded when saved, and a
        # length that equals a pool percentile falls on one side or the other of the unsure line)
        nm = Norms.from_dict(Z.fit_norms(recs, tune, tune_ay, rts).to_dict())
        route = None if a.route == "detected" else a.route
        print(f"norms from {len(tune)} reciters, {nm.meta.get('n_recordings')} recordings, {len(nm.pools)} pools; "
              f"Z {nm.z_flag}, margin {nm.kappa}")
        for mode in ("teacher", "learner"):
            print(Z.loro(recs, asr_for, mode, tune, tune_ay, tune_ay | eval_ay, rts, route=route)
                  .summary(f"leave one tuning reciter out, route {a.route}"))
        if a.qdat:
            # learners are judged by the Shatibiyyah; their teachers' labels calibrate the confidence
            from . import confidence as CF
            from .validation import qdat
            asr_q = asr_for("teacher", nm, "shatibiyyah")
            rows = qdat.tier_table(qdat.measure_clips(a.qdat, asr_q, on_error=lambda *x: print("  FAIL", *x)), asr_q)
            print(qdat.format_tiers(qdat.tier_results(rows), "teacher mode"))
            print(qdat.reliability_report(rows))
            fit_rows = qdat.confidence_rows(rows)
            nm.confidence = CF.fit_model(fit_rows, {"source": "QDAT (obadx/qdat)", "instances": len(fit_rows),
                                                    "speakers": len({r["speaker"] for r in fit_rows})})
        if a.out:
            nm.save(a.out)
        if held:
            hr = Z.routes(recs, held, ayat=route_ay, by_surah=False) if route is None else None
            for mode in ("teacher", "learner"):
                print(Z.judge(recs, asr_for, mode, held, eval_ay, nm, hr, route=route)
                      .summary(f"held-out reciters, evaluation ayat, route {a.route}"))
            print(Z.format_p_calibration(*Z.p_calibration(recs, held, eval_ay, nm, Z.routes(recs, held))))
    elif a.cmd == "export-gold":
        from .acoustics import load_audio
        from .assess import Assessor
        from .reference import local_recordings
        from .validation.boundaries import export_gold
        asr = Assessor(_aligner(a.aligner), abstain=None)

        def items():
            for rec, s, ay, path in local_recordings(a.audio):
                ms = asr.measure(str(path), s, ay)
                if ms.status == "ok":
                    y = load_audio(path)[int(ms.offset * 16000):]
                    yield f"{rec}/{path.stem}", y, 16000, ms.an, ms.segs
        print(f"{export_gold(items(), a.out, a.n, a.seed)} recordings written to {a.out}")
    elif a.cmd == "boundary-error":
        from .validation.boundaries import boundary_error
        print(boundary_error(a.gold, a.pred).format())
    elif a.cmd == "qdat":
        from .assess import Assessor
        from .scoring import Reference
        from .validation import qdat
        ph, dets = _phonemes(a)
        al = _aligner(a.aligner, a.cache)
        if not a.reference and getattr(al, "norms", None) is not None:
            # pooled norms: flags and unsure notes, speaker by speaker, and how well the confidence holds
            asr = Assessor(al, mode=a.mode, phonemes=ph, detectors=dets, route=a.route, abstain=None)
            rows = qdat.tier_table(qdat.measure_clips(a.parquet, asr, a.limit, on_error=lambda *x: print("  FAIL", *x)), asr)
            print(qdat.format_tiers(qdat.tier_results(rows), f"mode={a.mode}"))
            table = qdat.by_speaker(rows)
            print(qdat.format_speakers(table))
            if a.speakers:
                import csv
                with open(a.speakers, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(table[0]))
                    w.writeheader()
                    w.writerows(table)
            if len({r["speaker"] for r in rows}) >= 10:
                print(qdat.reliability_report(rows))
        else:
            if not a.reference:
                raise SystemExit("this aligner has no pooled norms: pass --reference")
            asr = Assessor(al, Reference.load(a.reference), a.mode, phonemes=ph, detectors=dets)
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
