# tajweed-assessor

A standalone tajweed assessment module for **Hafs ʿan ʿAsim by the Shatibiyyah route**.
Give it a recording of an ayah, and it reports each error as **lahn jali** or **lahn khafi**. Every error comes with the rule, the exact word and letter in the verse, the time in the audio, the measured value, and how that value compares with certified reciters.

## Pipeline

```
Uthmani text (KFGQPC, or Tanzil as a fallback)
  -> text/phonemizer.py      orthography to phonemes, with the source letter of every phone
  -> rules/catalog.py        al-Jazariyyah / al-Nashr rules as context rules over phones
     rules/variants.py       what the Shatibiyyah route permits (awjuh) at each place
  -> align/                  forced alignment: CTC model (Quran Muʿallim built in, or any HF CTC model) or MFA
  -> acoustics/              durations in harakat, nasal murmur, A1-P0, F2, qalqalah burst, pauses
  -> scoring.py              robust z score against >= 5 reciters plus the reciters' own range
  -> phonemes.py             second detector: what the model heard vs the expected phonetic script
                             (quran-transcript), judged against the route's permitted lengths
  -> assess.py               Report: lahn jali / khafi, position, measurement, reference, detector
```

**Strictness modes** (`config.py`) run on the same engine:
- `learner`: reports lahn jali only, with lenient thresholds (z > 3.5 and well outside the reciters' range).
- `teacher`: reports jali and khafi, with tight thresholds (z > 2.0, a small margin past the range). It also checks consistency, for example that munfasil is never held longer than muttasil.

A value inside the range that certified reciters actually produced is **never** flagged in either mode.

**Two detectors** (`--detectors acoustic,phonemes`, both on by default with `--aligner muaalem`):
- `acoustic`: measures each rule (durations, nasal murmur, bursts, formants) against certified reciters.
- `phonemes`: compares what the model heard, written in the Quran phonetic script, with the script the text requires. This is the check the Tajweed Mufti server runs, but it accepts every length the Shatibiyyah route permits. It needs `quran-transcript` (`.[phonemes]`).

Each error says which detector found it (`acoustic`, `phonemes` or `both`). Their tolerances were fitted on reciters only. `assess.RULE_POLICY` sets, per rule, whether an acoustic finding needs confirmation from the phonemes detector (currently only ghunnah mushaddadah). See [docs/VALIDATION.md](docs/VALIDATION.md#round-3-the-apps-phoneme-check-as-a-second-detector).

## Quick start

```bash
pip install -e .[ctc,qdat,phonemes,dev]
pytest                                   # 61 tests
tajweed phonemize 5 109                  # phonemes and every rule instance in an ayah
tajweed rules                            # the rule catalogue (see docs/RULES.md)

# reference from EveryAyah reciters (murattal, Hafs)
tajweed download-everyayah --ayat 1:1-7,5:109,112:1-4 --out data/reciters
tajweed build-reference --audio data/reciters --aligner muaalem --out ref.json
tajweed assess learner.wav 1 2 --reference ref.json --aligner muaalem --mode teacher
```

To use the official KFGQPC text, pass `--kfgqpc <file>` or set `TAJWEED_KFGQPC_TEXT`. JSON records (`sura_no`, `aya_no`, `aya_text`) and `sura|aya|text` lines are both supported. KFGQPC code points (U+06E1 sukun, U+08F0–08F2 open tanween) are normalised to the same internal form as Tanzil's.

## What the text and rule layer guarantees (tested on all 6,236 ayat)

- Every ayah parses and phonemises. This covers hamzat al-wasl, lam shamsiyya and qamariyya, silent letters, dagger alif, silah, tanween, ta marbuta, the muqattaʿat letter names, and waqf/wasl forms. The special readings (imala in مجريها, tashil in ءأعجمي, ishmam in تأمنا, and the seen in يبصط) are handled too.
- **The madd classification agrees with the mushaf's madd sign (U+0653) at every position**, except at the last word of an ayah. There the sign anticipates joining the next ayah, and the module's default is to pause.
- **The noon/meem classification (izhar, idgham, ikhfa, iqlab) agrees with the mushaf's marks at every position** (sukun for izhar, a bare letter for idgham/ikhfa, a small meem for iqlab). The muqattaʿat are the only exception, because they carry no marks.

These two checks compare independent context rules against the mushaf's own orthography, so a disagreement would show up as a failing test.

## Validation: built, and what is still needed

See [docs/VALIDATION.md](docs/VALIDATION.md).

## AI advisory notice (required when using the Muʿallim aligner)

`--aligner muaalem` uses [obadx/muaalem-model-v3_2](https://huggingface.co/obadx/muaalem-model-v3_2), released under the Quran Muaalem License (QML) v1: Apache 2.0 plus conditions. The model is downloaded at run time and is not included in this repository. QML v1 requires that end users be shown the following notice, available in code as `tajweed_assessor.align.muaalem.AI_ADVISORY_NOTICE` and printed by `tajweed assess`. QML v1 also requires Sharia-compliant use, no advertisements or tracking, and a free-access path where applicable. Read the model's LICENSE before you ship an app.

> This Quranic Teacher is an artificial-intelligence model that may make mistakes. It is intended for assistance only and must not be relied upon. It is not a replacement for a proficient, authorized teacher, because the Quran is only received through oral transmission (mushafahah).
>
> هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.

## Licences and sources

The code is MIT-licensed (see [LICENSE](LICENSE)). The bundled Tanzil text and the Muʿallim model keep their own terms, listed below and in [NOTICE](NOTICE).

The bundled `data/tanzil-uthmani.xml` is a verbatim copy of the Tanzil Quran Text (Uthmani 1.1), © Tanzil Project, CC BY 3.0, https://tanzil.net. QDAT on Hugging Face (obadx/qdat) is MIT-licensed and is not bundled.
