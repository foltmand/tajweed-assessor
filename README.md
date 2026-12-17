# tajweed-assessor

A standalone tajweed assessment module for **Hafs ʿan ʿAsim by the Shatibiyyah route**.
Give it a recording of an ayah, and it reports each error as **lahn jali** or **lahn khafi**, and lists as **unsure** what a teacher should listen to. Every finding comes with the rule, the exact word and letter in the verse, the time in the audio, the measured value, how that value compares with certified reciters and, where it can be given, the probability that a teacher would mark it wrong.

## Pipeline

```
Uthmani text (KFGQPC, or Tanzil as a fallback)
  -> text/phonemizer.py      orthography to phonemes, with the source letter of every phone
  -> rules/catalog.py        al-Jazariyyah / al-Nashr rules as context rules over phones
     rules/variants.py       what the route permits (awjuh) at each place
  -> reading.py              what was actually read: breath groups, stops (waqf and ibtida forms),
                             repeated phrases, speech that is not the ayah
  -> align/                  forced alignment: CTC model (Quran Muʿallim built in, or any HF CTC model) or MFA
     align/refine.py         boundaries moved to acoustic landmarks (fitted on gold marks)
  -> acoustics/              lengths in seconds and in the reader's own harakah, letter scores
  -> norms.py                each value against the pooled values of certified reciters, per rule
  -> phonemes.py             second detector: what the model heard vs the expected phonetic script
                             (quran-transcript), judged against the route's permitted lengths
  -> confidence.py           probability that a teacher marks the finding wrong (rules with labelled data)
  -> assess.py               Report: errors (jali / khafi), unsure, position, measurement, detector
```

**Three verdicts.** With the Quran Muʿallim aligner the module carries pooled norms from 21 certified reciters (`data/muaalem_norms.json`):
- **error**: the value lies beyond everything those reciters produced, by a margin. Where the second detector reports the same fault, half the margin is enough (for the three rules with teacher-labelled learner data).
- **unsure**: the value lies in the outer band of what certified reciters do, or only the second detector reports it. A teacher should listen.
- nothing is said otherwise.

A recording the model cannot follow is reported as unassessable, with no errors.

**Two safeguards** (`assess.py`, `align/`):
- *A second reading.* The model does not hear the first or last word of a recording that is cut right at the speech. When the first or last word of the ayah is not found, the recording is read again with a little silence added at both ends, and the reading that finds more words is kept (`edge_pads`).
- *Loose boundaries.* On a very long vowel the model marks the vowel's start and the next consonant, and nothing in between, so the boundary between the two is not known exactly. A length error there is reported as an error only if it holds wherever in that stretch the boundary lies. Otherwise it is listed as unsure (`loose_boundary`).

**Strictness modes** (`config.py`) run on the same engine:
- `learner`: reports lahn jali only.
- `teacher`: reports jali and khafi.

**Route** (`--route`): `shatibiyyah` (default) treats a short separated madd as an error. `qasr_munfasil` is for a reader who declares the short route. `unknown` is for a reader whose route is not known: a short separated madd is then at most "unsure".

**Two detectors**:
- `acoustic`: lengths (madd, ghunnah, doubled consonants, short vowels) and letter scores, each against certified reciters.
- `phonemes`: compares what the model heard, written in the Quran phonetic script, with the script the text requires. This is the check the Tajweed Mufti server runs, but it accepts every length the route permits. It needs `quran-transcript` (`.[phonemes]`).

Each finding says which detector found it (`acoustic`, `phonemes` or `both`). Heavy and light letters, qalqalah and the presence of a nasal sound have no acoustic check at present: they are noted only by the phonemes detector, as "unsure" (see [docs/VALIDATION.md](docs/VALIDATION.md)).

Other aligners have no pooled norms. They use the older per-word comparison with a reference built from reciters (`tajweed build-reference`, `--reference ref.json`).

## Quick start

```bash
pip install -e .[ctc,qdat,phonemes,dev]
pytest                                   # 116 tests
tajweed phonemize 5 109                  # phonemes and every rule instance in an ayah
tajweed rules                            # the rule catalogue (see docs/RULES.md)

tajweed assess learner.wav 1 2 --aligner muaalem --mode teacher
tajweed assess reciter.mp3 112 1 --aligner muaalem --mode teacher --route unknown
```

To use the official KFGQPC text, pass `--kfgqpc <file>` or set `TAJWEED_KFGQPC_TEXT`. JSON records (`sura_no`, `aya_no`, `aya_text`) and `sura|aya|text` lines are both supported. KFGQPC code points (U+06E1 sukun, U+08F0–08F2 open tanween) are normalised to the same internal form as Tanzil's.

## What the text and rule layer guarantees (tested on all 6,236 ayat)

- Every ayah parses and phonemises. This covers hamzat al-wasl, lam shamsiyya and qamariyya, silent letters, dagger alif, silah, tanween, ta marbuta, the muqattaʿat letter names, and waqf/wasl forms. The special readings (imala in مجريها, tashil in ءأعجمي, ishmam in تأمنا, and the seen in يبصط) are handled too.
- **The madd classification agrees with the mushaf's madd sign (U+0653) at every position**, except at the last word of an ayah. There the sign anticipates joining the next ayah, and the module's default is to pause.
- **The noon/meem classification (izhar, idgham, ikhfa, iqlab) agrees with the mushaf's marks at every position** (sukun for izhar, a bare letter for idgham/ikhfa, a small meem for iqlab). The muqattaʿat are the only exception, because they carry no marks.

These two checks compare independent context rules against the mushaf's own orthography, so a disagreement would show up as a failing test.

## Validation: built, and what is still needed

See [docs/VALIDATION.md](docs/VALIDATION.md). In short (December 2026):
- Two clean tests on certified reciters who were never used for tuning, each run once under rules fixed beforehand: 20 reciters from EveryAyah (319 recordings) and 30 from mp3quran.net (360 recordings, [protocol](docs/TEST2_PROTOCOL.md)). On the planned ayat: 0 false flags in teacher mode and 0 in learner mode in both tests.
- Outside the planned ayat the round 5 system flagged «الٓمٓ» (2:1) twice in 1,213 recordings, an alignment error at a six-count madd. The loose-boundary safeguard holds these back: 0 flags on all 654 clips of the second test.
- On QDAT learners, confident flags find 44%, 12% and 56% of the separated-madd, ghunnah and ikhfa errors. With "unsure" counted: 72%, 88% and 68%. No clip that QDAT calls correct is flagged for the first two rules. For ikhfa, 2 of 804 are, and no teacher has listened to them yet.
- The ghunnah check of the doubled noon was then tested on eleven other ayat: 4,227 learner clips of QDAT2, rules pushed first ([docs/GHUNNAH_QDAT2.md](docs/GHUNNAH_QDAT2.md)). 133 of its 135 flagged clips carry the dataset's error label. Flags find 7% of the errors and flags with "unsure" 70%, against 12% and 88% on QDAT's one ayah.
- Ikhfa was at 32% until 16 December. A study of one word, «أَنتَ» in 5:109, with a third of the speakers sealed and the rules pushed first ([docs/IKHFA_HELD_NOON.md](docs/IKHFA_HELD_NOON.md)), added one rule: a short clear noon in that word is flagged from the model's own plain-noon share. It passed on the sealed speakers and on 30 reserve reciters with no flag on any certified reading.
- The ikhfa errors that are still missed are mostly one kind: a clear noon held as long as an ikhfa. The same study found that it does differ from a hidden noon in the sound (AUC 0.94 on sealed speakers), but not by enough to flag it without false flags, so the module does not report it. QDAT's own label calls it correct for almost half of the speakers who read it, and nothing measured tells those speakers from the others. Closing the gap needs the model trained on learner clips labelled by kind.
- Phone boundaries against 143 two-second windows marked after the correction was frozen (marked by Claude from spectrograms, not by ear): mean error 45 ms as the aligner gives them, 24 ms with the correction.
- Known gaps: a word at the very start or end of a recording is still sometimes reported as not found and is not checked (39 words in the 1,505 QDAT clips; 73 before the second reading was added). On QDAT2, where many recordings stop inside the last word, that word is dropped in 162 of 4,227 clips. At a loose boundary the flag is held back, but the two lengths are still measured wrongly.
- Not done yet: labels from ijazah-holding teachers (kappa), boundaries marked by a phonetician, and recall for rules that QDAT does not label.

## AI advisory notice (required when using the Muʿallim aligner)

`--aligner muaalem` uses [obadx/muaalem-model-v3_2](https://huggingface.co/obadx/muaalem-model-v3_2), released under the Quran Muaalem License (QML) v1: Apache 2.0 plus conditions. The model is downloaded at run time and is not included in this repository. QML v1 requires that end users be shown the following notice, available in code as `tajweed_assessor.align.muaalem.AI_ADVISORY_NOTICE` and printed by `tajweed assess`. QML v1 also requires Sharia-compliant use, no advertisements or tracking, and a free-access path where applicable. Read the model's LICENSE before you ship an app.

> This Quranic Teacher is an artificial-intelligence model that may make mistakes. It is intended for assistance only and must not be relied upon. It is not a replacement for a proficient, authorized teacher, because the Quran is only received through oral transmission (mushafahah).
>
> هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.

## Licences and sources

The code is MIT-licensed (see [LICENSE](LICENSE)). The bundled Tanzil text and the Muʿallim model keep their own terms, listed below and in [NOTICE](NOTICE).

The bundled `data/tanzil-uthmani.xml` is a verbatim copy of the Tanzil Quran Text (Uthmani 1.1), © Tanzil Project, CC BY 3.0, https://tanzil.net. QDAT on Hugging Face (obadx/qdat) is MIT-licensed and is not bundled.
