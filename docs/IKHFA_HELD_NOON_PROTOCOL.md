# Held clear noon in «أَنتَ» (5:109): rules set before any fitting

Written 16 Dec 2026, before any classifier was fitted and before any measure was taken on a sealed
speaker. The draw is `scripts/ikhfa/seal.py` (seed 20261217), its output `scripts/ikhfa/split.json`.

## Question

Can a clear noon held as long as an ikhfa be told from a correct ikhfa in the sound of the word
«أَنتَ»? The module reports it only if it can.

## Recordings (all already held)

- **QDAT**: 1,505 clips of 161 learners reading the end of 5:109.
- **qdat_bench**: a second annotation of one clip for each of 159 of those learners, by one
  annotator. Each speaker's *kind* is read from that transcript: `hidden` (ں, 65 speakers, one of
  them "partial"), `short_clear` (one ن, 48), `held_clear` (ن repeated, 46).
- **Certified readings** of 5:109: the 41 EveryAyah reciters of rounds 4 and 5 and the 30
  mp3quran.net reciters of test 2. All have been used before (norms, earlier tests).
- **Reserve**: the 35 mp3quran.net reciters never opened. They stay unopened until step 6 below.

What is known and what is inferred: the kind is one annotator's judgement of one clip per speaker.
A speaker's other clips carry that kind only by assumption. Claude cannot hear audio; everything
called "hand-marked" is marked on spectrograms.

## Sealed speakers

One third of each group, drawn by seed before anything else: 15 of 46 held-clear, 22 of 65 hidden,
16 of 48 short-clear speakers, 14 of 41 EveryAyah reciters, 10 of 30 mp3quran reciters. Until the
systems below are frozen in a pushed commit, no audio, spectrogram, measure, model output or verdict
of a sealed speaker is looked at. (Step 1, the reproduction of the published result with the
authors' own model and rule, runs on all 159 clips and reports only the totals.) A reciter whose
file cannot be had or read is reported and left out.

## Work on development speakers only

1. 60 clips marked by hand (vowel, nasal, ta): 20 held-clear, 20 hidden, 20 certified, drawn by
   seed 20261217 from the development speakers.
2. Segments for every other clip come from the module's alignment, with one automatic boundary
   rule checked against the 60 marks.
3. Acoustic measures in Parselmouth; layer outputs of the muaalem encoder and of WavLM, averaged
   over the nasal and over the last part of the vowel.
4. Every choice (measures, layer, classifier, regularisation, whether a speaker's other clips are
   used for fitting) is made by cross-validation that keeps each speaker's clips together.

## Tests, each scored once on the sealed speakers

Intervals: percentile 95% from 2,000 bootstrap draws over speakers.

**T1. Is the difference in the signal?** Held clear noon (positive) against hidden noon (negative),
QDAT learners only, so that both sides share microphones and voices. Two frozen classifiers: A on
the acoustic measures, B on encoder layers. Score: AUC on the sealed speakers' annotated clips.
"In the signal" means the interval's lower end is above 0.5. Also reported: the same with the
sealed certified readings added to the negatives, and on all clips of the sealed speakers (kind by
assumption).

**T2. Can the module report it?** One frozen score and one limit. The limit is set on development
data only: above the highest cross-validated score of any development certified reading and of any
development learner clip that both annotations call a correct ikhfa, by 1.5 spreads (the module's
existing margin rule, `norms.py`). Passes on the sealed speakers if all three hold:
  - no flag on a sealed certified reading;
  - no flag on a sealed learner clip that both annotations call correct;
  - at least 20% of the sealed held-clear annotated clips are flagged.

**T3. Plain-noon share for the short clear noon.** Share = sum over the nasal's frames of P(ن) /
(P(ن) + P(ں)) from the muaalem phoneme posteriors. Limit: from development certified readings only,
by the same margin rule on the logit of the share. Passes if no sealed certified reading and no
sealed both-correct learner clip is flagged, and at least half of the sealed short-clear annotated
clips that the module now calls "unsure" become flags.

**Reported whatever the outcome:** the whole curve on the sealed speakers, for every limit: share
of held-clear errors found against certified readings flagged and against hidden-noon learners
flagged.

## Reserve reciters

Opened once, and only for a test (T2, T3) that passed on the sealed speakers: 5:109 of the 35
reserve reciters, cut by the test-2 method with the deeper pause level (-15 dB or deeper). Passes
with zero flags. If neither test passes on the sealed speakers, the reserve stays unopened.

## Module

Changed only by a test that passes on the sealed speakers and on the reserve reciters. Otherwise
nothing in `tajweed_assessor/` changes and the result is reported as it is.
