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

## Amendments, made before any sealed speaker was scored

**A1 (16 Dec). QDAT lists some people twice.** Found while reading the clips: 102 groups of
byte-identical audio (210 of the 1,505 clips), 74 of them under two different speaker ids. Eight
people appear under two or three ids: s6 = s8, s39 = s46, s65 = s66 = s95, s74 = s140, s78 = s80,
s91 = s102, s96 = s142, s111 = s117. `scripts/ikhfa/dupes.py` finds them and writes
`scripts/ikhfa/persons.json` (identical files; a second check, on loudness contours, for the same
recording stored in another form found no further pair across speakers). Two of those people
straddle the sealed line: s102 and s142 are sealed, s91 and s96 were drawn for development.

- The sealed list stays as drawn.
- s91 and s96 are dropped from development (fitting, limits, cross-validation).
- Speaker ids that share recordings are one person: kept in one fold, drawn together in the bootstrap.
- Identical audio is used once in any table.
- A clip that was not annotated carries its person's kind only where all annotated clips of that
  person agree (s111's annotated take was heard as a held clear noon, s117's as a short one).
- What had already happened: the annotated clip of s91 had been in the first exploratory
  cross-validations on development speakers (totals only; it was not among the 60 clips whose
  spectrograms were looked at). The annotated clip of s96 had not been in any table. Nothing was
  frozen. Every development number in the report comes from the corrected tables.
- Seven identical recordings carry opposite QDAT ikhfa labels (correct under s111, wrong under s117).

**A2. Boundaries.** No extra boundary rule: the module's boundaries are used as they are. Against
the 60 hand marks (module minus mark): nasal start median 0 ms, mean absolute 36 ms; nasal end
median 0 ms, mean absolute 23 ms; vowel start +10 ms and 22 ms; end of the ta -5 ms and 10 ms.

**A3. T3 is scored through the module's own code.** `scripts/ikhfa/share_rule.py` is applied to the
module's report (`module_run.py`). It takes the share from the model output the module aligned on;
for a clip the module read again with silence added at both ends that differs a little from the
clip's own pass. "Becomes a flag" means: the unsure note about the ikhfa of «أَنتَ» is replaced by a
flag. The table of shares from the clip's own pass is reported beside it.

**A4. Scope of the rule, if T3 passes:** the word «أَنتَ» in 5:109, teacher mode (the error is a
lahn khafi), with the limit as frozen. No other word, and no other place of this word, is covered:
none has been tested.

**A5. The reserve pass rule, made exact:** the module with the rule on, in teacher and in learner
mode, on 5:109 of the 35 reserve reciters, must raise no flag of any kind. A reading that cannot
be had, cut or followed is reported and left out.

**A6. Also reported from the sealed speakers, with no pass rule attached:**
- how many held clear noons, hidden noons and certified readings score above two "note" levels of
  the T2 score: the levels that 10% and 2.5% of the safe development readings exceed in
  cross-validation;
- whether the model's own output (the plain-noon share) tells a held clear noon from a hidden one
  (AUC);
- of the QDAT ikhfa errors the module says nothing about, the share that looks like correct
  readings: twice the share whose T2 score lies below the median score of the sealed readings
  nobody calls wrong (certified readings and learner clips both annotations call correct), at most
  1. If a set of clips sounded like correct readings, half of it would fall below that median; if
  all of it sounded different, none would.

**A7. Two more things reported from the sealed speakers, with no pass rule attached** (added before
the systems were frozen):
- the curve with QDAT's own label as the error: for every limit of the T2 score, how many of the
  QDAT ikhfa errors the module says nothing about (every clip of the sealed speakers) lie above it,
  against the sealed certified readings above it and against the clips QDAT calls correct, of
  speakers heard as hidden and of speakers heard with a held clear noon;
- QDAT's label among the held-clear speakers. QDAT calls about half of the speakers with a held
  clear noon wrong and half correct. Reported: AUC of QDAT-wrong against QDAT-correct clips over
  every clip of the sealed held-clear speakers, for the T2 score and for a classifier fitted for
  exactly this on the development speakers (people kept apart, interval over people). If neither is
  above chance, nothing we measure in the sound follows QDAT's split of these speakers.
