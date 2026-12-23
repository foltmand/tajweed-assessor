# Held clear noon in «أَنتَ» (5:109): can it be told from a correct ikhfa?

Study of 16 Dec 2026, on one word and on recordings already held. The rules were pushed before any fitting ([`IKHFA_HELD_NOON_PROTOCOL.md`](IKHFA_HELD_NOON_PROTOCOL.md), with seven amendments, all pushed before the speakers they concern were scored). Scripts, lists and result files: [`scripts/ikhfa/`](../scripts/ikhfa/README.md).

## Answer

1. **Yes, the difference is in the sound.** On speakers that no system had seen, a held clear noon is told from a hidden noon with AUC 0.83 (95% interval 0.67 to 0.95) from acoustic measures and 0.94 (0.85 to 1.00) from layer 4 of the muaalem encoder. The model's own output shows much less of it: 0.78 (0.62 to 0.92).
2. **No, the module cannot flag it.** At the safety margin fixed beforehand the score finds 0 of the 15 held clear noons of the sealed speakers. The module is unchanged for the held clear noon.
3. **The short clear noon is now a flag.** The model's plain-noon share, with a limit set from certified readings only, turned 8 of 8 "unsure" short clear noons of the sealed speakers into flags, with no flag on 22 certified readings. On the 30 reserve readings that could be cut, the module with the rule raised no flag of any kind. The rule is in the module for this word, in teacher mode. On all of QDAT it raises the ikhfa errors that are flagged from 221 to 393 of 696. It also flags 2 of the 804 clips that QDAT calls correct (section 7).
4. **About 3% of the errors still missed look like correct readings** (interval 0 to 14%). The others are clear noons in the sound, most of them held. What the sound does not support is QDAT's own line through the held clear noon: it calls it wrong for about half of the speakers who read it and correct for the rest, and no score tells the two halves apart (AUC 0.60, interval 0.38 to 0.82).
5. **Closing the gap needs learner clips labelled by kind, and the model trained on them.** A classifier on the frozen model reaches AUC 0.92 with 5 labelled people on each side and 0.94 with all we have. More people, or all 897 clips of the same learners, add almost nothing.
6. **Teachers:** the blind set is built (199 clips). No teacher has labelled it, so there is no kappa to report.

## What is measured and what is inferred

- **Kinds** (hidden noon, short clear noon, held clear noon) are one annotator's judgement of one clip per learner (qdat_bench). A learner's other clips carry that kind by assumption.
- **QDAT's label** (correct or wrong) is per clip, from QDAT's own annotators.
- **Certified readings** are published recitations, taken as correct.
- **Claude cannot hear audio.** "Marked by hand" means marked on spectrograms. Everything said about the sound here is a measurement or a classifier's score.
- **Sealed** means: drawn by seed before anything else, not looked at in any form until the systems and limits were frozen in a pushed commit, then scored once.

## 1. The published result, reproduced

The muaalem authors report their model's ikhfa result on the 159 qdat_bench clips. Their model (`obadx/muaalem-model-v3_2`) and their scoring rule (a run of three or more ں is a complete ikhfa, a shorter run is partial, none is a clear noon) give the same numbers here:

| | Published (table 15) | Reproduced |
|---|---|---|
| Clear noon: recall, precision | 0.4681, 1.0 | 0.4681, 1.0 |
| Complete ikhfa: recall, precision | 0.9844, 0.5676 | 0.9844, 0.5676 |
| Macro F1 | 0.4526 | 0.4526 |
| Accuracy | 0.6730 | 0.6730 |

The model finds under half of the clear noons. By kind: it finds 44 of the 48 short clear noons and none of the 46 held ones. It writes all 46 as a complete hidden noon.

## 2. Recordings, and a fault found in QDAT

- QDAT: 1,505 clips under 161 speaker ids. qdat_bench gives the kind for 159 speakers: 65 hidden, 48 short clear, 46 held clear.
- Certified readings of 5:109: 40 EveryAyah reciters and 28 mp3quran.net reciters (one EveryAyah file is missing on the site, and two mp3quran readings could not be cut in test 2).
- Sealed third: 15 held-clear, 22 hidden and 16 short-clear learners, and 22 certified readings. The rest is "development".

**QDAT lists some people twice.** 210 of the 1,505 clips are byte-for-byte copies of another clip, and 8 people appear under 2 or 3 speaker ids (s6 = s8, s39 = s46, s65 = s66 = s95, s74 = s140, s78 = s80, s91 = s102, s96 = s142, s111 = s117). So QDAT holds 1,397 different recordings of 152 people. Two of those people sat on both sides of the sealed line. They were dropped from development before anything was frozen, and from then on a person's ids were kept together in every fold and every bootstrap draw. Seven identical recordings carry opposite QDAT ikhfa labels, correct under one id and wrong under the other. Earlier speaker splits of QDAT in this project did not know about this. The list is `scripts/ikhfa/persons.json`.

The model could not follow 5 of the 1,397 recordings. They are left out.

## 3. What the spectrograms show

60 clips of development speakers were marked by hand with the kinds hidden: 20 held clear, 20 hidden, 20 certified. For each, the start of the vowel, the start and end of the nasal and the end of the ta were marked, and three things were noted (`scripts/ikhfa/marks/marks.csv`):

| Seen on the sheet | Held clear | Hidden | Certified |
|---|---|---|---|
| The vowel's formants stop at once where the nasal starts | 16 of 20 | 6 of 20 | 0 of 20 |
| The nasal looks like the same reader's doubled noon in «إِنَّكَ» | 16 of 20 | 5 of 20 | 2 of 20 |
| Nothing between 1 and 2 kHz during the nasal | 12 of 20 | 1 of 20 | 1 of 20 |
| A strong band between 1 and 2 kHz through the nasal | 2 of 20 | 13 of 20 | 15 of 20 |
| Marked nasal, median | 0.63 s | 0.79 s | 0.66 s |

![Three readings of the word](img/held-noon/examples.png)

*Top: a held clear noon. The vowel ends abruptly and the nasal is a low murmur, like the doubled noon just before it (blue). Middle and bottom: a learner's hidden noon and a certified reading. The vowel's second formant runs on through the nasal as a band between 1 and 2 kHz. Orange lines are the hand marks.*

In words: in a held clear noon the mouth closes at the noon's place, so the vowel is cut off and what follows is the plain nasal murmur the reader also makes for a doubled noon. In a hidden noon the mouth stays open towards the ta, so vowel-like resonances continue, weakened, through the nasal. A quarter of the learners' hidden noons do not show this clearly, and so the two kinds overlap.

The module's own boundaries were used for everything else. Against the 60 marks they are close enough: the nasal's start is off by 36 ms on average (median 0), its end by 23 ms.

## 4. Measures, and whether the difference is in the signal

**Measures in Parselmouth**, one at a time, on the annotated development clips (30 held clear, 42 hidden). The last column says how well the measure alone separates the two kinds: 0.5 is not at all, 1 is completely. All 49 measures are in `scripts/ikhfa/results/development/single_measures.csv`.

| Family | Measure | Held clear, hidden (medians) | AUC, held against hidden |
|---|---|---|---|
| How abruptly the vowel gives way | largest spectral change at the boundary | 5.8, 3.8 dB | 0.77 (0.64 to 0.88) |
| | drop of the band above 1 kHz | 10.1, 6.0 dB | 0.74 (0.61 to 0.85) |
| Anti-resonance and murmur | murmur index (low band against the rest) | -0.19, -1.04 | 0.77 (0.63 to 0.88) |
| | level at 1.5 to 3 kHz against the murmur | -27.7, -21.5 dB | 0.70 (0.56 to 0.83) |
| Likeness to the reader's own doubled noon | distance between the two cepstra | 4.2, 6.4 | 0.75 (0.63 to 0.86) |
| | distance between the two spectra | 4.4, 6.4 dB | 0.74 (0.62 to 0.85) |
| First formant in the nasal | | 351, 429 Hz | 0.72 (0.58 to 0.84) |
| Length of the nasal | | 0.62, 0.76 s | 0.70 (0.55 to 0.82) |
| Formant movement into the nasal and into the ta | F2 slope into the nasal, into the ta | | 0.55 (0.42 to 0.68), 0.55 (0.41 to 0.69) |
| How early nasality starts | A1-P0 at four points of the vowel, and where it turns | | 0.54 to 0.58, none different from 0.5 |

Abruptness, the murmur and the likeness to the reader's own noon carry the difference. The formant slopes and the onset of nasality in the vowel do not. The held clear noons are also a little shorter than the learners' hidden noons, and as long as the certified ones (0.64 s).

**Classifiers.** Always the same simple one (logistic regression), with each person's clips kept together. Chosen on development speakers by cross-validation, then frozen (`scripts/ikhfa/frozen.json`):

| System | Development, cross-validated | Sealed speakers, scored once | Sealed, certified readings added to the hidden side | Sealed, every clip of each speaker |
|---|---|---|---|---|
| A: 19 acoustic measures (abruptness, likeness to own noon, anti-resonance) | 0.82 (0.71 to 0.91) | **0.83 (0.67 to 0.95)** | 0.77 (0.62 to 0.91) | 0.86 (0.77 to 0.93) |
| B: muaalem layer 4 and WavLM layer 12 | 0.95 (0.90 to 0.99) | **0.93 (0.84 to 1.00)** | 0.95 (0.89 to 1.00) | 0.89 (0.79 to 0.96) |
| M: muaalem layer 4 alone (the system for the module test) | 0.94 (0.88 to 0.98) | **0.94 (0.85 to 1.00)** | 0.97 (0.93 to 1.00) | 0.89 (0.80 to 0.97) |
| The model's own output (plain-noon share), nothing fitted | 0.82 (0.71 to 0.91) | 0.78 (0.62 to 0.92) | | |

Every interval's lower end is above 0.5, so by the rule set beforehand the difference is in the signal (test T1). The sealed numbers repeat the development numbers.

Other things seen on development speakers:
- The encoder's early and middle layers carry it best (layers 4 to 16: 0.89 to 0.94 on the annotated clips). The end of the model loses it: layer 24 gives 0.78 to 0.82, the model's last output 0.78, and its plain-noon share 0.82 (0.71 to 0.91).
- Fitting on every clip of the development speakers (943) instead of the 150 annotated ones did not help (0.93 against 0.94).
- A speaker's habit is steady. The average score of a speaker's other clips predicts the kind of the annotated clip almost as well as that clip's own score (0.93 against 0.94), and 77 to 85% of the score's spread is between speakers.
- The result is not a matter of gender. The kinds have a similar mix (held clear 80 to 87% women, hidden 71 to 77%), and among the sealed women alone the AUCs are 0.85, 0.95 and 0.96 (looked at after the test).

## 5. Can the module flag a held clear noon? (test T2: no)

One score (M) and one limit, both frozen. The limit follows the module's existing margin rule: above the highest cross-validated score of any development certified reading and of any development learner clip that both annotations call correct, by 1.5 spreads. That put it at 2.61.

![Scores on the sealed speakers](img/held-noon/scores.png)

| On the sealed speakers, at the limit | |
|---|---|
| Certified readings flagged | 0 of 22 |
| Learner clips that both annotations call correct, flagged | 0 of 21 |
| Held clear noons found | **0 of 15** (needed: at least 3) |

The test fails, so the module does not report the held clear noon. The highest held clear noon scores 2.29. The picture shows why: held clear noons score higher than hidden ones, but learners' correct clips reach 1.95, and no held clear noon clears the safety margin above them.

**The whole curve.** For every limit, what it would find and what it would flag (`scripts/ikhfa/results/curve_held_clear.csv` and `curve_missed_errors.csv`). The first table is on the annotated clips. The second takes QDAT's label as the error, on every clip of the sealed speakers: the 60 errors the module says nothing about, against the clips QDAT calls correct.

| Limit on the score | Held clear noons found (15) | Certified above (22) | Hidden learners above (22) | of them correct by both annotations (21) |
|---|---|---|---|---|
| 2.61 (set beforehand) | 0 | 0 | 0 | 0 |
| 1.12 | 11 | 0 | 1 | 0 |
| 1.11 (note level 97.5) | 11 | 0 | 2 | 1 |
| 0.58 (note level 90) | 14 | 0 | 6 | 5 |
| -0.13 (lowest with no certified reading above) | 15 | 0 | 12 | 11 |

| Limit on the score | Missed errors found (60) | Certified above (22) | Correct clips of hidden speakers above (188) | Correct clips of held-clear speakers above (75) |
|---|---|---|---|---|
| 2.61 (set beforehand) | 0 | 0 | 0 | 0 |
| 1.95 (lowest with no correct clip of a hidden speaker above) | 9 | 0 | 0 | 1 |
| 1.11 (note level 97.5) | 45 | 0 | 19 | 46 |
| 0.58 (note level 90) | 55 | 0 | 50 | 67 |
| -0.13 | 59 | 0 | 92 | 74 |

![Errors found against correct readings flagged](img/held-noon/curve.png)

Read against certified readings alone the curve looks perfect: every held clear noon scores above every certified reading. That is partly because M was fitted with certified readings on the hidden side, so some of what it learnt may be the recording and not the noon. The honest test is against learners' own correct readings, and there the trade is poor. A limit that finds three quarters of the missed errors would also mark a tenth of the hidden speakers' correct clips.

"Note level 97.5" is the score that 2.5% of the correct development readings exceed. A note at that level ("this may be a clear noon, held") was not part of the test and is not in the module. It would reach 45 of the 60 missed errors, 19 of 188 correct clips of hidden speakers, and no certified reading.

## 6. The short clear noon: plain-noon share (test T3: passes)

The share is P(ن) / (P(ن) + P(ں)) from the model's output, summed over the frames of the nasal. The limit comes from the 46 development certified readings only, by the margin rule on the logit of the share: **0.0296**. The highest of the 46 is 0.0011.

This share was tried before with one limit for every ikhfa, and switched off: on unseen reciters it flagged correct readings of other words, mostly noon before shin, until the limit was 0.1 ([`VALIDATION.md`](VALIDATION.md), "Ikhfa follow-up"). The difference now is the scope. The limit belongs to one word and is set from certified readings of that word.

Scored through the module's own code, sealed speakers:

| | Before | With the rule |
|---|---|---|
| Short clear noons (16): flag / unsure | 8 / 8 | **16 / 0** |
| Held clear noons (15): flag / unsure / nothing | 0 / 4 / 11 | 0 / 4 / 11 |
| Hidden noons (22): nothing | 22 | 22 |
| Certified readings (22), teacher and learner mode: flags of any kind | 0 | 0 |

All three conditions set beforehand hold: no certified reading flagged, no learner clip that both annotations call correct flagged, and at least half of the "unsure" short clear noons turned into flags (8 of 8). On development speakers it was 12 of 13.

Shares on readings the limit was not set on: certified 0.011 at most (Yasser Ad-Dussary; the next is 0.0002), hidden noons 0.00004 at most, held clear noons 0.0003 at most, short clear noons 0.44 at least. The curve over all limits is `curve_short_clear.csv`: any limit between 0.011 and 0.44 gives the same result on the sealed speakers.

**Reserve reciters.** Opened once, for this rule only, after the sealed result was pushed. Of the 35, 30 readings of 5:109 could be cut at pauses of -15 dB or deeper. Five could not and are left out (adel-rayyan, abdullah-khalaf, abdullah-buaijan, idrees-abkar, shirzad-taher). On the 30, the module with the rule raises **no flag of any kind, in teacher or in learner mode**. The word was found in all 30. The highest share is 0.0002.

**In the module.** `phonemes.IKHFA_PLAIN_NOON_AT = {(5, 109, 12): 0.0296}` and `Assessor._plain_noon`: in teacher mode, where the share at a listed word is above its limit, an "unsure" note about that ikhfa becomes the flag, and where nothing was listed a finding is added. Nothing else changes, and no other word has a limit. `PhonemeDetector(ikhfa_at={})` switches it off. Six new tests, 116 pass. The package gives the same report as the tested rule on all 1,500 judged QDAT clips and on 98 certified readings in both modes.

## 7. What the rule does on all of QDAT (looked at after the test)

All 1,505 clips in teacher mode. 1,500 get a verdict, and the model cannot follow 5. QDAT's own label is the error. The 5 are all errors by that label and are not in the table: with them the errors number 701, and the flagged shares are 32% and 56% all the same. Intervals over people. (`scripts/ikhfa/effect.py`, `results/qdat_effect.json`)

| | Before | With the rule |
|---|---|---|
| Ikhfa errors flagged, all speakers | 221 of 696, 32% (25 to 40) | **393 of 696, 56%** (46 to 67) |
| Ikhfa errors flagged, sealed speakers only | 80 of 227, 35% (22 to 48) | 148 of 227, 65% (47 to 81) |
| Errors flagged or "unsure", all speakers | 475 of 696, 68% | 476 of 696, 68% |
| Clips QDAT calls correct that are flagged | 0 of 804 | **2 of 804** |

Counting each different recording once (QDAT stores 102 recordings two or three times) gives the same picture: 216 of 652 errors flagged before, 378 with the rule (58%), and 2 of 740 correct clips.

The rule moves 174 clips to a flag, 173 of them from "unsure". 172 are errors by QDAT's label. By the kind of speaker, the errors now stand at:

| Errors of speakers heard with | Errors | Flagged | Unsure | Nothing said |
|---|---|---|---|---|
| a short clear noon | 428 | 373 | 25 | 30 |
| a held clear noon | 225 | 19 | 55 | 151 |
| a hidden noon | 43 | 1 | 3 | 39 |

**The two flagged clips that QDAT calls correct.** Both come from speakers whose annotated clip was heard as a hidden noon. The second annotator did not hear these two clips.
- `88f86de6` (s132, take 9): the nasal lasts about 0.35 s, which both length detectors already called too short ("unsure"). Over the nasal the model writes mostly a meem, a little plain noon, and almost no hidden noon. Share 0.82.
- `9eac4ab2` (s100, take 10, a sealed speaker): the nasal lasts about 0.83 s. Over it the model writes a long vowel sign and a plain noon, and almost no hidden noon. The spectrogram shows a burst of noise inside the nasal. Share 0.96.

Summed over the nasal, the model's output holds 0.06 and 0.04 of one hidden-noon symbol in these two clips. In each of the other 802 clips that QDAT calls correct it holds at least 2.0, and the highest share among them is 0.004. So these two are not near the limit, and no other limit would keep the short clear noons and let these go. I cannot hear them and cannot say whether QDAT's label or the flag is right: a teacher should listen to both. The test set beforehand looked only at the annotated clips, so these two were outside it. Until they are heard, the README no longer says "no false flag" for ikhfa on QDAT.

## 8. The errors still missed

On the sealed speakers the module says nothing about 60 QDAT ikhfa errors: 43 by speakers heard with a held clear noon (7 people), 10 by speakers heard as hidden (3 people), 7 by speakers heard with a short clear noon (2 people).

**What share has nothing in the sound to support it?** The measure set beforehand: twice the share of these clips that score below the median of the readings nobody calls wrong. If a set of clips sounded like correct readings, half would fall below that median.

| Missed errors of | Clips | Look like correct readings |
|---|---|---|
| held-clear speakers | 43 | 0% (0 to 0) |
| hidden speakers | 10 | 20% (0 to 100) |
| short-clear speakers | 7 | 0% (0 to 0) |
| all | 60 | **3% (0 to 14)** |

With learners' correct clips alone as the reference (looked at after the test) the answer is the same, 3%, with an upper end of 16 to 24%. The count rests on the score: with the weaker acoustic score A it comes to 23% (3 to 52) against the reference set beforehand, and 3% (0 to 34) against learners' correct clips. So nearly all of the missed errors differ from a correct hidden noon in the sound. Even those of the "hidden" speakers mostly score high: 7 of the 10 are above note level 90. A speaker's kind comes from one clip, and these may be takes in which the same speaker read a clear noon.

**What the sound does not support is QDAT's verdict on the held clear noon.** QDAT's label follows the speaker, not the take: of the 29 development people heard with a held clear noon it marks 14 wrong in every clip, 13 correct in every clip and 2 mixed. Of the sealed held-clear speakers' clips it calls 65 wrong and 75 correct. The score M ranks the wrong ones above the correct ones with AUC 0.60 (0.38 to 0.82). A classifier fitted for exactly this question on the development speakers gives 0.60 (0.37 to 0.82) on the sealed speakers and 0.65 (0.47 to 0.80) in cross-validation. Every interval includes 0.5. As far as these measures go, the clips QDAT marks wrong and the clips it marks correct are the same reading. A detector good enough to flag the first group would flag the second too.

So the gap has two parts. The sound of a held clear noon is real and measurable, but not far enough from a hidden noon for a flag with no false flag. And whether it is an error at all is not settled between QDAT's own annotators, which is the question put to the teachers.

## 9. Does closing the gap need the model retrained?

What was measured:
- A classifier on the frozen model's layer 4 gives AUC 0.92 when fitted on 5 people of each kind, 0.93 on 10 to 20, and 0.94 on all 29 and 40.
- All 897 clips of the same learners, with each speaker's kind assumed, give no gain.
- Two encoders together (muaalem and WavLM) gave no gain over one on the sealed speakers (0.93 against 0.94).
- The information is strongest in the early and middle layers of the model and weakest at its output. The model was trained on expert reciters with targets written from the text by rule, so it has never been shown a held clear noon labelled as one.

A flag with no false flag needs the held clear noons to lie beyond every correct reading by a margin. At AUC 0.94 they do not, and more data of the kind we hold does not move that number. So yes: what is missing is not a better classifier on top, it is training. The model itself would have to learn to write ن for a held clear noon, from learner clips labelled by kind. qdat_bench is such a labelling, but it is 159 clips by one annotator. That retraining would then give the margin is an expectation. Nothing here measures it.

## 10. The blind set for two teachers

`anta-blind-set_FOR_TEACHERS.zip` in the project files (`tajweed-assessor/human-kits/`), built by `scripts/ikhfa/kit.py`:
- 199 clips of about 6 seconds, 18 minutes of audio: the 159 annotated QDAT clips, 20 certified readings, and 20 learner clips a second time under new names. Random order, random names.
- Two general questions first: is a clear noon held with ghunnah as long as an ikhfa an error, and if so, jali or khafi.
- For each clip: the kind (hidden noon, clear noon short, clear noon held with ghunnah, something else) and a verdict (correct, lahn khafi, lahn jali, cannot judge).
- The page works offline, in English and Arabic, and saves `labels_<name>.csv`. It was exercised in a browser.
- `scripts/ikhfa/kit_kappa.py` then prints kappa between the two teachers, each teacher against QDAT's label and against qdat_bench, and each teacher against themselves on the repeats. **It has only been run on made-up labels. No teacher has labelled the set, so no kappa is reported.**

### Part 2: other words and other readers (added 17 December, after the study)

The study stayed on one word. A second part of the blind set asks the same two things about every noon sakinah or tanween before a ta that the model could place in two open sets of learner recordings. It changes nothing in the module and is not a test: the plain-noon limit of section 6 stays valid for «أَنتَ» in 5:109 only. Built by `scripts/ikhfa/sites.py`, `riwayah.py` and `kit2.py`; the zips are in the project files (`tajweed-assessor/human-kits/`).

- **RecordQuran** (`Alimalas/recordquran-dataset` on Hugging Face, CC BY 4.0): 930 recordings of ayat with a noon before ta, by 36 volunteers. The module followed 901 of them and placed 1,116 noons before ta, by 31 readers in 701 ayat. 24 recordings could not be followed: 23 are fragments of long ayat and are left out, 1 is long enough to hold its ayah and is given whole, which makes 1,117 places by 32 readers. 5 recordings are longer than 75 seconds and were not read. Three readers hold 730 of the 1,117 places, so there are two sets: `noon-ta-blind-set_FOR_TEACHERS.zip` has at most 20 places from each of the 32 readers (300 places, and 20 of them a second time), and `noon-ta-blind-set-more_FOR_TEACHERS.zip` has the other 817, from the 10 readers who recorded most.
- **RetaSy** (`RetaSy/quranic_audio_dataset`, learners who are not Arabic speakers; the dataset states no licence): 87 recordings of «وَلَآ أَنتُمْ عَـٰبِدُونَ مَآ أَعْبُدُ» (109:3), 63 from 32 readers with an id and 24 with no reader id. The module followed 54. Of the 33 it lost, 26 last at least as long as the shortest followed reading and are given whole, so that the set is not only the readings the model copes with; 7 are too short to hold the ayah. 90 clips, 10 of them repeats, in `noon-ta-retasy-blind-set_HOLD_no-licence.zip`. They are not to be sent to anyone until the authors allow it.
- **Riwayah.** RecordQuran does not say what its readers read. `riwayah.py` counts, in the script the model heard, how many of the hamzas that Warsh drops by naql a reader keeps, against the hamzas both readings keep. Of the 8 readers tagged Morocco, 4 keep under half of the first and nearly all of the second (they hold 689 of the 1,117 places), 1 keeps them, 1 is unclear and 2 have too few such places to say; the Egyptian readers with enough places keep them, one is unclear. Nobody has listened. The page has a tick for "the reader reads another riwayah". The teachers are told that the ikhfa before ta is the same in every riwayah: that is taken from the tajweed books and has not been confirmed by a teacher.
- **What the module says at these places** is in the private key only: it flags 335 of the 1,116 RecordQuran places as a short clear noon, is unsure at 439 and says nothing at 342; at the 54 RetaSy places 10, 37 and 7. These are counts before any label. Whether the flags are right is what the labels are for.
- **Checked:** every clip a page names is in its zip, at 16 kHz mono. Each page was opened from its unzipped folder in a browser: a clip loads, labels are kept after a reload and the file saves with one line per clip. 60 RecordQuran clips and the 54 placed RetaSy clips were read again by the model on the cut audio alone, counting neither lengths nor the kind of noon: the marked words were heard letter for letter in 44 and 40 of them, with a small difference in 16 and 7, and with a larger one in 7 RetaSy clips, where the model does not hear the word as written. Nobody has listened to a clip.
- `scripts/ikhfa/kit2_score.py` reads the returned files: kappa between the two teachers and each teacher against themselves on the repeats, with intervals over readers; what each teacher heard where the module flagged, was unsure, said nothing or lost the recording; and how well the plain-noon share separates the clear noons a teacher heard from the hidden ones. **It has only been run on made-up labels.**
- **Pre-labels (17 December, later the same day).** The model now sorts the clips before a teacher listens: [`PRELABELS.md`](PRELABELS.md), rules in [`PRELABEL_PROTOCOL.md`](PRELABEL_PROTOCOL.md). The second RecordQuran set is split by them: the teachers hear 403 of its 817 clips (every place the model is unsure of, and a fifth of the rest as an unmarked check), and 414 are held back in `noon-ta-blind-set-more-rest_HOLD.zip`. The first sets are unchanged in what they hold. The pages now say that a nasal is heard in all three kinds and that the kinds differ in the tongue's contact, and they can load a saved label file again.

### Part 3: a sealed test set from app users' recordings (added 23 December)

Parts 1 and 2 come from few people: QDAT's 152 speakers read one word, and a few readers hold most of part 2. A system retuned on their labels may only have learnt their voices. Part 3 is the test for that. It is built now and kept sealed until such a system exists. Its rules were pushed before any of its audio was downloaded: [`BLIND_SET_PART3_PROTOCOL.md`](BLIND_SET_PART3_PROTOCOL.md) (commit `df31083`). Nothing in the module changes. Built by `scripts/ikhfa/part3_select.py`, `part3_fetch.py`, `sites.py` in placement mode, `voices.py` and `kit3.py`.

- **Source.** `greentechapps/user_recited_verses_full` on Hugging Face (CC BY 4.0): 8,950 recordings of whole verses by users of a Quran app, which its publisher cleaned from the old public Tarteel collection. The publisher kept only recordings that two speech recognisers could transcribe, so the weakest readings are not in it. Nothing says who reads.
- **Every place is a task.** 985 recordings (3.2 hours, 549 verses) are of verses with a noon sakinah or tanween before a ta: 1,132 places. No two recordings hold the same audio. The model only decides how a clip is cut. It followed all 985 recordings and located the nasal at 1,127 places: those clips run from 3 seconds before it to 2 seconds after it. At 5 places the clip is the whole recording: at 4 the place is the first two words of the recording and was not located, and at 1 the model found a stop between the two words. The page has a fifth answer for that, "The reader stops between the two words".
- **Nothing that judges a noon was computed.** The module's `judge` step was not run on these recordings. No flag, no plain-noon share, no score, no heard script and no pre-label exists for this set, and the key holds none. Part 2 had a description of what the module says at its places. This part has none, on purpose: the current system is scored here once, as the baseline, at the moment a retuned system is.
- **The set.** 1,172 clips: the 1,132 places and 40 of them a second time, 1.6 hours of audio, on four pages that are each complete on their own (`noon-ta-part3-set1…4_HOLD_until-approved.zip` in the project files). No zip goes to anyone before the owner of the project says so.
- **Voices.** The number of people is estimated from the voices (`voices.py`): one speaker embedding per recording, average-linkage clustering, and one threshold set on readers whose id is known (QDAT, RecordQuran, RetaSy) and checked on readers it was not set on. The first model named in the rules failed that check (agreement 0.64 and 0.59 against a line of 0.8). One more model was named in an amendment before it was run, and it passed (0.82 and 0.83, with 12% and 7% too many groups). A second try makes the check easier to pass than it reads. By dataset the agreement is 0.99 on QDAT, 0.96 on RetaSy and 0.39 on RecordQuran, the set most like this one.
- **What the estimate says.** 285 voice groups among the 985 recordings (256 at the looser of the two thresholds of the check). They are very uneven: one group holds 236 recordings and 284 of the 1,132 places, the next 76 and 38 recordings, 12 groups hold half of the recordings, and 173 recordings stand alone. The count is more likely too high than too low: on readers it was not set on, the method found 7% and 12% too many groups, and on RecordQuran 47 groups for 36 reader ids.
- **Is the largest group one voice?** The rules did not foresee a group of that size, so this was looked at after the groups were made (amendment A2, `voices_look.py`, `results/part3_voices.json`). Its recordings lie as close together as those of one known reader (median distance 0.26 against 0.25). Its pitch is as steady from one recording to the next: the middle half of its recordings lies within 2.5 semitones, against 0.4 to 4.3 for each of eight reader ids of RecordQuran and 5.1 to 6.8 for random draws of 236 recordings. All 236 have the same stored format. So it is probably one person, who reads a quarter of the set. Nobody has listened.
- **Pages.** By the rule, all clips of a voice group are on one page. The pages have 263, 341, 267 and 261 places. The second holds the large group: 284 of its 341 places are that one voice, and it has 12 voice groups where the others have 108, 50 and 115. So three pages carry nearly all the voices (791 places, 273 groups), and a score on this set has to be taken over voice groups, not over places.
- **A side result for part 2.** In the check on RecordQuran, 45 of the 48 sampled recordings of six reader ids fall into one voice group that holds no recording of any other id, and four pairs of ids share a group each (`results/voices_recordquran_ids.json`). The six ids carry the same tags and hold 875 of the 1,117 places of part 2: 120 of the 300 of its first set and 755 of the 817 of its second. If they are one person, part 2 has far fewer voices than its 32 reader ids, and intervals over readers there are too narrow. This is inferred from voice prints. Nobody has listened, and QDAT has the same fault (section 2).
- **Checked.** A separate recount from the list, the placement files and the audio agrees with the key on every task (each place once, cut or whole and why, clips equal to audio cut again, repeats, names without a gap, no voice group on two pages). Each zip holds exactly its page's clips and no key. A second build from the committed code gives the same bytes for every file and zip. Each page was opened from its unzipped folder in a browser: clips load, the five answers are offered, answers are kept after a reload and after the browser is closed, and a saved file loads again. 100 cut clips were read again by the model on the cut audio alone, with the two noon letters counted as one and only counts printed: the marked words were heard letter for letter in 85, with at most a fifth of the letters different in 14, and with more than that in 1.
- `scripts/ikhfa/kit3_score.py` reads the returned files: each teacher against themselves on the repeats and the two teachers against each other, with intervals over voice groups. It reads nothing a system said. **It has only been run on made-up labels**, where every figure equals a separate recount.
- **The seal** is section 10 of the rules. The labels are for testing only. A system is scored on this set once, after it and the lines it has to meet are frozen in a pushed commit. It must not have learnt from the old Tarteel data or the publisher's sister sets. Every opening is logged in the rules' table, which is empty.
- **A record of listening (added later on 23 December, amendment A3).** Before any zip went to anyone, the four pages were given the record that the second teacher's copy of the earlier sets has (below): for every clip, how often it was started and how many seconds of it were played, saved as two more columns of the label file and said to the teacher on the page and in the instructions. `reissue.py add-listening` writes each zip again with only the page and the two instruction files changed: every clip and every other file is identical, and in the page the clips, their order, the words shown and the answers offered are the same. The record is no label and no part of a score, and the rules say that no label is left out because of it unless a rule for that is written before a system is scored.

### A second copy of the labelled sets, for the second teacher (added 23 December)

Kappa needs two teachers on the same places. It does not need them to meet those places under the same names or in the same order, and it is better if they do not. The first teacher worked through the four labelled sets in this order: all rules (361 clips), the second set of the noon before ta (403), its first set (320), and «أَنتَ» (199) last. The second teacher gets a second copy, made by `scripts/ikhfa/reissue.py` from the very zips the first teacher received.

- **The order is turned round.** «أَنتَ» is set 1, the two sets of the noon before ta are sets 2 and 3, and all rules is set 4. Each set is then judged once early and once late in a teacher's work, and «أَنتَ», the set this study rests on, is heard with fresh ears. The pages and the instructions carry the set number and ask for the sets to be done in order.
- **The places are the same.** Every first-time clip of the first copy is in the second copy once: 179, 300, 403 and 334 clips, 1,216 in all. The audio is copied byte for byte. The words shown, the question, the answers offered and the behaviour of the pages are unchanged.
- **The rest is new.** Every clip has a new name (p, q, r and s with a number, by set). The clips of each page are in a new random order: the rank correlation between a clip's place in the two copies is between -0.06 and 0.05 in every set. The repeats are other clips: as many as before (20, 20, none and 27), drawn by the rule of the first copy from clips that were not repeated in it, in «أَنتَ» again 7 held clear, 7 hidden and 6 short clear noons by the second annotation. The two hearings of a repeated clip are at least 10 clips apart. In the first copy, where no distance was asked for, the closest pairs were 8, 21 and 10 clips apart. Each page has its own storage key and saves `set1_labels_<name>.csv` to `set4_labels_<name>.csv`: the first copy saved `labels_<name>.csv` for two different sets.
- **Scoring is unchanged.** `reissue.py translate` turns a returned file back into the first copy's names with a private map. The keys it writes are the first copy's keys plus the second copy's repeats. With them `kit_kappa.py`, `kit2_score.py` and `tajweed kappa` score both teachers as they are, and "own repeats" is each teacher on their own repeats.
- **Checked.** A separate comparison with the first copy's zips and keys finds every clip once, with identical audio and identical words, no name of the first copy in anything the teacher gets, and no key or map in a zip. A second build gives the same files. An echo of the first teacher's answers, written under the new names, comes back from translation and scoring with kappa 1.00 against her on every first-time clip of all four sets, and her own figures are the same with the old keys and the new. On made-up answers 11 lines of the three scorers equal a recount in the new names by other code. In a browser all 1,283 clips load, answers are kept over a reload and after the browser is closed, the saved file loads again, and a label file of the first copy changes no answer.
- **A record of listening, switched on later the same day.** The project owner chose to have the second teacher's pages record how each clip was played, and to tell the teacher. `reissue.py build --listen` makes the same sets (the same clips, names, order, repeats, map and keys) with pages that count, for every clip, how often it was started and how many seconds of it were played. The two numbers are saved as two more columns of the label file. Each page says so, and so does the last line of both instruction files. The page sends nothing anywhere: the record travels only in the file the teacher returns. The zips in the project files were replaced by this build.
  - In a browser a clip played once to its end is recorded with one start and its exact length on all four pages (5.75 of 5.75 s, 5.41 of 5.41, 5.57 of 5.57, 1.72 of 1.72), played twice with twice its length, and about one second of playing as 0.9 s. On the three pages where a clip starts only when the teacher starts it, a clip answered without being played has no record. The record is kept over a reload, comes back from a saved file, and is not lowered by an older file. `translate` carries the two columns along and the three scorers print the same with and without them.
  - `reissue.py add-listening` adds the same record to a set that was not made by this tool (used for part 3, above): the page and the two instruction files change and every other file is copied byte for byte.
  - `reissue.py listening` reads the record of a returned file beside the lengths of the clips: how many clips were never started, how many were played for less than half or less than the whole of their length, the seconds played against the length of all clips, and the same by quarter of the page. On a file made in the browser, and on made-up records that fill every class, its counts equal a recount by other code in all four sets.
  - What the record cannot show. It counts what was played in the page, so a clip played in another player leaves none, and the instructions of the all-rules set allow that way of working. On the all-rules page "Next" starts the next clip by itself, so every clip opened there has one start. A short record can be a sound judgement: in the two sets of the noon before ta the place judged comes about three seconds into a clip. And it says nothing about how well anyone listened.
- **What this cannot separate.** With two teachers and two orders, a difference between the teachers on one set may come from the teacher or from when in the work the set was done. The second teacher also knows that the page records what is played, and the first teacher's pages kept no such record, so a difference in care between the two can come from that as well. The repeats inside each set, and the 20 clips of «أَنتَ» that each teacher judged earlier in the paid listening test, are the checks of a teacher against themselves.

## 11. Limits

- One word in one ayah. The share limit holds for «أَنتَ» in 5:109 and nowhere else.
- The kinds come from one annotator and one clip per speaker. Nothing was listened to.
- The sealed set is small: 15 held clear noons, 22 certified readings. No flag in 52 unseen certified readings (22 sealed, 30 reserve) leaves a 95% upper bound of 6% of readings. The margin is the better comfort: the highest unseen share is 0.011 against a limit of 0.0296 and short clear noons at 0.44 and above.
- Five reserve readings and two sealed certified readings could not be had or cut.
- The rule flags 2 of 804 clips that QDAT calls correct. Whether they are false flags is open.
- Two things were added to the plan while development work was under way (the count over QDAT's own errors, and the check of QDAT's label among held clear noons). Both were pushed before the systems were frozen, and neither had a pass rule.
- Sections 7 and parts of 4 and 8 were looked at after the test. They are marked, and no rule or limit depends on them.

## Reproduce

See [`scripts/ikhfa/README.md`](../scripts/ikhfa/README.md) for the order of a run. The result files are in `scripts/ikhfa/results/`:

| File | Holds |
|---|---|
| `sealed.json` | every number of sections 4, 5, 6 and 8 that was set beforehand |
| `curve_held_clear.csv`, `curve_missed_errors.csv`, `curve_short_clear.csv` | the curves, one line per limit |
| `sealed_scores.csv`, `sealed_scores_all_clips.csv` | the score and the share of every sealed clip |
| `module_sealed.json`, `module_development.json`, `module_run_*.csv` | the module's report without and with the rule, per recording |
| `reserve_clips.json`, `module_run_reserve.csv` | the reserve reciters: how each was cut, and the module's report |
| `qdat_effect.json`, `module_run_qdat_all.csv`, `module_run_all_certified.csv`, `share_detail_qdat.csv` | section 7 |
| `posthoc.json` | what was looked at after the test (sections 4 and 8) |
| `part3_counts.json` | part 3: recordings, places, clips cut and whole, the four pages |
| `voices_check_wavlm-base-plus-sv.json`, `../voices_frozen.json` | part 3: the check of the two speaker models on readers with ids, and the frozen threshold |
| `part3_voices.json`, `voices_recordquran_ids.json` | part 3: the voice groups against known readers, and the reader ids of RecordQuran that share a voice group |
| `reissue_teacher2_counts.json` | the second teacher's copy of the labelled sets, as built with the record of listening: order, seed, clips and repeats by set, checksums of the zips that went in and came out |
| `development/` | cross-validation on the development speakers, the layer sweep, the single measures |
