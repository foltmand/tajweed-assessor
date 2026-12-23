# The ghunnah of the doubled noon on QDAT2: rules of the test

Pushed on 17 Dec 2026, before the module has judged a single QDAT2 clip. Scripts: [`scripts/qdat2/`](../scripts/qdat2/).

## 1. The question

The module's check of the ghunnah of a doubled noon (noon mushaddadah) has been measured on one word of one ayah: «إِنَّكَ» in 5:109, on QDAT's learners. Does it do the same on other words, in other ayat, read by other people?

On QDAT the module as it is now gives, for that word (1,504 clips, 289 of them marked as lacking the ghunnah):

| | QDAT, 5:109 |
|---|---|
| Clips flagged | 34, all of them marked as errors by QDAT |
| Errors found by a flag | 34 of 289 (12%) |
| Errors found by a flag or an "unsure" note | 253 of 289 (88%) |
| Correct clips given a flag or a note | 63 of 1,215 (5%) |
| AUC of the measured length of the nasal, errors against correct clips | 0.97 |

Parts of the module were shaped with those QDAT clips in view: the smaller margin for a flag when both detectors agree, and the confidence curve. So those numbers are not a clean test. This one is.

## 2. The recordings

QDAT2 is the Kaggle dataset `annealdahi/quran-reciting-dataset`, published by one of QDAT's authors. Its page shows the licence as "Unknown". It holds QDAT's own clips of 5:109 (folder `aya6`, not used here) and clips of eleven more ayat, each with a label `emphasized_noon`: 1 when the ghunnah of the doubled noon is there, 0 when it is not. That is QDAT's coding: in folder `aya6` the column equals QDAT's own `tight_noon` for all 1,476 clips listed in both tables.

| Folder | Ayah | Doubled noon in | Labelled clips with audio | Label 0 |
|---|---|---|---|---|
| aya1 | 79:1 | وَٱلنَّـٰزِعَـٰتِ | 769 | 362 |
| aya2 | 79:2 | وَٱلنَّـٰشِطَـٰتِ | 706 | 345 |
| aya3 | 114:4 | ٱلْخَنَّاسِ | 644 | 280 |
| aya4 | 114:5 | ٱلنَّاسِ | 668 | 330 |
| aya5 | 114:6 | ٱلْجِنَّةِ and ٱلنَّاسِ | 700 | 302 |
| test-data1 | 35:20 | ٱلنُّورُ | 127 | 51 |
| test-data2 | 86:3 | ٱلنَّجْمُ | 128 | 47 |
| test-data3 | 78:2 | ٱلنَّبَإِ | 126 | 48 |
| test-data4 | 26:134 | وَجَنَّـٰتٍ | 115 | 40 |
| test-data5 | 85:5 | ٱلنَّارِ | 124 | 52 |
| test-data6 | 77:3 | وَٱلنَّـٰشِرَٰتِ | 120 | 50 |

- **4,227 clips, 5.0 hours, 1,907 labelled 0.** 3,487 are in the five `aya` folders (the dataset's training part) and 740 in the six `test-data` folders.
- Left out: 1 row with no label, 4 rows with no audio file, 1 row that lists an id a second time, and 44 audio files that no row names.
- Which ayah a folder holds was found earlier by reading two clips of each folder with the model (ids `s3-0` and `s7-1`). A clip that does not hold its folder's ayah will show as "not followed".
- **Readers.** The tables name each reader on the first row of the reader's block of takes. A name is used only to tell readers apart: it becomes a running number, and no name is printed, stored or copied. Readers who share a byte-identical recording are counted as one. That gives 140 readers in the `aya` folders and 29 in the `test-data` folders, with no name in both (two `test-data` readers share their first two names with an `aya` reader, as common names do). 952 clips are by 39 readers under 13.
- **Whether these readers include QDAT's own is not known.** QDAT's names were lost when its table was saved (they are question marks), so the tables cannot say. The `test-data` readers have no name in common with the `aya` readers.
- 66 groups of byte-identical files hold 138 clips. None of them carries two different labels. They are left in, each under its reader.

## 3. What has been looked at before these rules

- The tables: labels, ages, gender codes and the counts above.
- The model's script of 22 clips, two per folder, to find which ayah each folder holds, and the time the module needs for them. The module's verdict was not asked for.
- Voice pitch by gender code on a seeded sample: code 0 is female, as in QDAT.

Nothing else. The module has judged no QDAT2 clip.

## 4. The module and what is counted

- The package at commit `f37737b`, built as in the earlier tests: the Quran Muallim aligner, both detectors, the bundled norms, the Shatibiyyah route. Teacher mode is the test. Learner mode is reported beside it.
- Each clip is judged as a reading of its folder's ayah. The formant ceiling is 5,500 Hz for gender code 0 and for readers under 13, and 5,000 Hz otherwise, which is the package's own advice.
- Nothing is fitted, set or changed on these clips, and the module is not changed by this test, whatever it shows.
- A clip's verdict on the rule `ghunnah_mushaddadah` at its doubled noon (either one in 114:6): **flag** if the report lists it as an error, **unsure** if it lists it only as unsure, **nothing** otherwise, **not followed** if the module could not follow the recording or failed on it. A clip whose word with the doubled noon was not found counts as "nothing" and is counted.
- The truth is QDAT2's label. An error is label 0.

## 5. The numbers, and the lines set beforehand

Every share comes with a 95% interval from 2,000 bootstrap draws of whole readers (seed 0). All clips together are the result. The `aya` folders and the `test-data` folders, each ayah, each gender code and three age groups (under 13, 13 to 17, 18 and over) are reported beside it.

| Statement | Holds if | On QDAT |
|---|---|---|
| The flags hold on new ayat | at least 95% of the flagged clips are labelled 0, with at least 20 flags. With fewer flags nothing is said | 34 of 34 |
| The "unsure" notes keep the errors | flags and notes together find at least 80% of the clips labelled 0 | 88% |
| The notes spare correct readings | at most 10% of the clips labelled 1 get a flag or a note | 5% |
| The measured length carries the label | AUC of the nasal's length (as the module places it among certified reciters; the shorter one in 114:6) is at least 0.90 between clips labelled 0 and 1 | 0.97 |

Also reported, with no line: the share of errors that a flag alone finds (12% on QDAT), which detector found what, the failure named (too short, or not doubled at all), and the clips not followed or not measured.

The four lines are my choice, made before the run. They say whether the module does on these ayat roughly what it does on 5:109. They are not a pass mark for the module.

## 6. What the result cannot show

- The labels are one team's judgment and nobody has measured how well two teachers agree on them. On QDAT's ikhfa labels a second annotator agreed with kappa 0.67. A clip the module and the label disagree on may be the label's error.
- The label is one per clip. It does not say how the ghunnah is wrong.
- If these readers include QDAT's, the test is of new ayat more than of new people. The `test-data` folders are the smaller and cleaner part on that point.

## 7. Privacy and licence

- The dataset shows no licence. Its audio and tables are not copied into the repository or the project files.
- The repository gets the scripts and counts. The table with one line per clip (folder, id, label, reader number, verdicts) holds QDAT2's labels and stays in the private project files.
- No name leaves the tables. No clip is passed to anyone.

## 8. Run

```sh
python scripts/qdat2/index.py DATA W/index.json                       # readers as running numbers; prints the counts of section 2
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 0 2    # one process per half
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 1 2
python scripts/qdat2/score.py W/run scripts/qdat2/results.json W/per_clip.csv
```

The scoring script was written before the run and exercised on made-up records only.
