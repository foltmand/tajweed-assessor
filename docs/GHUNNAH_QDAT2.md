# The ghunnah of the doubled noon on QDAT2: result

Run on 17 Dec 2026 under rules pushed before the module judged a single clip: [`GHUNNAH_QDAT2_PROTOCOL.md`](GHUNNAH_QDAT2_PROTOCOL.md), commit `f820db3`. The package is the one at commit `f37737b`, unchanged. Scored once with the script that was pushed with the rules ([`scripts/qdat2/score.py`](../scripts/qdat2/score.py)). A second script, written after the run and apart from it ([`look.py`](../scripts/qdat2/look.py)), recounts the same numbers from the per-clip records and gives the numbers of sections 1, 2, 3 and 6.

## Answer

The module's check of the ghunnah of a doubled noon had been measured on one word of one ayah, «إِنَّكَ» in 5:109. On 4,227 learner clips of eleven other ayat it does this, in teacher mode:

| Statement set beforehand | Line | Result | On QDAT, 5:109 | Holds |
|---|---|---|---|---|
| The flags hold on new ayat | at least 95% of flagged clips are labelled as errors, with at least 20 flags | **133 of 135, 98.5%** (95 to 100) | 34 of 34 | yes |
| The "unsure" notes keep the errors | flags and notes find at least 80% of the errors | **1,335 of 1,907, 70%** (65 to 75) | 88% | **no** |
| The notes spare correct readings | at most 10% of correct clips get a flag or a note | **69 of 2,320, 3.0%** (2 to 5) | 5% | yes |
| The measured length carries the label | AUC of the nasal's length at least 0.90 | **0.947** (0.93 to 0.96) | 0.97 | yes |

- **A flag can be trusted on new ayat and new people.** 133 of 135 flagged clips carry QDAT2's error label. The two others are two takes by one eleven-year-old reader, both at the second doubled noon of 114:6 (section 3).
- **A flag alone finds little: 133 of the 1,907 errors, 7%** (5 to 9). On QDAT it was 12%. That is the price of the margin that keeps certified reciters free of flags.
- **With "unsure" the module finds 70% of the errors, not the 80% of the line, and not the 88% of QDAT.** The module was shaped with QDAT's clips of 5:109 in view, and on other ayat its notes keep fewer errors. Section 2 says where the missed ones are.
- **The length that the module measures does follow the label.** Clips labelled as errors have a nasal of 0.33 s (median), clips labelled correct 0.76 s.
- Learner mode: 45 flags, all on errors, and no flag on a correct clip. Flags and notes find 925 of 1,907 (49%, 43 to 54) and touch 33 of 2,320 correct clips (1.4%).
- The four lines were set to tell whether the module does on these ayat roughly what it does on 5:109. They are not a pass mark, and the module is not changed by this test.

Intervals are 95%, from 2,000 bootstrap draws of whole readers.

## 1. Every clip, by what the module said (teacher mode)

| QDAT2's label | Flag | "Unsure" | Nothing, nasal measured | Nothing, nasal not measured | Not followed | All |
|---|---|---|---|---|---|---|
| 0, ghunnah missing | 133 | 1,202 | 381 | 88 | 103 | 1,907 |
| 1, ghunnah there | 2 | 67 | 2,167 | 74 | 10 | 2,320 |

## 2. Where the 572 missed errors are

**381 were measured and judged fine.** Their nasal lasts 0.53 s (median; quartiles 0.47 to 0.60). That is between the usual error (0.33 s) and the usual correct reading (0.76 s), and inside the range of certified reciters by the module's measure. Whether these are shortened ghunnahs that a teacher hears and the module's margin lets pass, or readings that a second teacher would accept, the label cannot say. They are spread unevenly: half of the readers have more than 71% of their own errors found, and 37 of the 121 readers who have errors have fewer than half found.

**103 are in recordings the module could not follow.** It judges nothing there and says so. Of the 113 recordings it could not follow, 103 carry the error label. A recording that the module cannot follow as its ayah is far more often a wrong reading than a right one here, but the module only reports it as "not assessed".

**88 are in recordings that stop inside the last word.** In 162 clips the module was able to follow the recording and still judged nothing at the doubled noon. In every one of them it reported the last word of the ayah, the one that holds the doubled noon, as not found. 137 are clips of 114:5, where the word is «ٱلنَّاسِ». The model's script of these 137 clips never has the final seen, which it has in 510 of the 515 measured clips of the ayah. In 84 of them it ends on the alif after the noon, and in 33 on the noon itself. The recordings stop in mid-sound: in 128 of the 162 the last 50 ms are within 10 dB of the clip's own level, against 26% of the clips that were measured. So in most of these clips the doubled noon was in the recording in full, and the module dropped the whole word because its end was cut off. This is the gap the README already names (a word at the end of a recording that is reported as not found and not checked). It was counted at 39 words on QDAT. Here it costs 162 clips, among them a fifth of the clips of 114:5.

Among the clips whose nasal the module measured, flags and notes find 1,335 of 1,716 errors (78%).

## 3. The two flags on clips labelled correct

Both are takes of 114:6 by the same reader, aged 11, gender code 0. The ayah has two doubled noons, in «ٱلْجِنَّةِ» and in «وَٱلنَّاسِ», and one label. In both takes the module measures the first nasal at a usual length (0.55 s and 0.64 s) and the second at 0.23 s and 0.22 s, and the model's script has two noon signs for the second where the reference has four. The flag is on the second. Whether the label speaks for the first noon, for both, or for the reading as a whole is not stated in the dataset. Nobody has listened to these two clips.

This reader has 50 clips. 44 are labelled as errors. The 6 labelled correct are all takes of 114:6: the module flags these 2 and marks the other 4 as "unsure", each time at the second noon or at both. No other reader has a flag on a clip labelled correct.

## 4. By part, ayah, gender code and age (teacher mode)

"Found" counts flags and "unsure" notes on clips labelled as errors. "Noted" counts them on clips labelled correct.

| | Readers | Clips | Errors | Flags (right) | Found | Noted | AUC of length | Not followed | Not measured |
|---|---|---|---|---|---|---|---|---|---|
| **All** | 169 | 4,227 | 1,907 | 135 (133) | 70% (65 to 75) | 3.0% (2 to 5) | 0.947 (0.93 to 0.96) | 113 | 162 |
| `aya` folders | 140 | 3,487 | 1,619 | 129 (127) | 72% (66 to 77) | 3.3% (2 to 5) | 0.946 (0.93 to 0.96) | 110 | 152 |
| `test-data` folders | 29 | 740 | 288 | 6 (6) | 61% (41 to 76) | 1.8% (0 to 4) | 0.961 (0.93 to 0.98) | 3 | 10 |
| 79:1 | 121 | 769 | 362 | 13 (13) | 66% (57 to 74) | 1.2% (0 to 2) | 0.911 (0.87 to 0.95) | 28 | 0 |
| 79:2 | 116 | 706 | 345 | 11 (11) | 74% (66 to 80) | 4.7% (2 to 9) | 0.924 (0.88 to 0.96) | 33 | 0 |
| 114:4 | 112 | 644 | 280 | 19 (19) | 85% (77 to 92) | 2.7% (1 to 6) | 0.995 (0.99 to 1.00) | 20 | 15 |
| 114:5 | 115 | 668 | 330 | 30 (30) | 53% (43 to 62) | 0.9% (0 to 2) | 0.976 (0.95 to 0.99) | 16 | 137 |
| 114:6 | 108 | 700 | 302 | 56 (54) | 83% (75 to 90) | 6.5% (2 to 13) | 0.951 (0.92 to 0.98) | 13 | 0 |
| 35:20 | 26 | 127 | 51 | 3 (3) | 80% (59 to 96) | 0.0% | 0.989 (0.95 to 1.00) | 0 | 10 |
| 86:3 | 26 | 128 | 47 | 1 (1) | 55% (28 to 79) | 2.5% (0 to 6) | 0.977 (0.93 to 1.00) | 2 | 0 |
| 78:2 | 25 | 126 | 48 | 1 (1) | 50% (28 to 71) | 0.0% | 0.973 (0.93 to 1.00) | 0 | 0 |
| 26:134 | 23 | 115 | 40 | 1 (1) | 40% (11 to 67) | 1.3% (0 to 4) | 0.880 (0.75 to 0.96) | 0 | 0 |
| 85:5 | 25 | 124 | 52 | 0 | 65% (38 to 88) | 5.6% (0 to 12) | 0.959 (0.91 to 0.99) | 0 | 0 |
| 77:3 | 24 | 120 | 50 | 0 | 68% (44 to 88) | 1.4% (0 to 5) | 0.978 (0.94 to 1.00) | 1 | 0 |
| Gender code 0 (female) | 121 | 3,021 | 1,210 | 92 (90) | 71% (64 to 76) | 2.8% (2 to 4) | 0.946 (0.92 to 0.97) | 55 | 117 |
| Gender code 1 (male) | 51 | 1,205 | 697 | 43 (43) | 69% (58 to 77) | 3.7% (1 to 8) | 0.943 (0.91 to 0.97) | 57 | 45 |
| Under 13 | 39 | 952 | 610 | 34 (32) | 70% (60 to 77) | 6.1% (2 to 13) | 0.922 (0.88 to 0.96) | 43 | 49 |
| 13 to 17 | 38 | 842 | 432 | 46 (46) | 70% (60 to 79) | 3.9% (1 to 8) | 0.942 (0.91 to 0.97) | 47 | 27 |
| 18 and over | 98 | 2,433 | 865 | 55 (55) | 70% (61 to 77) | 2.0% (1 to 4) | 0.951 (0.92 to 0.97) | 23 | 86 |

- **The `test-data` folders are the smaller part and the cleaner one**, because their 29 readers share no name with the others. There the flags are few (6, all right) and the notes find 61% (41 to 76) of the errors. The errors there are less short: 0.42 s against 0.32 s in the `aya` folders.
- **Children are judged about as well as adults, with one difference.** The share found is the same in the three age groups. The share of correct clips that get a note is higher under 13 (6.1% against 2.0% for adults), and both flags on correct clips are a child's.
- The rows by gender and by age do not add up to 169 readers: three names carry both gender codes and six carry ages from two groups (section 7). One clip has a gender code that is neither 0 nor 1.

## 5. What found the errors (teacher mode)

Which detector spoke, and what it named.

| | Flags on errors | Flags on correct | "Unsure" on errors | "Unsure" on correct |
|---|---|---|---|---|
| Both detectors, not doubled | 117 | 2 | 637 | 9 |
| Both detectors, not doubled and too short | 16 | 0 | 38 | 1 |
| Both detectors, too short | 0 | 0 | 334 | 11 |
| Length only, too short | 0 | 0 | 98 | 17 |
| Model's script only, too short | 0 | 0 | 46 | 5 |
| Model's script only, not doubled | 0 | 0 | 19 | 13 |
| Length only, too long | 0 | 0 | 0 | 6 |
| Other mixes | 0 | 0 | 30 | 5 |

Every flag comes from the two detectors agreeing that the noon was not doubled. A note from one detector alone is where the correct clips are touched most (41 of the 67).

## 6. The length alone, as a curve (looked at after the test)

No line was set for this, and nothing in the module comes from it. It shows what the measured length could find at each cost, with every clip in the count, so a clip that was not measured is never found.

| Correct clips noted, at most | Errors found | Of the clips noted, errors |
|---|---|---|
| 0 (0 of 2,320) | 29 of 1,907 (1.5%) | 100% |
| 0.5% (11) | 602 (31.6%) | 98.2% |
| 1% (23) | 1,115 (58.5%) | 98.0% |
| 2% (45) | 1,274 (66.8%) | 96.6% |
| 3% (68) | 1,352 (70.9%) | 95.2% |
| 5% (114) | 1,420 (74.5%) | 92.6% |
| 10% (230) | 1,527 (80.1%) | 86.9% |
| 20% (461) | 1,598 (83.8%) | 77.6% |

- The module's flags and notes together sit on this curve (70% found at 3.0% noted). Reaching the 80% of the line would cost notes on 10% of the correct clips.
- The module's flags are far to the cautious side of it: 135 flagged clips, where a line on the length alone could mark 613 with 11 of them labelled correct. That margin was set so that certified reciters get no flag. Moving it would need its own test on certified reciters, with the rule fixed first, and labels that someone has checked.
- The curve stops at 90%: 191 errors are in recordings where no length was measured.

## 7. Limits

- **The labels are one team's judgment.** Nobody has measured how well two teachers agree on them. A clip on which the module and the label disagree may be the label's error or the module's.
- **One label per clip.** 114:6 has two doubled noons. The label does not say how the ghunnah is wrong.
- **Readers are told apart by name only.** A name counts as one reader. Three names carry two gender codes and six carry ages from two groups, so a name is sometimes two people, or the table has slips. Counting two people as one makes the intervals wider, not narrower.
- **Whether these readers include QDAT's own is not known.** If they do, this is a test of new ayat more than of new people.
- **Nobody listened.** That the unmeasured recordings stop in mid-word is inferred from the level of the last 50 ms of each file and from the model's script, not heard.
- The dataset shows no licence. Its audio and tables are not in the repository or the project files. The table with one line per clip holds QDAT2's labels and stays out of the repository. No name was printed, stored or copied.

## 8. What this suggests for the module (not done here)

1. Judge the letters of a last word that was cut off after them, instead of dropping the word. On these clips it would bring back most of 162 doubled noons, 88 of them in clips labelled as errors.
2. Say more than "not assessed" when a learner's recording cannot be followed as its ayah. 103 of 113 such recordings here are wrong readings by the label.
3. The margin of the flag could be tested at a looser setting on certified reciters. The length alone suggests there is room, but only a test with the rule fixed first can show it.

Each of these needs its own test before it goes into the module.

## Reproduce

```sh
python scripts/qdat2/index.py DATA W/index.json
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 0 2
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 1 2
python scripts/qdat2/score.py W/run scripts/qdat2/results.json W/per_clip.csv
python scripts/qdat2/look.py W/run W/index.json DATA scripts/qdat2/look.json      # after the test: recount and sections 1, 2, 3, 6
```

The run took 63 minutes for each half on two CPU cores. Counts and intervals: [`scripts/qdat2/results.json`](../scripts/qdat2/results.json) and [`look.json`](../scripts/qdat2/look.json).
