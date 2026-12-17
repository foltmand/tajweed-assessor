# Pre-labels for the teachers' sets: what the model settles before a teacher listens

17 Dec 2026. Rules pushed before the score was used on anything but its development speakers: [`PRELABEL_PROTOCOL.md`](PRELABEL_PROTOCOL.md), commit `b38a362`. Scripts: `scripts/ikhfa/prelabel.py`, `nasal_layer.py`, `kit2.py`. No teacher has labelled a clip yet, so nothing here says that a pre-label is right. It says which clips the teachers can be spared for now, and how their first labels will show whether that was sound.

## Answer

- **The model can take a share of the listening, not replace it.** In the second set of the second part (817 places from the ten readers who recorded most), the teachers now hear 403 clips instead of 817. The other 414 are held back with the model's pre-label. That is 414 of the 1,336 clips of both parts, about 4 of the 13 hours for each teacher. The 199 clips of «أَنتَ» and the 320 clips of the second part's first set stay whole and blind: they are where the pre-labels are measured.
- **Both pre-labels passed the gates set beforehand.** On certified readings of the sets' own verses the model writes no clear noon at any of 710 noons before ta (8 Hafs and 3 Warsh reciters), and pre-labels 645 of them hidden (91%; the line was two thirds).
- **On «أَنتَ», on speakers it had not been fitted on, the model's call agrees with the second annotator on 47 of 53 clips** (kappa 0.83, 0.67 to 0.97). The clips it settles by itself, 27 of the 53, all agree with that annotator. It settles no held clear noon: all 15 stay "uncertain".
- **Whether the model is as good as a teacher is what the teachers' labels will show, and nothing else can.** The score was fitted to one annotator's labels of one word. Where it disagrees with that annotator, nothing says who is right. The sets are built so that two teachers' first labels answer it: section 5.
- **The model's call is not a flag.** On the 710 certified places it calls 8 a clear noon (section 3). The module's rule of zero flags on certified reciters is not touched, because none of this is in the module.
- The module is not changed. The score is not in the package.

## 1. The two readings of the nasal

Both come from the muaalem model alone.

- **The share**: how much of the model's written output over the nasal is a plain noon rather than a hidden one. It is what the module's rule for «أَنتَ» uses.
- **The score N**: layer 4 of the model's encoder, averaged over the nasal, read by a logistic regression fitted on the development speakers of the held-noon study (30 held clear noons against 42 hidden noons and 46 certified readings). It uses nothing but the nasal, so it can be computed at any noon.

A pre-label is **clear** when the model wrote a plain noon outright (share 0.5 or more), **hidden** when it wrote a hidden noon (share at most 0.0296) and N lies below every clear noon of the development speakers (the "hidden line"), and **uncertain** otherwise. The model's own **call** of the kind, scored like a third annotator's, is: short clear noon if the share is above 0.0296, else held clear noon if N is at or above the line that best separated held from hidden in development (the "held line"), else hidden noon.

## 2. The score on speakers it was not fitted on

The sealed third of the QDAT speakers of the held-noon study, scored once after the rules were pushed (`scripts/ikhfa/results/prelabel_sealed.json`). These speakers had been scored before with the study's own systems, so this is a check, not a fresh test.

| | |
|---|---|
| Held clear noon against hidden noon, AUC | 0.94 (0.84 to 0.99) |
| The model's call against the second annotation (qdat_bench), three kinds, 53 learner clips | agree on 47, kappa 0.83 (0.67 to 0.97) |
| The same as clear noon or hidden | agree on 47, kappa 0.76 (0.54 to 0.94) |
| Where they differ | 5 hidden noons called held clear, 1 held clear noon called hidden |
| Clips with a pre-label (clear or hidden) | 27 of 53: 15 clear, 12 hidden. All 27 agree with the annotation |
| Left uncertain | all 15 held clear noons, 10 of 22 hidden noons, 1 of 16 short clear noons |
| The 22 certified readings | all pre-labelled hidden |

For scale: QDAT's own label and that second annotation agree on 133 of 159 clips, kappa 0.67, on error or not.

**What that does and does not show.** The model's call is close to one careful annotator on this word. It was fitted to that annotator's labels, on the same word and on clips from the same dataset, so agreement with that annotator is what it was built for. It is not evidence that the model hears better than a teacher.

## 3. The gates: certified readings of the sets' own verses

The pre-labels were learnt on one word. Before they leave out clips of other words, the rules asked for three counts (`scripts/ikhfa/results/prelabel_certified.json`).

60 verses of the second part, drawn by seed, as read by 8 certified Hafs reciters and 3 certified Warsh reciters from EveryAyah: 659 recordings. The model followed 636 (22 of the 23 it lost are one Warsh reciter's) and placed 710 noons before ta. Every one of them is a hidden noon read by a certified reciter.

| | Hafs, 8 reciters | Warsh, 3 reciters | Line |
|---|---|---|---|
| Places | 534 | 176 | |
| Model wrote a plain noon (share 0.5 or more) | 0 | 0 | at most 1% |
| Share above the limit of «أَنتَ» (0.0296) | 1 | 0 | no line |
| Pre-label "hidden" | 488 (91%) | 157 (89%) | at least two thirds |
| Pre-label "uncertain" | 46 | 19 | |
| The model's call: hidden, held clear, short clear | 531, 2, 1 | 171, 5, 0 | no line |

- **Gate 1 holds:** "clear" may leave clips out, for Hafs and for Warsh-like readers.
- **Gate 2 holds:** "hidden" may leave clips out. By reciter the share of "hidden" runs from 73% to 100% for Hafs and from 60% to 100% for Warsh. The lowest is the one reciter whose recordings the model often could not follow.
- **Gate 3, the model against itself, holds:** among the 519 places of the second part where the model wrote a plain noon, N lies below the hidden line at 11 (2.1%; the line was 5%). In the RetaSy set at 0 of 24. So "hidden" does not call the noons hidden that the model itself wrote as clear.
- **The model's call is wrong at 8 certified places of 710** (1.1%): 2 held clear and 1 short clear among the Hafs readings, 5 held clear in the Warsh reciter the model follows worst. A pre-label never says "held clear", so no pre-label is wrong there: all 8 are "uncertain" and would go to a teacher. But it shows what the call is worth as a judgment of its own. It is a sorting aid.
- The limit that the module uses for «أَنتَ» was set on that word alone. Here, in other words, one certified place of 710 is above it. That is a description. The limit is still not applied to other words.
- **The Warsh call itself was checked** on these reciters, whose riwayah is known: `riwayah.py` calls all 8 Hafs reciters "hamza kept" and all 3 Warsh reciters "naql".

## 4. What the teachers are spared

| Set | Clips before | For the teachers now | Held back with a pre-label |
|---|---|---|---|
| «أَنتَ» (5:109) | 199 | 199 | 0 |
| Noon before ta, first set (at most 20 places a reader) | 320 | 320 | 0 |
| Noon before ta, second set (ten readers) | 817 | 403 | 414 |
| RetaSy, one verse (held for its licence) | 90 | 90 | 0 |

**The second set.** Its 817 places carry these pre-labels: clear 369, hidden 163, uncertain 285.

- *The teachers' page* (`noon-ta-blind-set-more_FOR_TEACHERS.zip`, 403 clips) holds all 285 uncertain places and, unmarked among them, 79 of the clear and 39 of the hidden places as a check of the model: a fifth of each reader's places of each pre-label, at least three, drawn by seed. For the reader with most places that is 35 of 172 clear and 15 of 71 hidden.
- *The page held back* (`noon-ta-blind-set-more-rest_HOLD.zip`, 414 clips) holds the other 290 clear and 124 hidden places. It is a complete set of its own and goes to the teachers if a pre-label does not stand.
- Nothing tells a teacher which clips are checks. Clip names and the order on the page are drawn at random: being a check correlates at −0.01 with the position on the page and at −0.07 with the clip's number, and the longest run of checks is 4.

**The first sets stay whole** because they are the random share: every reader is in them, and no pre-label decided what went in. Their pre-labels are in the private key only.

| | Clear | Hidden | Uncertain |
|---|---|---|---|
| «أَنتَ», 179 different clips | 44 | 57 | 78 |
| Noon before ta, first set, 300 places | 150 | 47 | 103 |
| RetaSy, 80 places | 24 | 3 | 53 |

**Why a place is uncertain** (388 of the 1,117 places of the second part): the model wrote a hidden noon but N is at or above the held line at 146, which is where its call is "held clear noon"; it wrote a hidden noon with N between the two lines at 219; its output lies between a hidden and a plain noon at 22; and it could not follow the recording at 1. In the RetaSy set 26 of the 53 are whole recordings that the model could not follow.

**The model's call at the 1,117 places**, a description before any label: short clear noon 541, held clear noon 146, hidden noon 429, none 1. By the model, then, 62% of these readers' noons before ta are clear noons, against 8 of 710 at certified reciters. Either these readers do sound the noon that often or the model mishears them. The 150 "clear" places of the first set, which both teachers hear, will show which.

## 5. What the first labels will decide

Set beforehand, and printed by `kit2_score.py` and `kit_kappa.py` when the label files are back:

- **A pre-label stands** if each teacher hears what it says at 95% or more of its places that both judged, and the teachers agree with each other on 95% or more of them. Then the held-back places keep it, marked as the model's. If it does not stand, the held-back page of that pre-label goes to the teachers.
- **The model as a second teacher:** kappa of the model's call with each teacher, next to the kappa between the two teachers, on the same clips. If both of the model's are at least the teachers' own, its call is as good as a second teacher's on that set. If not, it is not.

**What counts as judged**, made exact on 17 Dec before any label existed: a teacher has judged a place when they named what they heard. "Something else" with a verdict is a judgment, and it matches no pre-label. Only "something else" together with "cannot judge" is left out, because the instructions reserve that pair for a place that is missing from the clip or cut off. The scoring scripts first left every "something else" out, which favoured the pre-label; that was found in the self-check and corrected.

## 6. Checked

- **The rebuilt second sets against the ones delivered before:** the same 1,137 clips with identical audio, the first page unchanged in clips, order and words, and the old second page's 817 clips now exactly the 403 and the 414, with none in both. Every uncertain place is on the teachers' page, and each reader's check share is what the rule says. Each zip holds its page's clips and no key.
- **Every page was opened from its unzipped folder in a browser:** clips load, answers are kept after a reload, the saved file has one line per clip, and "Load a saved file" brings the same answers back.
- **The scoring scripts** were run on made-up labels, with "something else" answers planted at pre-labelled places, and every pre-label line was recounted with separate code (pandas and scikit-learn). All counts and kappas agree.
- **The score itself:** computing layer 4 with the shortened encoder gives the same numbers as the whole model, and N recomputed from six whole-verse certified readings of 5:109 equals the study's stored values to two decimals.
- Not done: no clip was listened to, and the 240 further Warsh recordings that were downloaded as a second check of the Warsh call were not needed and not read.

## 7. Limits

- Nobody has listened. Every count above is the model against itself, against certified readings, or against one earlier annotation.
- The gates show that the model does not write a certified hidden noon as clear. They cannot show that every noon it writes as clear is clear. Three readers hold most of the places. The share of "clear" pre-labels is about the same for readers whose heard script looks like Warsh (327 of 689 places) and like Hafs (99 of 173).
- N saw held clear noons in one word, after one vowel, from 30 people. "Hidden" on other words rests on the certified readings above and on the teachers' check share.
- A teacher's label is what "right" means here. The model can at most agree with a teacher as well as another teacher does.

## Reproduce

The commands for the score, the gates and the pre-labels are in section 9 of [`PRELABEL_PROTOCOL.md`](PRELABEL_PROTOCOL.md). The sets:

```sh
python scripts/ikhfa/kit2.py OUT SITES AUDIO --source recordquran --cap 20 --repeats 20 --first-name d1000 --whole 15 --zips \
       --riwayah RIWAYAH.json --font FONT.woff2 --font-licence FONT_LICENCE \
       --prelabels PRELABELS.csv --thin clear,hidden --audit 0.2
python scripts/ikhfa/kit2_score.py OUT/_analyst/PRIVATE_key.csv A_first.csv+A_more.csv B_first.csv+B_more.csv
python scripts/ikhfa/kit_kappa.py ANTA/_analyst/PRIVATE_key.csv labels_A.csv labels_B.csv prelabels=PRELABELS_anta.csv
```
