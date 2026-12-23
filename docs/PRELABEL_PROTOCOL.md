# Pre-labels for the teachers' sets: rules set before any label exists

Written 17 Dec 2026, before a teacher has labelled a clip and before the score described here was computed on anything but the development speakers of the held-noon study.

## 1. The question

The teachers' sets hold 199 clips of «أَنتَ» (first set) and 1,137 clips of a noon before ta in other words and other readers (second part), about 13 hours of listening for each of two teachers. Can the model settle some clips by itself, so that the teachers hear only the clips it cannot settle and a random share of the rest?

The model's answer to a clip is called a pre-label here. A pre-label is not a label. It becomes one only if the teachers, who never see it, bear it out on a random share.

## 2. What the model gives

Two readings of the nasal, both from the muaalem model and nothing else.

**The share.** The plain-noon share of the model's written output over the nasal, P(ن) / (P(ن) + P(ں)). Known from the held-noon study ([`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md)): on «أَنتَ» it finds the short clear noon (16 of 16 on sealed speakers, with no certified reading above the limit 0.0296) and never the held clear noon.

**The score N.** Layer 4 of the model's encoder, averaged over the nasal alone, read by a logistic regression. It is the study's system M without the two parts that tie M to one verse: the vowel before the nasal and the reader's own doubled noon in «إِنَّكَ». So N can be computed at any noon. It was fitted on the development speakers of the study only (30 held clear noons against 42 hidden noons and 46 certified readings of «أَنتَ», one clip per person), with the settings M had. `scripts/ikhfa/prelabel.py fit`, frozen in `scripts/ikhfa/prelabel_frozen.json`.

On the development speakers, cross-validated with each person's clips kept together:

| | |
|---|---|
| Held clear noon against hidden noon, AUC | 0.92 (95% interval 0.86 to 0.97) |
| The same with certified readings on the hidden side | 0.96 |
| Lowest clear noon, held or short (the "hidden line") | 0.112 |
| Hidden noons of learners below the hidden line | 26 of 42 |
| Certified readings below the hidden line | 40 of 46 |
| Threshold with the best balance of held against hidden (the "held line") | 0.705 |
| At or above the held line: held clear, hidden, certified | 26 of 30, 7 of 42, 0 of 46 |

N has not been computed on the sealed speakers of the study, on any certified reading of another word, or on any clip of the second part.

## 3. The pre-labels

For every nasal the module could place:

| Pre-label | Rule |
|---|---|
| clear | the share is 0.5 or more: the model wrote a plain noon outright |
| hidden | the share is 0.0296 or less, and N is below the hidden line |
| uncertain | everything else, and every clip the model could not follow |

Separately, **the model's call** of the kind, to be scored like a third annotator: a short clear noon if the share is above 0.0296; otherwise a held clear noon if N is at or above the held line; otherwise a hidden noon.

The module is not changed by any of this. N is not in the package.

## 4. Gates before a pre-label is used to leave clips out

A pre-label was learnt or checked on one word. Before it removes any clip of other words from a teacher's page, three counts must hold. All are computed once, after this file is pushed.

**Certified readings of the set's own verses.** 60 verses drawn by seed (20261217) from the 398 verses of the second part that have at most 18 words, read by 8 certified Hafs reciters drawn by the same seed from the 40 EveryAyah reciters used before (`scripts/ikhfa/README.md`). Every noon before ta in them is a hidden noon read correctly.

1. *Clear.* The model writes a plain noon (share 0.5 or more) at no more than 1% of these places. Otherwise "clear" is not used to leave clips out.
2. *Hidden.* At least two thirds of these places get the pre-label "hidden". Otherwise N does not carry over to other words, and "hidden" is not used.

**The model against itself.** 3. Among the second part's places where the model wrote a plain noon, N is below the hidden line at no more than 5%. Otherwise "hidden" is not used: it would be calling clear noons hidden.

**Warsh.** The same two certified counts on three certified Warsh readings of the same verses (EveryAyah). A pre-label that fails there is not used for the readers whose heard script looks like Warsh or mixed (`riwayah.py`). Those readers' clips then all go to the teachers.

Passing the gates does not make a pre-label right. It only allows the split below. The teachers decide.

## 5. How the sets are split

- **First set of each part: whole and blind, as built.** The 199 clips of «أَنتَ», and the 320 clips of the second part's first set (at most 20 places from each of 32 readers, drawn at random). Both teachers label all of them. These are the random share on which every pre-label is measured, reader by reader.
- **Second set of the second part (817 places from the 10 readers who recorded most).** Its places are split by pre-label:
  - *page A*, for the teachers: every "uncertain" place, and a random 20% of the places of each pre-label that passed its gates, drawn within each reader (seed 20261220), at least 3 per reader and pre-label where the reader has that many. Mixed in random order, with nothing on the page or in a clip's name that tells the two kinds apart.
  - *page B*, held back: the other 80%.
- The RetaSy set (90 clips, still held for its licence) stays whole.
- The key keeps each task's pre-label, share, N and whether it is on page A. Teachers do not get the key.

## 6. What is decided when the labels come back

**For each pre-label used in the split**, on its places that both teachers judged (first set and page A, repeats left out), a teacher's label matches when the teacher heard a hidden noon for "hidden", and a clear noon, short or held, for "clear".

- The pre-label **stands** if each teacher matches it on at least 95% of these places. Page B's places of that pre-label then keep it as their label, marked as the model's, audited.
- If the two teachers agree with each other on fewer than 95% of these places, it does not stand, whatever the model did.
- If it does not stand, page B's places of that pre-label go to the teachers.

Reported with it: the match with each teacher with a 95% interval over readers, by reader, by riwayah call, and for the first set and page A apart; what the teachers heard at the "uncertain" places; and how many clips each teacher was spared.

**The model as a second teacher**, no line, reported for both parts: Cohen's kappa of the model's call with each teacher, next to the kappa between the two teachers, on the kind (hidden, short clear, held clear) and on clear or hidden, with intervals over readers. If both of the model's kappas are at least the teachers' own, the model's call is as good as a second teacher's on that set. If not, it is not.

## 7. What was looked at before these rules

- The development speakers of the held-noon study, on which N was fitted and its two lines set.
- The sealed speakers of that study had been scored with its systems A, B and M. With M's score in place of N, the model's call agreed with the second annotation on 47 of 53 sealed learner clips. N itself is scored on them once, after this file is pushed (`prelabel.py sealed`); that is a check on speakers already seen through other systems, and is reported as such.
- The model's written output at the second part's places. It is a plain noon (share 0.5 or more) at 150 of the 300 places of the first set and at 369 of the 817 of the second, with few in between (10 and 12 places between 0.0296 and 0.5).
- No teacher's label, because none exists.

## 8. What this cannot show

- Whether the model is better than a teacher. A teacher's label is what "right" means here, so the model can at most agree with a teacher as well as another teacher does.
- Anything about a held clear noon in other words before the teachers have labelled some. N saw held clear noons in one word, after one vowel, from 30 people.
- Whether the pre-labels hold for readers, microphones and riwayat that are not in these sets.

## 9. Commands

```
python scripts/ikhfa/prelabel.py fit TABLES                                   # done before this file was pushed
python scripts/ikhfa/prelabel.py sealed TABLES scripts/ikhfa/results/prelabel_sealed.json
python scripts/ikhfa/sites.py MODEL CACHE CERTIFIED_LIST.json AUDIO SITES     # certified readings of the set's verses
python scripts/ikhfa/nasal_layer.py MODEL AUDIO SITES LAYER.npz               # layer 4 over each placed nasal
python scripts/ikhfa/prelabel.py certified scripts/ikhfa/results/prelabel_certified.json LAYER.npz
python scripts/ikhfa/prelabel.py places KIT/_analyst/PRIVATE_key.csv PRELABELS.csv KIT_LAYER.npz
python scripts/ikhfa/prelabel.py anta TABLES ANTA_KIT/_analyst/PRIVATE_key.csv PRELABELS_anta.csv
```
