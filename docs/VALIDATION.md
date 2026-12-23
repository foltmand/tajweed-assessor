# Validation

Every number below comes from an actual run. Nothing is estimated.

**Bottom line (ghunnah of the doubled noon on QDAT2, 17 Dec 2026).** Full report: [`GHUNNAH_QDAT2.md`](GHUNNAH_QDAT2.md). Rules pushed before the module judged a clip: [`GHUNNAH_QDAT2_PROTOCOL.md`](GHUNNAH_QDAT2_PROTOCOL.md).
- **On eleven ayat the module had never seen, a flag is still right.** 4,227 learner clips from QDAT2 (169 readers by name, 1,907 clips labelled as lacking the ghunnah), teacher mode, scored once: 133 of the 135 flagged clips carry the error label (98.5%, 95 to 100). The two others are one child's takes of 114:6, flagged at the second of its two doubled noons, with one label for the clip. Nobody has listened to them.
- **Flags alone find 7% of the errors, and flags with "unsure" 70% (65 to 75).** The line set beforehand was 80%, and on QDAT's 5:109 the module reaches 88%. The other three lines hold: the flags are right, 3.0% of the correct clips get a flag or a note (line: at most 10%), and the measured length separates the labels with AUC 0.947 (line: 0.90).
- **Where the misses are.** Of the 572 missed errors, 381 have a nasal of middling length (0.53 s, between 0.33 s for the usual error and 0.76 s for the usual correct reading). 103 are in recordings the module could not follow: 103 of the 113 such recordings are errors by the label. 88 are in recordings that stop inside the last word of the ayah: the module then drops the whole word and the doubled noon in it (162 clips, among them a fifth of the clips of 114:5).
- **The module was not changed by this test.** The dataset shows no licence and its tables hold readers' names, so the repository has the scripts and the counts only.

**Bottom line (held clear noon in «أَنتَ», 16 Dec 2026).** Full report: [`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md). Rules pushed before any fitting: [`IKHFA_HELD_NOON_PROTOCOL.md`](IKHFA_HELD_NOON_PROTOCOL.md).
- **A clear noon held as long as an ikhfa differs from a hidden noon in the sound, but not by enough to flag it.** On a sealed third of the QDAT speakers, scored once: AUC 0.83 (0.67 to 0.95) from acoustic measures and 0.94 (0.85 to 1.00) from layer 4 of the model's encoder. At the safety margin set beforehand the score finds 0 of 15 held clear noons, so the module does not report it.
- **The short clear noon in this word is now a flag.** A new rule in teacher mode reads the model's plain-noon share over the nasal, with a limit set from certified readings of this word only. Sealed speakers: 8 of 8 "unsure" short clear noons become flags, and no flag on 22 certified readings. The 35 reserve reciters of test 2, opened once for this and so used up for 5:109: no flag of any kind on the 30 readings that could be cut. On all of QDAT the ikhfa errors that are flagged go from 32% to 56%. Flags plus "unsure" stay at 68%.
- **Two clips that QDAT calls correct are now flagged for ikhfa (2 of 804).** No teacher has listened to them. Until one has, "no false flag on the three labelled rules" below no longer holds for ikhfa.
- **About 3% (0 to 14) of the ikhfa errors still missed look like correct readings.** The rest sound different from a hidden noon. But nothing measured follows QDAT's own split of the held clear noon into speakers marked wrong and speakers marked correct (AUC 0.60, 0.38 to 0.82).
- **Closing the gap needs the model trained on learner clips labelled by kind.** A classifier on top of the frozen model stops at AUC 0.94 whether it sees 5 labelled people a side or all of them.
- **QDAT lists 8 people under two or three speaker ids, with the same recordings** (210 of its 1,505 clips are copies of another clip). The speaker splits and speaker bootstraps of QDAT further down this report did not know that.
- **A blind set of this word for two teachers is ready** (199 clips, see "Human checks"). No labels yet, so no kappa.

**Bottom line (test 2, 15 Dec 2026)**
- **Zero false flags again, on new people from another site.** 30 Hafs reciters from mp3quran.net, drawn by lot from 65 who had never been used, × the 16 evaluation ayat: 360 recordings, tested once under rules that were pushed before any of their audio was downloaded ([`TEST2_PROTOCOL.md`](TEST2_PROTOCOL.md)). The system as delivered in round 5 gives **0 flags in teacher mode and 0 in learner mode**. The fixed system gives 0 and 0.
- **Both tests together, system as delivered:** 0 flags on the planned ayat in 679 recordings of 50 reciters who were never used for tuning. 95% upper bounds: 0.44% of recordings, 5.8% of reciters.
- **Outside the planned ayat the delivered system has one flag, and the fixed system has none.** Ibrahim Al-Asiri 2:1 «الٓمٓ», teacher mode: the same alignment error at a six-count madd as in the first test. The step that was added for it before this test, on other reciters' recordings, holds it back. «الٓمٓ» is the delivered system's weak spot: 2 flags in 46 recordings of 2:1 over the two tests.
- **Fewer unchecked words.** On all 654 clips the delivered system reports 13 words as not found and cannot follow 3 recordings. The fixed system: 10 and 1. Every word that remains is missing from the clip itself, or cut off in it, because the cut fell inside the ayah.
- **What the test does not cover.** A quarter of the planned ayat (120 of 480) could not be cut because the reciter joins them to their neighbours. Recall is not measured by this test. No person has listened to anything.

**After test 2 (16 Dec 2026)**
- **The ikhfa errors that are still missed are mostly one kind: a clear noon held as long as an ikhfa.** Length cannot see it, the model writes it as a hidden noon, and QDAT's own label calls it correct for almost half of the speakers who read it. Two human annotations of the same clips agree at kappa 0.67, and the module with "unsure" agrees with QDAT's label at 0.66 (section "Ikhfa: which errors are missed").
- **QDAT's gender code was read the wrong way round until now** (0 is female). The names in one line of this report were swapped. No flag, no "unsure" and no measured length depends on it.

**Bottom line (round 5, 15 Dec 2026)**
- **Zero false flags on certified reciters the system had never seen.** 20 EveryAyah reciters that were never used for tuning × the 16 evaluation ayat (319 recordings), tested once with code and tables frozen beforehand: **0 flags in teacher mode and 0 in learner mode.** The round 3 code gives 459 and 120 on the same recordings, round 4 gave 11 and 5.
- **Recall is not kept by confident flags alone.** On QDAT's three labelled rules, with no false flag on any of the 161 speakers, confident flags find 44% of the separated-madd errors, 11% of the ghunnah errors and 30% of the ikhfa errors. Round 3 found 63%, 87% and 66%, with false flags. Counting the new "unsure" output as found gives 72%, 84% and 67%: higher than round 3 for separated madd, level for ikhfa, 3 points lower for ghunnah.
- **Zero in this test is not zero in general.** One teacher-mode flag appears outside the planned test set (a held-out reciter's 2:1, an alignment error). With 0 of 20 reciters flagged, the 95% upper bound is still 14% of reciters.
- **In 8 of the 316 judged test recordings one word was not checked.** The system reported a word as not found although there is speech where it belongs (7 times the last word of the ayah). Found after the test. With those words put back and judged with the frozen tables, the planned test still gives 0 flags in both modes, and the wider set gives a second teacher-mode flag, again an alignment error (section 7).
- **Boundary error: 45 ms as the aligner gives it, 24 ms with the correction** (mean, on 143 windows with 1,306 boundaries marked after the correction was frozen). Within 20 ms: 27% and 61%.
- **Three kinds of rule lost their acoustic check.** The round 3 measures for heavy and light letters, for qalqalah and for the presence of a nasal sound caused 38 of the 62 audited false flags, and no replacement passed. These rules now get only "unsure" notes from the second detector, and their recall is unmeasured.
- **No person has checked anything yet.** The 62 flags and all 200 gold windows were judged from spectrograms by Claude, which cannot listen. Kappa needs two teachers' labels: the blind set is ready (see "Human checks").

## Test 2: 30 new reciters from another site

The rules of this test are in [`TEST2_PROTOCOL.md`](TEST2_PROTOCOL.md), pushed as commit `8992b47` before any recording of the test reciters was downloaded. The scripts are in [`scripts/test2/`](../scripts/test2/). Nothing in the protocol had to be done differently: every file downloaded, no script was repaired, and the test ran once (15 Dec 2026, 20:07 to 20:32 UTC).

### 1. What was tested
- **Source.** mp3quran.net publishes whole-surah recordings with the start and end time of every ayah. 65 reciters there read Hafs in their murattal recording and had never been used. 30 were drawn by lot for the test, and 35 stay in reserve, unopened, for a later test. (16 Dec: the reserve's readings of 5:109 were opened once, for the held-noon study at the top of this report. Nothing else of theirs has been analysed.)
- **System A** is round 5 as delivered (commit `6cadedb`). **System B** (commit `d9b99ff`) adds two changes, built only on recordings that were already used:
  - *A recording is read again when its first or last word is missed.* The model does not hear the first or last word of a recording that is cut right at the speech. The recording is then read again with 0.24 s and 0.48 s of silence added at both ends, and the second reading is kept if it finds more of the ayah's words. A recording whose first and last words were found is never read twice.
  - *A length flag has to hold wherever a loose boundary is.* On a very long vowel the model writes its madd letters within the first second and nothing until the next consonant. The aligner puts the boundary somewhere in that blank stretch. A length flag at such a boundary now stands only if it holds at the most favourable place in the stretch. Otherwise it becomes "unsure". No boundary and no measured length changes.
- **Norms and settings** are the same file in both systems. Route `unknown`, both modes, as in the first held-out test.

### 2. The clips
- 30 reciters × 28 ayat = 840 ayat. The cutting rule (site times plus sound level, no aligner) produced **654 clips, 71 minutes**. 185 ayat have no pause at one end, because the reciter joins them to their neighbours, and one cut was shorter than 0.2 s. These 186 are not tested.
- **Planned test: 360 clips** of the 480 planned ayat, from all 30 reciters (2 to 16 clips each, 6 reciters with 5 or fewer). Wider set: all 654 clips.
- 231 clips (90 of the planned ones) are **clear**: both ends in a pause below −20 dB of at least 0.30 s, or at the file's edge.
- 131 clips (97 of the planned ones) have an end at the weakest pause level, −10 dB. Section 5 shows what that costs.
- The recordings are stereo MP3 at five sample rates from 22.05 to 48 kHz.

### 3. Result

Flags are confident flags. Every flag on these reciters counts as false.

| | Clips | A teacher | A learner | B teacher | B learner |
|---|---|---|---|---|---|
| **Planned test: 16 evaluation ayat (the primary outcome)** | **360, 30 reciters** | **0 flags**, 165 unsure | **0 flags**, 78 unsure | **0 flags**, 166 unsure | **0 flags**, 78 unsure |
| Wider set: all 28 ayat | 654, 30 reciters | 1 flag, 368 unsure | 0 flags, 184 unsure | 0 flags, 372 unsure | 0 flags, 184 unsure |
| Planned test, clear clips only | 90, 14 reciters | 0 flags, 39 unsure | 0 flags, 12 unsure | 0 flags, 39 unsure | 0 flags, 12 unsure |
| Wider set, clear clips only | 231, 26 reciters | 0 flags, 141 unsure | 0 flags, 81 unsure | 0 flags, 141 unsure | 0 flags, 81 unsure |
| Wider set, system B with the loose-boundary step off | 654 | | | 1 flag, 371 unsure | 0 flags, 184 unsure |

| | A | B |
|---|---|---|
| Planned test: words not found / recordings not followed | 10 of 1,687 / 0 | 8 of 1,687 / 0 |
| Wider set: words not found / recordings not followed | 13 of 3,328 / 3 | 10 of 3,330 / 1 |
| Clear clips (231): words not found / recordings not followed | 0 / 0 | 0 / 0 |
| Recordings where a second reading with silence was kept | | 5 (of 13 read again) |

- **The target of zero flags on the planned test is met by both systems.**
- **How much zero proves.** 0 flags in 360 recordings bounds the rate at 0.83% of recordings (95%), and 0 flagged of 30 reciters bounds it at 9.5% of reciters. With the first held-out test, for system A: 0 in 679 recordings (0.44%) and 0 of 50 reciters (5.8%). On the 90 clear planned clips alone the bound is 3.3% of recordings.
- **System B stays.** The rule set beforehand: B must have no more flags than A on either set in either mode, and no more words not found plus recordings not followed on the planned test. It has 0 against 0 and 0 against 1 flags, and 8 against 10 words.
- **The two systems differ on 6 clips only:** the 5 where a second reading was kept, and the one with the flag below. On the other 648 clips they give the same result, entry for entry.

### 4. The one flag
System A, teacher mode, wider set: **Ibrahim Al-Asiri 2:1 «الٓمٓ»**, the merged meem between lām and mīm reported as too long (3.44 s).

The spectrogram (`audit/ibrahim-asiri_002001_clip.png` in the results folder) shows the vowel of lām, with all its formants, held from 0.21 s to about 3.44 s. There the energy above 1 kHz drops by about 10 dB and the nasal begins. It lasts about one second. The model wrote the letters of the madd before 1.12 s and then nothing until 3.44 s, where it wrote the meem. The aligner put the boundary at the start of that blank stretch, at 1.13 s. So the madd was measured as 0.92 s and the nasal as 3.44 s, when they are about 3.2 s and 1 s.

**Cause: alignment.** It is the error of the first test (al-Qatami 2:1, Hani ar-Rifaʿi 1:7) seen from the other side: there the shortened vowel was flagged, here the lengthened consonant after it. System B knows that this boundary lies somewhere between 1.12 and 3.44 s. At its shortest the nasal is 1.13 s, which is no error, so B lists it as "unsure". The count for system A stands: 1 flag.

Over both tests system A flagged «الٓمٓ» in 2 of 46 recordings of 2:1, and nothing else in 1,213 recordings.

### 5. Words not found, and what the cutting rule got wrong
System B still reports 10 words as not found (in 9 clips) and cannot follow 1 recording. Each was checked against what the model heard and against the spectrogram of the surah recording around the clip (`audit/words_not_found_1.png`, `_2.png`):

- **In all 9 clips the words are not in the clip.** The cut fell inside the ayah, so the clip starts after its first word or two (5 clips) or ends before its last (4 clips). In one of them (Hasan Saleh 114:5) the last word is there except for its final consonant, and the system drops the whole word.
- **The recording that cannot be followed** (Ahmad Al Nufais 1:1) is 0.47 s long: the site's times for that ayah are wrong.
- **Why the cuts were wrong.** All of these ends are at the weakest level of the cutting rule: 0.15 s below −10 dB. In fast recitation with no pause between ayat, the closure of a consonant or a quiet fricative passes for such a pause. The rule should have left these ayat uncut. This is a fault of the cutting rule written for this test, not of the module. The module's answer to a clip with a missing word was "not found", and no flag.
- **What the fix in system B did.** It read 13 recordings again and kept the second reading for 5. Two one-word recordings of «الٓمٓ» that system A could not follow at all are now followed and judged (Abdulrahman Al-Majed, Anas Alemadi). In three others one more word at the start of the clip is found. No clip with a clear pause at both ends had a missing word in either system.

### 6. "Unsure" on the new reciters
- 0.46 per recording in teacher mode and 0.22 in learner mode on the planned test. The first held-out test gave 0.51 and 0.29.
- By reciter, teacher mode, planned test: from 0 in 16 clips (Ahmed Al-trabulsi) to 14 in 13 clips (Khalid Al-Jileel).
- Most common, teacher mode: a short vowel held long (27), a short separated madd (25), a ghunnah on the long side (14), an ikhfa on the short side (12), a doubled consonant not clearly long (12), letter checks (12), a natural madd on the short side (12).

### 7. Two looks after the test
Nothing was tuned on these recordings. Both were computed once, to describe them.

- **The strict Shatibiyyah route for every reader** gives 14 teacher-mode flags on the planned test: a separated madd read short in 5:109 by 10 of the 28 reciters who have that clip. Learner mode: 0. The first test gave the same picture (10 of 20 reciters). With route `unknown` these are "unsure".
- **Smaller margins.** The frozen margin is 1.5 spreads beyond every certified value. At 1.0 the planned test and the wider set still give 0 flags. At 0.5: 1 flag on the planned test in each mode, 3 and 1 on the wider set. With no margin: 5 flags in 2 recordings of 2 reciters on the planned test, and 11 in 8 recordings of 5 reciters on the wider set in teacher mode. So 2 of the 30 new reciters on the planned ayat, and 5 on all 28, produce a value outside everything the 21 tuning reciters did. The margin is what keeps them from being flagged.

### 8. What this test does not show
- **Recall.** A system that never flags passes this test. System B's QDAT numbers (0.441 / 0.118 / 0.315 by flags, 0.724 / 0.875 / 0.678 with "unsure") were measured on clips that were already used.
- **Joined recitation.** 22% of the ayat could not be cut. Reciters who join most ayat are thin in the test: Abdul Aziz Al-Ahmad has 2 planned clips.
- **Clean edges.** A fifth of the clips end at a weak pause, and at least 10 of them have lost part of a word (the 9 of section 5, and Al-Asiri's 2:1, which starts inside «الٓمٓ»'s "alif"). The clear clips do not have this problem, but they are 90 planned recordings from 14 reciters.
- **The aligner's error is held back, not repaired.** At a loose boundary the two lengths stay wrong. System B only declines to flag them, so a real error at such a place is "unsure" at most.
- **Certification** rests on how the site presents its reciters.
- **Listening.** The flag and the clips with missing words were judged from spectrograms and from what the model heard.
- These 30 reciters are now used. The next clean test can draw on the 35 in reserve.

Raw outputs: `validation-results/test2/` in the project files (logs, tables, clip lists, audit pictures, scripts).

## Ikhfa: which errors are missed (a look at data on hand, 16 Dec 2026)

Nothing in the module was changed for this section and nothing was tuned. It asks what kind of ikhfa error the module misses on QDAT. The question it ends on, whether the difference is in the sound, was then tested on sealed speakers: [`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md). The module's verdicts in this section are from before the plain-noon rule for «أَنتَ».

**A second annotation of the same recordings.** The authors of the muaalem model re-annotated one clip of each QDAT speaker, sound by sound ([`obadx/qdat_bench`](https://huggingface.co/datasets/obadx/qdat_bench), 159 clips, one annotator; [paper](https://arxiv.org/abs/2509.00094)). Their transcript says whether the noon of «أَنتَ» was hidden (ں) or a clear noon (ن), and for how long it was held. Matched clip by clip to QDAT's own label and to this module's verdict (system B, teacher mode):

| What the second annotator heard | Clips | QDAT: wrong / correct | Module: flag / unsure / nothing | Measured nasal (median) |
|---|---|---|---|---|
| clear noon, short | 48 | 48 / 0 | 26 / 21 / 1 | 0.22 s |
| clear noon, held | 46 | 25 / 21 | 0 / 10 / 36 | 0.65 s |
| hidden noon (ikhfa) | 65 | 5 / 60 | 0 / 0 / 65 | 0.75 s |

- **The short clear noon is found**, 47 times in 48, though 21 of those are only "unsure".
- **The held clear noon is missed.** It lasts as long as a correct ikhfa, so its length says nothing, and the model writes it as a hidden noon.
- **QDAT's own label is split on the held clear noon**: wrong in 25 of these clips, correct in 21. QDAT's ikhfa label is the same on every clip for 151 of the 161 speakers. Taking each speaker's kind from the one annotated clip, the 221 labelled errors that the module does not mention come from speakers who hold a clear noon (151), from speakers whom the second annotator heard reading a correct ikhfa (39) and from speakers with a short clear noon (31).
- **How far two people agree is the ceiling.** QDAT's label and the second annotation agree on 133 of 159 clips, kappa 0.67 (95% interval 0.55 to 0.78). The module, counting "unsure", agrees with QDAT's label at kappa 0.66, and with the second annotation at 0.56. Against QDAT's yes/no label there is little left to gain for ikhfa. What is left is turning "unsure" into flags, and the held clear noon, on which the label itself is not consistent.
- **The model's authors report the same.** On these 159 clips their model finds 47% of the clear noons with no false alarm, F1 0.45 for ikhfa. They put it down to "the acoustic similarity between Ikhfaa and clear noon pronunciation", which "affects both human perception and automated detection". The model was trained on expert reciters only.
- **A lead for the short clear noon.** The model's plain-noon share in the nasal, P(ن) / (P(ن) + P(ں)), is 0.015 or less for all 35 certified reciters measured in this word, and higher for 46 of the 48 short clear noons (median 0.97). The check that was switched off in round 3 used one limit for every letter after the noon. A limit for noon before ta alone has not been tested on unseen reciters. For the held clear noon the share is about 0.002 at most, inside the certified range.
- **Published accuracies on QDAT do not settle it.** Two classifiers report 96% and 97% for ikhfa ([2305.06429](https://arxiv.org/abs/2305.06429), [2503.23470](https://arxiv.org/abs/2503.23470)). They split the recordings 90/10 and 80/20, and neither paper says that speakers were kept apart. With one label per speaker, such a split can be scored by recognising the voice.
- **Limits.** One annotator, one clip per speaker, and nothing was listened to here. Extending a speaker's kind to their other clips assumes they read the word the same way each time. The plain-noon numbers are on recordings already used for other choices. Tables and script: `validation-results/ikhfa-kinds/` in the project files.

**Correction: QDAT's gender code.** Code 0 is female and code 1 is male. One clip per speaker has a median voice pitch of 223 Hz for code 0 and 149 Hz for code 1, and qdat_bench names them so. Earlier versions of this report and of `validation/qdat.py` had the two the other way round. Two things follow:
- The per-gender line in round 5, section 8, had its names swapped. It is corrected, and its numbers are unchanged. More women than men in QDAT hold a clear noon (39 of 120 annotated clips against 7 of 39), which goes with the lower ikhfa recall for women (0.60 against 0.77).
- The formant ceiling on QDAT was set for the wrong gender. It feeds only the F2 and A1-P0 measures, which give no verdict since round 5. Reading one clip of each of the 161 speakers with either ceiling changes no flag and no "unsure" in either mode, and no measured length. QDAT numbers of rounds 1 to 3 that used F2 or A1-P0 were computed with the ceilings swapped and were not re-run.

## Round 5: zero false flags, with an "unsure" output

### 1. The 62 false flags, one cause each
Round 3 gave 59 teacher-mode and 3 learner-mode flags on 8 reciters × the 16 evaluation ayat. Each was drawn as a Parselmouth spectrogram with formant tracks, intensity, low-band energy and the aligner's segments, read next to its measurements, and given one cause. The table of all 62 is in [`FLAG_AUDIT.md`](FLAG_AUDIT.md).

| Cause | Teacher | Learner | What it was |
|---|---|---|---|
| measurement | 41 | 3 | qalqalah burst and echo (18 + 3), F2 for heavy and light letters (11), nasal murmur and A1-P0 for ikhfa (6), the short-vowel harakah unit applied to held sounds (6) |
| permitted variant | 13 | 0 | madd before a pause read between two of the permitted lengths (10), a stop inside the ayah that turns «لَنَآ» into a natural madd (3) |
| alignment | 4 | 0 | a phrase repeated after a stop (2), a segment running into the pause (1), a vowel-to-nasal boundary 80 ms late (1) |
| rule | 1 | 0 | upper limit on ghunnah tighter than what a certified reciter does |

With the final system, none of the 62 places gives a flag or an "unsure" note (the 8 reciters × 16 ayat, each reciter left out of the pools in turn: 0 flags, 18 unsure in teacher mode, 12 in learner mode).

### 2. Fixes at the source
**Alignment.**
- *Reading plan* (`reading.py`). Before anything is aligned, the recording is cut at its pauses into breath groups, and each group's heard script is matched to the ayah. A stopped word is judged in its waqf form and the next in its ibtida form. A phrase read twice is judged on its last reading. Speech that is not the ayah (istiʿadha, basmala, «صدق الله العظيم») is left out. A pause inside a word (the long closure of a doubled stop, as in «تَزَكَّىٰ») is not a stop. Each breath group is aligned on its own audio, so no sound can extend into a pause.
- *Boundary correction* (`align/refine.py`, tables in `data/muaalem_boundaries.json`). The CTC model places a boundary to the nearest 40 ms frame, and late by about 32 ms. Each boundary is shifted by the bias of its class pair and moved to the strongest acoustic landmark nearby. The tail of a held vowel that the model gives to the next consonant is given back to the vowel.
- *Loader* (found after the test, see section 7). Files with the two channels in opposite phase are read as their difference.

**Measurement.**
- *Pooled norms* (`norms.py`, `data/muaalem_norms.json`). Round 3 compared a value with the 7 other reciters who read the same word. A new certified reciter falls outside the range of 7 others one time in four on every measure, by chance alone. Now every instance of a rule read by the 21 tuning reciters in the 64 tuning ayat goes into one pool per rule family and context (47 pools, up to 19,112 values, 1,344 recordings). A value is **flagged** only when it lies beyond every certified value by 1.5 spreads and beyond the median by 3.5 spreads. It is **unsure** when it lies in the outer band of what certified reciters do. Pools under 30 values or 5 reciters cannot flag.
- *Lengths* are measured in seconds from corrected boundaries. How they are scaled to the reader's tempo is in section 4.
- *Withdrawn measures.* F2 (heavy and light letters), burst prominence and echo length (qalqalah), and the murmur index and A1-P0 (presence of nasality) are no longer used for a verdict. The audit shows why each fails: F1 and F2 merge after a heavy letter and the formant tracker jumps, the echo of a strong qalqalah is louder than its burst, the nasal energy of a high voice sits above the fixed 400 Hz band. Nothing was found that separates these on certified reciters, so the rules are left to the second detector, as "unsure" only.

**Permitted variants.**
- *Madd before a pause*: one pooled range covering everything certified reciters do there (2 to 6 counts), with no gaps between 2, 4 and 6.
- *Stops*: any word may be stopped on. The reading plan finds the stops, so the waqf form is judged and no rule links two words across a stop. Lengthening at the end of a word is at most "unsure".
- *Route of the separated madd*: see section 5.

**Rule.** A long sound is flagged only beyond every certified value by the margin, so a long melodic ghunnah is no longer an error.

### 3. Gold boundaries and boundary error
200 two-second windows were drawn from the recordings (tuning reciters, held-out reciters and QDAT learners) with numbered acoustic landmarks. **Claude marked all 200 from spectrograms and band-energy contours, not by ear.** Of 1,976 phone ends, 172 could not be placed and 1,804 were marked: 1,306 as sure and 498 as unsure. The correction was fitted on the tuning-reciter windows among the first 57 (31 windows, 244 boundaries) and frozen. The other 143 windows were marked afterwards and are the test set (88 tuning-reciter, 28 held-out and 27 QDAT windows; 4 of them hold no boundary that could be placed).

| Test set: 143 windows, 1,306 boundaries | Median | Mean | 90th pct | Within 20 ms | Within 40 ms | Bias (median signed error) |
|---|---|---|---|---|---|---|
| CTC aligner as is | 36.5 ms | 45.2 ms | 88.6 ms | 27% | 56% | +34.2 ms (late) |
| With the frozen correction (1,302 scored) | 5.0 ms | 23.8 ms | 65.0 ms | 61% | 75% | 0.0 ms |
| The same, marks made with confidence only (928) | 5.0 ms | 17.7 ms | 55.0 ms | 70% | 81% | 0.0 ms |

| Mean error by kind of recording | Boundaries | CTC aligner as is | With the frozen correction |
|---|---|---|---|
| Tuning reciters | 811 (807 scored with the correction) | 45.7 ms | 22.8 ms |
| Held-out reciters | 244 | 52.3 ms | 27.6 ms |
| QDAT learners | 251 | 36.8 ms | 23.6 ms |

The correction was fitted on tuning reciters only and it carries over to unseen reciters and to learners: 61% to 62% of boundaries within 20 ms in all three groups. The first 57 test windows, which an earlier version of this page reported, gave 41.7 ms and 21.9 ms. The 86 marked after that gave 47.6 ms and 25.5 ms.

4 boundaries in one window (Abdullah Matroud 87:11) could not be scored with the correction, because the reading plan left a word out there. That gap is described in section 7.

**Would more marks help?** Once all 200 windows were marked, the correction was fitted again on every tuning-reciter window (115 windows, 1,053 boundaries, against 244 for the frozen table) and scored on the 54 held-out-reciter and QDAT windows of the test set (495 boundaries), which neither fit saw. Mean error 24.4 ms against 25.6 ms for the frozen table, and 64% within 20 ms against 61%. The gain is about 1 ms, so the frozen table was kept. What is left is mostly large misses (the 90th percentile stays at 63 to 64 ms), and a table of shifts cannot fix those.

Cautions: the marks sit on the same kind of landmark the correction snaps to, so the median flatters it and the mean and 90th percentile are the fairer figures. Marked the same way, 135 boundaries in 9 TIMIT sentences with published hand labels came out at a median of 6 ms, a mean of 13.5 ms and 78% within 20 ms, which is the accuracy of the marking itself. A phonetician has not marked the set. The kit for one is in the project files.

### 4. Normalising to the reader's own harakah
A reader's tempo is their median short-vowel length in the recording (shrunk towards the pool tempo when the recording has few short vowels). Three scales were compared on the final measurements: how alike they make the 21 certified reciters, and how well they separate QDAT's errors from its correct readings.

| Rule | Scale | Spread among reciters (SD of log value) | QDAT: AUC, error vs correct |
|---|---|---|---|
| separated madd | plain seconds | 0.304 | 0.955 |
| | own harakah (short vowels) | 0.323 | 0.902 |
| | own natural madd | 0.338 | 0.910 |
| ghunnah of a doubled noon or meem | plain seconds | 0.321 | 0.961 |
| | own harakah | 0.328 | 0.742 |
| | own natural madd | 0.317 | 0.843 |
| ikhfa | plain seconds | 0.292 | 0.858 |
| | own harakah | 0.330 | 0.805 |
| | own natural madd | 0.343 | 0.814 |

Dividing a held sound by the reader's harakah does not make certified reciters more alike, and it separates learners' errors worse. Reciters who read fast shorten a ghunnah far less than their short vowels (fitted elasticity 0.4 to 0.7, against 1.0 to 1.5 for short vowels, the natural madd and doubled consonants). Dividing by the short vowel is what flagged Husary's ghunnah in round 3. So:
- **Sounds that follow the tempo** (short vowels, the natural madd and its kin, doubled consonants) **are judged in the reader's own harakah.**
- **Held sounds** (ghunnah, ikhfa, every long madd, anything held into a pause) **are judged in plain seconds on the short side.** On the long side a slow reader gets room in proportion to their tempo.

The pool's tempo runs from 79 to 267 ms per harakah. A reader faster than every reciter in it can still be flagged on a held sound.

### 5. Permitted variants: the route of the separated madd
About 16 of the 37 EveryAyah reciters read the separated madd short (qasr, by the Tayyibah routes), and some switch between recordings: Nabil ar-Rifaʿi reads it at about 4 counts in surahs 1 and 2 and short in 87:4. A recording cannot say which route its reader follows. `route` now has three settings:
- `shatibiyyah` (the default): a short separated madd is an error. Learners are judged this way.
- `qasr_munfasil`: the reader declares the short route.
- `unknown`: the route is not declared. A short separated madd is at most "unsure", marked as the variant, with a note in the report. The certified reciters are tested this way.

### 6. Confidence and "unsure"
Every finding carries `p_reciters`: the share of certified-reciter values at least as extreme. For the three rules with teacher-labelled learner recordings (QDAT) it also carries `confidence`, the probability that a teacher marks it wrong, from isotonic curves of the pool z-score fitted on QDAT (`confidence.py`).

Where the second detector (the phoneme script) reports the same short-side fault, half the margin is enough to flag (0.75 spreads). This applies only to the three labelled rules, where QDAT shows that such an agreement is a real error. It was fixed before the test: on the 21 tuning reciters and the 4 other-style sets it gives 0 flags at every margin down to 0.

Reliability on QDAT, 5 folds of whole speakers (4,438 instances, 160 speakers):

| Predicted | 0–0.05 | 0.05–0.10 | 0.10–0.20 | 0.20–0.40 | 0.40–0.60 | 0.60–0.80 | 0.80–0.90 | 0.90–0.95 | 0.95–1.00 |
|---|---|---|---|---|---|---|---|---|---|
| Observed error rate | 0.026 | 0.083 | 0.167 | 0.225 | 0.534 | 0.776 | 0.752 | 0.903 | 0.994 |

Brier score 0.088 (0.229 for always saying the error rate), mean gap 0.021. By verdict, mean confidence against observed error rate: flags 0.98 to 0.99 against 1.00, unsure 0.75 to 0.89 against 0.75 to 0.92, passes 0.04 to 0.23 against 0.03 to 0.22. These probabilities describe learners like QDAT's (one passage, 161 speakers).

`p_reciters` checked on the held-out reciters (9,867 values): 1.4% of values have p ≤ 0.01 on the short side and 0.7% on the long side, 7.4% and 4.1% at 0.05, 14.9% and 7.4% at 0.10. It is on target on the long side and about 1.5 times optimistic on the short side, because several held-out reciters read faster than the pool.

### 7. Protocol and results on certified reciters
- **Tuning pool: 21 reciters.** The 17 of round 4, plus 4 added after a rehearsal (below). All norms, thresholds and curves come from them (and, for the confidence curves, from QDAT).
- **Rehearsal** on recordings outside both sets: 4 more reciters and 4 other-style sets of tuning reciters (Abdul Basit mujawwad, Husary mujawwad, Minshawi mujawwad, Husary muʿallim), 640 recordings. It gave 7 teacher-mode and 6 learner-mode flags from two causes: the long closure of a doubled stop read as a pause (alignment), and a reciter who shortens the separated madd in one surah only (permitted variant). Both were fixed (the closure check in the reading plan, and `route="unknown"`). The 4 reciters then joined the pool.
- **Freeze.** Code, norms and thresholds were committed as `224afa2` before any held-out recording was judged.
- **Held-out test, run once.** 20 reciters never used for anything above.

| Certified reciters, route not known | Recordings | Teacher flags | Teacher unsure | Learner flags | Learner unsure |
|---|---|---|---|---|---|
| 21 tuning reciters × 80 ayat, each left out of the pools in turn | 1,680 (1 unassessable) | 0 | 483 | 0 | 260 |
| 4 other-style sets × 80 ayat | 320 (3 unassessable) | 0 | 121 | 0 | 45 |
| **Held-out: 20 reciters × 16 evaluation ayat, as run** | **319 (19 unassessable)** | **0** | **156** | **0** | **88** |
| Held-out, after the loader fix | 319 (3 unassessable) | 0 | 162 | 0 | 93 |
| Held-out, all 28 ayat (not the planned test), after the loader fix | 559 (3 unassessable) | 1 | 335 | 0 | 182 |
| Held-out, evaluation ayat, with the words that were not found put back (after the fact, see below) | 319 (3 unassessable) | 0 | 165 | 0 | 97 |
| Held-out, all 28 ayat, with the words that were not found put back | 559 (3 unassessable) | 2 | 337 | 0 | 187 |

- **The loader fix.** 16 of the 19 unassessable recordings were one reciter (Juhaynee). After the test his files, and one of Jibreel's, were found to be stereo with the channels in opposite phase, so the mono mix was close to silence. This is also why round 4 called him unrecognisable. `load_audio` now reads such files as the difference of the channels (commit `efc558a`). No other loader output changed (checked on 2,559 files), and judging was not touched. His 16 recordings, judged for the first time, give 0 flags. Of the 3 recordings still declined, one file does not hold its ayah, one is missing a word, and in one the heard script differs from the ayah by a third.
- **The one flag outside the planned set.** Nasser al-Qatami 2:1 «الٓمٓ», madd lazim too short, teacher mode. The spectrogram shows his /iː/ of mīm lasting about 2.9 s. The aligner ended it after 1.0 s and gave the rest to the /m/, because his long vowel is nasalised. It is an alignment error and it is not fixed: the held-out set has been used, so a fix now could not be tested cleanly.
- **Words the system did not find** (seen after the test, through the gold marks). When the last word of a breath group is heard only in part, the reading plan hands it to the next breath group. At the end of a recording there is no next group. The word is then reported as "not found in the recording" and is not judged, and the word before it is judged as if the reader had stopped there, with the missing word's audio attached to its last sound.
  - *How often.* Held-out test: 8 of 1,439 words (0.6%), in 8 of the 316 judged recordings. 7 of the 8 are the last word of the ayah, for example «ٱلنَّاسِ» in 114:1 for four reciters. Held-out, all 28 ayat: 12 of 2,739 words. The 21 tuning reciters' 1,680 recordings: 21 words in 20 recordings, 11 of them among the recordings the norms were built from. The sound is there: in every one of these recordings the stretch where the word belongs holds 0.3 to 6.9 s of sound at the recording's normal speech level (`logs/words_in_audio.log`).
  - *What was done.* The frozen system was not changed, because the held-out reciters have been used and a change could not be tested cleanly. As a check after the fact, the words were put back into the plan and those recordings were judged again with the frozen tables (`scripts/forced_plan.py` in the results folder). The planned test still gives **0 flags in both modes**, with 3 more "unsure" notes in teacher mode and 4 in learner mode. The tuning reciters, each left out of the pools in turn, give 0 flags both ways.
  - *One more flag on the wider set.* Hani ar-Rifaʿi 1:7 «ٱلضَّآلِّينَ», madd lazim too short at 1.05 s, teacher mode. The spectrogram shows the vowel held until about 9.9 s, which is 1.9 s and inside the certified range. The aligner ended it at 9.03 s and gave the rest to the /l/. It is the same kind of alignment error as al-Qatami's above: the aligner ends a six-count madd early.
  - *Effect on the norms.* With the 11 tuning recordings re-planned, 19 of the 47 pools change, 17 of them by under 1%. The two pools for a doubled consonant before a pause change materially: their long-side flag limit falls from 2.6 s to 1.3 s, because their largest value (1.5 s) came from a recording with a word that was not found.
  - *For a user* this means a wrong "stopped after …" note and one unchecked word in about 1 to 3 recordings in 100. The fix is to confirm by forced alignment that a word is absent before dropping it. Testing it needs new certified audio.
- **Strict Shatibiyyah for every reciter**: 15 teacher-mode flags on the evaluation ayat (after the loader fix), every one a separated madd read short in 5:109 by 10 reciters. Learner mode: 0. With each reader's route read from surahs 1 and 2: 0 and 0.
- **"Unsure" notes on certified reciters**: about 0.5 per recording in teacher mode and 0.3 in learner mode on the held-out set. The most common are a short vowel held long (26), a doubled consonant not clearly long (19), a natural madd on the short side (16), a short separated madd (16) and letter checks (15).
- **How much zero proves.** 0 flagged of 319 recordings bounds the rate at about 0.9% of recordings (95%), but recordings of one reciter are not independent: 0 of 20 reciters bounds it at 14% of reciters. EveryAyah has no further unused Hafs reciters, so the next clean test needs new certified audio.

### 8. QDAT: recall, speaker by speaker
Teacher mode, Shatibiyyah route, all 1,505 clips. The 10 clips the system declines count as missed.

| Rule | Errors | Flags: precision / recall | Flags + unsure: precision / recall | Round 3: precision / recall |
|---|---|---|---|---|
| separated madd | 655 | 1.000 / 0.435 | 0.885 / 0.716 | 0.943 / 0.627 |
| ghunnah of a doubled noon or meem | 289 | 1.000 / 0.107 | 0.794 / 0.841 | 0.955 / 0.872 |
| ikhfa | 701 | 1.000 / 0.300 | 0.951 / 0.666 | 0.894 / 0.660 |

Every confident flag on these three rules is one where both detectors agree, and every one matches the teachers' label. The 10 declined clips are all labelled wrong on all three rules (half the words are missing, for example).

The same clips get 142 more confident flags on rules that QDAT does not label: 71 for a natural madd read too short, 66 letter checks and 5 others. Nobody has checked these, so they count neither for nor against the system. The teacher set has 19 of them (5 natural madd, 10 letter checks, 2 madd before a stop, 2 doubled consonants).

| Per speaker (161 speakers, none with a false confident flag) | Speakers with errors | Flags: mean / median recall | none found | Flags + unsure: mean / median recall | none found | half or more found |
|---|---|---|---|---|---|---|
| separated madd | 87 | 0.37 / 0.13 | 41 | 0.64 / 0.83 | 20 | 59 |
| ghunnah | 36 | 0.09 / 0.00 | 21 | 0.76 / 1.00 | 6 | 30 |
| ikhfa | 83 | 0.28 / 0.17 | 33 | 0.64 / 0.90 | 21 | 55 |

By gender, flags + unsure: separated madd 0.65 for women and 0.60 for men, ghunnah 0.77 and 0.75, ikhfa 0.60 and 0.77. (Until 16 Dec this line had the two names swapped: QDAT's gender code is 0 for women and 1 for men. See "Ikhfa: which errors are missed".) Recall still varies strongly by speaker: for about a quarter of the speakers with separated-madd or ikhfa errors, none of their errors is found even with "unsure".

Learner mode reports only lahn jali, so of these three rules only a ghunnah that is not doubled at all can appear: flags recall 0.03, flags + unsure 0.64 (precision 0.95).

**What it takes to be flagged.** A flag needs a value beyond everything the 21 certified reciters did, by a margin. The table gives the limits in the bundled norms for a reader at the pool's median tempo (0.145 s per short vowel).

| Sound | Certified values | Median | Certified range | "Unsure" outside | Flagged below | Flagged below when both detectors agree | Flagged above |
|---|---|---|---|---|---|---|---|
| short vowel | 9,874 | 0.146 s | 0.016 to 0.631 s | 0.037 to 0.417 s | 0.009 s | | 0.875 s |
| natural madd | 2,194 | 0.370 s | 0.211 to 1.043 s | 0.257 to 0.581 s | 0.167 s | | 1.384 s |
| doubled consonant | 1,413 | 0.299 s | 0.113 to 1.971 s | 0.190 to 0.865 s | 0.082 s | | 4.151 s |
| ghunnah of a doubled noon or meem, ikhfa | 810 | 0.842 s | 0.320 to 2.230 s | 0.440 to 1.468 s | 0.195 s | 0.250 s | 3.410 s |
| separated madd | 129 | 1.565 s | 0.650 to 3.925 s | 0.823 to 2.777 s | 0.397 s | 0.497 s | 6.088 s |
| connected madd | 161 | 1.590 s | 0.675 to 3.440 s | 0.795 to 3.055 s | 0.397 s | | 5.670 s |
| madd lazim | 58 | 2.818 s | 1.575 to 4.880 s | 1.762 to 4.503 s | 1.100 s | | 6.986 s |
| madd before a stop | 297 | 1.440 s | 0.218 to 3.995 s | 0.447 to 2.598 s | 0.089 s | | 6.275 s |

The lower limit for two detectors exists only for the three rules that QDAT labels. On the long side a slow reader gets more room, lengthening at the end of a word is never more than "unsure", and a rule with no "too long" error gives nothing.

Where QDAT's labelled errors fall (the 1,495 judged clips; each length is checked against its own pool, with the clip's tempo):

| Rule | Labelled wrong | Their length: median (middle half) | Labelled correct: median length (5th percentile) | Short enough to flag on length alone | Short enough to flag only because both detectors agree | "Unsure" by length | As long as certified readings | Not measured |
|---|---|---|---|---|---|---|---|---|
| separated madd | 645 | 0.50 s (0.27 to 0.82) | 1.43 s (0.93) | 38% | 6% | 28% | 22% | 6% |
| ghunnah | 279 | 0.30 s (0.27 to 0.36) | 0.78 s (0.44) | 2% | 9% | 75% | 13% | 1% |
| ikhfa | 691 | 0.29 s (0.21 to 0.59) | 0.74 s (0.50) | 14% | 17% | 37% | 32% | 0.4% |

- **Ghunnah.** Three quarters of the errors are only "unsure" by length. They measure about 0.30 s, and the shortest certified ghunnah in the pool is 0.32 s, from a fast reader. Length alone cannot call 0.30 s an error without also flagging that reciter. This is why recall by flags is 11%.
- **Separated madd.** Learners who read it correctly are almost all above 0.93 s, and half the errors are under 0.50 s, so length separates them well. The flag limit sits at 0.40 s (0.50 s with both detectors) because the shortest certified value is 0.65 s and a margin is kept below it.
- **Between 13% and 32% of the errors are as long as certified readings.** No limit on length can find them, with or without "unsure".
- **The margin is not what costs most.** With no margin at all below the shortest certified value when both detectors agree, flags would find 44%, 17% and 34% (measured before the test, with 0 flags on the tuning reciters). The frozen setting gives 44%, 11% and 30%.
- **The limits follow the most extreme certified values.** Where such a value is the system's error and not the reciter's, a limit is wider than it should be: the words that were not found (section 7) moved one limit from 1.3 s to 2.6 s.

### 9. What this round does not show
- Recall for any rule other than the three QDAT labels. The rules whose measures were withdrawn can only be noted as "unsure".
- Agreement with teachers. No teacher has labelled anything.
- Boundary error against a human annotator.
- A system that finds every word. About 1 to 3 certified recordings in 100 have one word left unchecked (section 7), and the fix is untested. (A fix was built afterwards and tested in test 2, above.)
- The two alignment errors on a six-count madd (al-Qatami 2:1, Hani ar-Rifaʿi 1:7) are not fixed. Both are outside the planned test set. (Test 2, above, tests a step that holds such flags back.)
- Behaviour on readers faster than the pool, on children, or on recordings with background noise.
- The second detector sometimes names the doubling of a lam («ٱللَّهُ», «ٱلصَّمَدُ») as idgham of similar letters instead of shaddah. It is an "unsure" note either way.

## Human checks (kits in the project files, `tajweed-assessor/human-kits/`)
- **Blind teacher set (round 5): `teacher-blind-set-r5_FOR_TEACHERS.zip`.** 361 clips (22 minutes of audio, about 3 to 4 hours per teacher) from the 20 held-out reciters and QDAT learners (150 clips, 89 speakers), 21 rules. One task is one rule at one marked word, with about 2 s of recitation either side so the reader's pace can be heard. For each rule the clips are sampled by the system's verdict (flag, unsure, pass). 27 clips appear twice to measure each teacher's consistency. The teacher opens `label.html`, which plays each clip and saves `labels_<name>.csv`. Instructions are in English and Arabic. Labels: correct, lahn khafi, lahn jali, another route, cannot judge.
- `tajweed kappa --key … --teacher A=… --teacher B=… --system …` then prints, per rule, Cohen's kappa between the teachers and between the system and each teacher, once with "unsure" counted as not flagged and once as an error. It lists the rules that fail to agree and, separately, the rules that could not be tested (fewer than 10 items, or no teacher marked an error). **It has only been run on made-up labels to check that it works. There is no kappa to report until two ijazah holders return their files.**
- **Blind set for the noon of «أَنتَ» (16 Dec): `anta-blind-set_FOR_TEACHERS.zip`.** 199 clips of about 6 s (18 minutes of audio): the 159 QDAT clips that carry a second annotation, 20 certified readings and 20 repeats. Two general questions first (is a clear noon held with ghunnah as long as an ikhfa an error, and is it jali or khafi), then for each clip what is heard (hidden noon, clear noon short, clear noon held, something else) and a verdict. `scripts/ikhfa/kit_kappa.py` prints kappa between the teachers, with QDAT's label and with qdat_bench. No labels yet.
- **Noon before ta in other words and readers (17 Dec): `noon-ta-blind-set_FOR_TEACHERS.zip` (320 clips) and `noon-ta-blind-set-more_FOR_TEACHERS.zip` (403 clips).** From RecordQuran, 32 readers. The model pre-labels every clip and the teachers never see that. In the second set they hear every clip the model is unsure of and a fifth of the others as an unmarked check; the remaining 414 are held back until the teachers' first labels show whether a pre-label stands (95% with each teacher and between them). Rules [`PRELABEL_PROTOCOL.md`](PRELABEL_PROTOCOL.md), result [`PRELABELS.md`](PRELABELS.md). A third set from RetaSy (90 clips) is held because that dataset states no licence. No labels yet.
- **A sealed test set for the noon before ta (23 Dec): `noon-ta-part3-set1…4_HOLD_until-approved.zip`.** 1,172 clips (1,132 places, 40 of them twice) on four pages, from 985 recordings of app users (`greentechapps/user_recited_verses_full`, CC BY 4.0). It is for scoring a retuned system once on voices that the other sets do not hold, not for tuning. Rules: [`BLIND_SET_PART3_PROTOCOL.md`](BLIND_SET_PART3_PROTOCOL.md), pushed before its audio was downloaded. Nothing the module or the model says about these noons was computed. By voice prints the recordings fall into about 285 voice groups, but one group, probably one person, reads a quarter of the places. Held until the owner of the project sends it. Its pages record, for every clip, how often it was started and how many seconds of it were played, and say so (amendment A3 of the rules). Details: [`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md), section 10, "Part 3". No labels yet.
- **The same four labelled sets for the second teacher (23 Dec): `teacher2/teacher2-set1…4.zip`.** A second copy of the round 5 set, the set for «أَنتَ» and the two sets of the noon before ta: the same 1,216 places with identical audio, the sets in the reverse of the order the first teacher worked in («أَنتَ» first, all rules last), every clip under a new name and in a new order, and 67 new repeats. `scripts/ikhfa/reissue.py translate` turns a returned file back into the first copy's names, and the keys beside the zips serve the three scorers for both teachers. By the project owner's choice the pages of this copy also record, for every clip, how often it was started and how many seconds of it were played, and tell the teacher so; `reissue.py listening` reads that record in a returned file. Details: [`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md), section 10, "A second copy".
- Only rules that occur in the QDAT passage have learner errors in the set. The other rules have 4 to 8 reciter clips each, which is a spot check, not a kappa.
- **Gold boundaries:** 200 recordings as Praat TextGrids pre-filled by the aligner, with `GOLD_PROTOCOL.md`, for a human annotator. `tajweed boundary-error` reports the median, 90th percentile and share within 20 ms per phone class. Claude's marks on all 200 windows (section 3) are in the results folder, `validation-results/round5/gold/`. They do not replace a human annotator.

## Round 4: why each false flag happens, and fixes at the source

**Round 4 bottom line (15 Dec, superseded by round 5): the module still does not reach zero false flags, and the earlier "59 / 3" did not hold up on voices it had never heard.**
- On **20 EveryAyah reciters never used for tuning** (319 recordings of the evaluation ayat), the round-3 code gives **459 teacher-mode and 120 learner-mode false flags**. The 8-voice result was overfitted.
- Round 4 removes most of them at the source. With confidence calibration it leaves **11 teacher-mode and 5 learner-mode flags**, plus **105 / 21 "unsure"** findings that a teacher should check.
- **Recall is kept only if "unsure" counts.** On QDAT, flags plus unsure keep round-4 recall: munfasil 0.58, ghunnah 0.82, ikhfa 0.57. Confident flags alone catch far less: 0.31, 0.18 and 0.03. At the error rate that zero false flags requires, the current measures cannot separate most learner errors from what certified reciters do.
- Neither human check has been done yet. The kits are ready (see "Human checks").

### Raw material
- **37 EveryAyah reciters** × the 28 tuning and evaluation ayat (1,035 recordings), plus **52 extra tuning ayat** (78:1-20, 87:1-19, 97, 108, 111) for 17 tuning reciters (883 recordings). All 1,505 QDAT clips.
- **Split, fixed before testing** (`validation/heldout.py`, seed 0): 17 *tuning* reciters (the original 8 plus 9 drawn at random) form the reference and fit the confidence table. **20 *held-out* reciters are never in any reference or fit.** Tuning ayat: 64. Evaluation ayat: 5:109 and 112-114.
- Every recording is measured once (`Assessor.measure`). Judging (`Assessor.judge`) runs offline, so splits and modes are cheap to rerun.

### Causes found (the round-3 code on the 20 held-out reciters gives 459 teacher-mode flags)
| Cause | Kind | What was seen | Fix |
|---|---|---|---|
| The model cannot follow the recording | measurement | Juhaynee: the greedy transcript is empty or 88% wrong on 27 of 28 clips (not a loudness problem: gain ±20 dB changes nothing). Two EveryAyah files are truncated. | `gate.py`: the transcript is matched to the ayah on its **consonant skeleton**, and a recording with skeleton CER > 0.30 is reported as **unassessable** with no errors. A first version on the full script also refused QDAT clips that held all 3 errors, so tajweed differences are now ignored in this check. |
| Extra speech | data | 6 reciters' files begin with the istiʿadha or basmala. Ali Jaber adds «صدق الله العظيم». | `gate.py` finds the ayah inside the transcript (semi-global alignment) and cuts the audio to it. |
| Stop at a pause mark | permitted variant + rule bug | Husary, Minshawi, Basfar and others stop at «أُجِبْتُمْ ۖ» or «لَنَآ ۖ». A stop makes «لَنَآ» madd tabii (2), but **the rule engine ignored stops**: `pause_after` changed the word forms, while munfasil, ikhfa and idgham were still linked across the stop. | Silent gaps of 250 ms or more between words are detected (`gate.word_pauses`). The ayah is re-analysed in waqf/ibtida form, and **no rule now links two words across a stop** (`rules/base.nxt/prv`). |
| Qasr al-munfasil | permitted variant (other route) | 16 of 37 reciters read munfasil at 2 (Hafs by Tayyibah routes), and some switch between recordings: Budair reads qasr in 2:4 and about 4 in 97:1. | `Assessor(route="qasr_munfasil")` is opt-in, and the default stays Shatibiyyah. In the test, each reciter's route is read from the tuning ayat only. The confidence null is cleaned per reciter and surah. |
| Phoneme count collapses on long madd | measurement | Dussary 97:1: the spectrogram shows the alif of «إِنَّآ» held for **2.3 s** (≈5 harakat calibrated), but the CTC transcript has 2 madd letters (`validation-results/round4/spec_97_1.png`). | A madd length that only the phonemes detector reports, at a madd whose duration was measured and accepted, is marked *contradicted* and is never more than "unsure". |
| Noisy measures | measurement | On reciters, F2 (tafkhim), echo/burst (qalqalah), murmur (ikhfa), GOP and consonant length all spread as widely as many errors do. | Confidence calibration (below). |

### Speed normalisation
Madd and ghunnah were already measured in each recording's own harakah: the median short vowel, then a power law fitted on the tuning ayat. Two alternatives were tested on the tuning reciters and checked on held-out recordings:
- **A session unit** (the reader's median over all ayat of the same surah) cuts the 90th-percentile error of madd tabii from 13.6% to 11.0% on held-out recordings. It is available as `Assessor.measure(..., harakah_unit=...)` but is not the default, because a learner may submit a single ayah.
- **Separate exponents** for duration and unit (log h = 0.597 + 0.432 log d − 0.288 log u) give 13.6% → 9.6% for tabii. They do not help muttasil or lazim, which stay at about 30%, and they were not adopted.

Long-madd noise (about 30%) is why a 2-count munfasil and a 4-count munfasil overlap on the measured scale.

### Confidence calibration and "unsure" (`abstain.py`)
Every finding carries an *excursion*: how far past the acceptance boundary its value lies. The tuning reciters, scored leave-one-reciter-out on the 64 tuning ayat, produce findings that are all false. Their excursions form a null distribution for each detector × measure × rule; a rule with fewer than 30 scored instances falls back to the measure. Each finding's **confidence is 1 − its conformal p-value** against that null. It is **flagged** only if its excursion is larger than every reciter's. Otherwise it is listed under `Report.unsure`. No error labels were used, so QDAT stays blind. The bundled table is `tajweed_assessor/data/abstain.json`. `--abstain none` restores the old behaviour.

### Results: 20 held-out reciters × evaluation ayat (319 recordings, 19 unassessable)
| System | Learner flags | Teacher flags |
|---|---|---|
| Round 3 code (8-reciter reference) | 120 | 459 |
| Round 4, every finding flagged | 26 | 116 |
| **Round 4 with calibration** | **5** (+21 unsure) | **11** (+105 unsure) |
| Round 4 with calibration, Shatibiyyah for every reciter | 5 (+21) | 25 (+109); the extra 14 are qasr al-munfasil |

**The 11 teacher-mode flags left.** None has been confirmed by listening:
- 3 are GOP letter checks: lam qamariyya in «ٱلْفَلَقِ» and «ٱلْوَسْوَاسِ», and hamzat al-wasl.
- 3 are Ghamadi 112:2. The EveryAyah clip seems to start in the middle of the joined «أَحَدٌ ٱللَّهُ», which is a data issue.
- 1 is Ajamy's ʿarid in «ٱلنَّاسِ» at 1.5 harakat. This is probably wasl into the next ayah or rawm.
- 1 is Parhizgar's tabii in «قَالُوا۟» at 4.65.
- 2 are Shuraym's lam jalalah (F2).
- 1 is Yaser Salamah's meem in «أُجِبْتُمْ» held 3 harakat. This is probably a stop at ۖ that was not detected.
The learner-mode 5 are 3 GOP checks and 2 copies of the Ghamadi clip.

### Results: QDAT, teacher mode, all 1,505 clips (95% CIs by speaker bootstrap; 14 clips unassessable)
| Rule | Every finding flagged: P / R / F1 | Calibrated, flags only: P / R / F1 | Flags + unsure: recall | Per-speaker recall (median, IQR) |
|---|---|---|---|---|
| madd_munfasil | 0.940 / 0.576 / 0.714 (F1 CI 0.64-0.79) | 0.976 / 0.305 / 0.465 | 0.576 | 0.60 (0.10-1.00) |
| ghunnah_mushaddadah | 0.956 / 0.824 / 0.885 (0.81-0.94) | 0.964 / 0.183 / 0.308 | 0.824 | 1.00 (0.83-1.00) |
| noon_ikhfa | 0.957 / 0.566 / 0.711 (0.63-0.79) | 0.957 / 0.031 / 0.061 | 0.566 | 0.88 (0.05-1.00) |

The first column is lower than round 3 (0.753 / 0.911 / 0.760). Rerunning with the old 8-reciter reference gives an ikhfa F1 of 0.745: **the wider 17-reciter reference costs ikhfa recall** (0.64 → 0.57). For munfasil, 26 QDAT "error" clips stop at «لَنَآ ۖ», and **those are now judged correct as waqf**, which matches the tajweed (F1 0.738 without pause handling, 0.717 with it). Recall varies strongly by speaker: the IQR runs from about 0.1 to 1.0.

## Round 3: the app's phoneme check as a second detector

**What the app does.** Tajweed Mufti sends audio to its server, which runs the same model (obadx/muaalem). It decodes what was heard in the Quran phonetic script, compares that with the expected script from `quran-transcript`, and explains each difference with `explain_error`. The server code is not in any repository, so this is a rebuild from the open sources: `quran-transcript` 0.10.0 (MIT) and `quran-muaalem` 0.4.5 (read, not used).

**How it is added** (`tajweed_assessor/phonemes.py`, `Assessor(phonemes=PhonemeDetector())`):
1. Greedy CTC decoding of the log-posteriors that the aligner already computed, so there is no second model pass.
2. The expected script comes from `quran_phonetizer` with Hafs defaults, and `explain_error` lists the differences.
3. Each difference is mapped to this module's rule id and word. Two problems in `quran-transcript` had to be worked around. First, `ph_pos` can point one group early, which puts an ikhfa error in «أَنتَ» on «إِنَّكَ». Second, its character mapping is not monotonic. Words are therefore carried over from this module's own phones by aligning the two scripts. This position problem is probably why the app catches only 33% of ikhfa errors.
4. Lengths are counted in the script: one madd letter per harakah, ں ×3 for the ikhfa nasal, and a doubled noon or meem ×4 for ghunnah. They are judged against **every length the Shatibiyyah route permits for this rule instance**, not one fixed length. `--phonemes-strict` restores the server's behaviour.
5. The lahn class comes from the rule catalogue, so jali/khafi and both modes work unchanged. Learner mode reports only jali.
6. One error is reported per rule and word, and `LahnError.detector` says which detector found it (`acoustic`, `phonemes` or `both`).

**Tuning, on the tuning ayat only** (`tajweed tune-phonemes`, `validation/phoneme_tune.py`). For each mode, each tolerance is the smallest value on a 0.5-harakah grid with zero flags on the 96 tuning recordings, fitted separately for madd and nasal counts and for the short and long side. Result: 0 everywhere, except 2 harakat on the long side of madd in teacher mode, because reciters hold «فِيهِ» longer when they pause there. Letter and vowel substitutions stay off in both modes, because they raised 12 flags on the tuning reciters (for example هِ heard as ه).

**One choice used QDAT, with a speaker split.** By default either detector may report an error (union). For ghunnah mushaddadah only, an acoustic finding must be confirmed by the phonemes detector (`assess.RULE_POLICY`). The choice was made on half of QDAT's 161 speakers and tested on the other half, over 3 random splits × 2 folds. All 6 folds picked this setting. Test F1 was 0.86–0.94, against 0.70–0.84 for the union. Munfasil and ikhfa stayed on the union. The full-QDAT ghunnah number below is therefore not fully blind.

**Bug found on the evaluation data.** In the first round-3 QDAT run, the letters switch also suppressed "ikhfa read as a plain noon" (no nasal), so ikhfa recall from the phonemes detector was 0.04. The switch now applies only to letter and vowel rules (`makharij`, `short_vowel`), as intended. The tuning result did not change.

**Ikhfa follow-up: plain-noon posterior, tried and switched off** (`PhonemeDetector.ikhfa_posterior`, `ikhfa_max`). Greedy decoding often hears the nasal ں even when the reader pronounced a clear noon. This check measured how much plain-noon probability was left in the aligned nasal, P(ن) / (P(ن) + P(ں)), and flagged values above a limit. The tuning reciters (8 voices) all stayed below 2.6e-6, so the tuning rule gave a limit of 1e-5. On QDAT that raised ikhfa recall from 0.660 to 0.832, but precision fell from 0.894 to 0.726. **On 20 EveryAyah reciters never used for tuning, it wrongly flagged 47 of 113 correct ikhfa readings** at 1e-5. It still flagged 21 at 1e-4 and 8 at 1e-3, mostly noon before shin («مِن شَرِّ»). Only 0.1 spared them, and at that limit it adds nothing on QDAT. **It is off by default**, so ikhfa results are the ones in the table below. (16 Dec: the same share with a limit for one word only, «أَنتَ» in 5:109, set from certified readings of that word, passed a sealed test and a reserve test and is on for that word: [`IKHFA_HELD_NOON.md`](IKHFA_HELD_NOON.md), section 6.) Data: `validation-results/unseen-reciters/ikhfa_shares.csv` in the project files.

### Reciter false flags, evaluation ayat (128 recordings, leave-one-reciter-out)

| System | Learner | Teacher |
|---|---|---|
| Module, round 2 (acoustic only) | 3 | 62 |
| **Combined (round 3)** | **3** | **59** |
| App-style rebuild, strict (one length only, letters on) | 25 (no modes) | |

Teacher mode loses the 4 acoustic ghunnah flags and gains 1: Hudhaify's munfasil in 5:109 is heard as 2 counts, which this route does not permit. The phonemes detector also heard 2 counts from Husary, Minshawi and Ayman Suwayd, but those three were already flagged acoustically. Of the strict rebuild's 25 flags, 18 are madd ʿarid read as 2 or 6, which the server rejects because it accepts only 4.

### QDAT, teacher mode (1,505 recordings, 0 skipped). P / R / F1

| Rule | Module round 2 | Phonemes detector alone | App-style rebuild (strict) | **Combined** |
|---|---|---|---|---|
| madd_munfasil | 0.965 / 0.510 / 0.667 | 0.962 / 0.618 / 0.753 | 0.962 / 0.618 / 0.753 | **0.943 / 0.627 / 0.753** |
| ghunnah_mushaddadah | 0.455 / 0.363 / 0.404 | 0.955 / 0.872 / 0.911 | 0.955 / 0.872 / 0.911 | **0.955 / 0.872 / 0.911** |
| noon_ikhfa | 0.867 / 0.494 / 0.629 | 0.993 / 0.582 / 0.734 | 0.993 / 0.582 / 0.734 | **0.894 / 0.660 / 0.760** |

Combined counts (tp / fp / fn / tn): munfasil 411 / 25 / 244 / 825, ghunnah 252 / 12 / 37 / 1203, ikhfa 463 / 55 / 238 / 749. The acoustic part reproduces round 2 exactly on these three rules.

**The app's own server**, from tajweed-mufti-android `docs/stress-2026-12-12/REPORT.md`, was measured on qdat_bench: 159 clips with different labels, reported as recall / share of correct readings flagged. Its results were munfasil 68% / 3%, ghunnah 76% / 13% and ikhfa 33% / 3%. Those numbers are not directly comparable with the table. The rebuild gives the same ghunnah and munfasil results as the route-aware detector on QDAT, because QDAT's munfasil errors are 2-count readings and both reject those.

**Learner mode on QDAT:** ghunnah P 0.947 / R 0.125 (36 / 2 / 253 / 1213), where it was 0 before. Munfasil and ikhfa are 0, because both are lahn khafi.

**Caveats:** both the model and QDAT come from the same author, and QDAT has about 160 speakers with 9–10 takes each.

## Setup

| Item | What was used |
|---|---|
| Text | Bundled Tanzil Uthmani 1.1. The official KFGQPC text could not be loaded: qurancomplex.gov.sa was redesigned, and its developer downloads (`/techquran/dev`) now return 404. The site now offers only fonts and Windows installers, and the Mushaf-Publisher installer contains fonts, not Unicode text. The `--kfgqpc` loader is unchanged and ready when a file is available. |
| Aligner | `obadx/muaalem-model-v3_2` (Quran Muʿallim, w2v-BERT 2.0, CTC over the Quran phonetic script, 40 ms frames), wired in as `--aligner muaalem` (`align/muaalem.py`). Licence: QML-1.0, which is Apache-2.0 plus conditions, including an AI advisory notice for end users. MFA was not trained: 224 utterances from 8 voices are too few for a usable acoustic model. |
| Reciters | 8 EveryAyah murattal folders (`reference.DEFAULT_RECITERS`) × 28 ayat = 224 recordings, all downloaded with no failures. |
| Tuning / evaluation split | **Tuning ayat:** 1:1–7 and 2:1–5 (96 recordings). These were used only to fit the madd calibration and its tolerance. **Evaluation ayat:** 5:109, 112:1–4, 113:1–5 and 114:1–6 (128 recordings). All false-flag numbers after the timing fix are on these ayat only. QDAT (5:109) was never used for fitting. |
| QDAT | `obadx/qdat`, 1,505 recordings, all scored (0 failed to align). The audio is the tail of **5:109** («قالوا لا علم لنا إنك أنت علام الغيوب»), confirmed by decoding the clips. The dataset README names a different verse, which is wrong. Gender code: 0 female, 1 male (corrected on 16 Dec; it was read the other way round before). |

## What was changed

**Round 1 (13 Dec):**
1. The aligner expands targets to the model's script (madd letters repeated per harakah, doubled letters for shaddah, ں, ڇ). It falls back to minimal targets on short audio, and raises `AlignmentError` if even those cannot fit.
2. Frame shift is taken from the audio length (w2v-BERT frames are 40 ms).
3. Blanks inside a held sound stay with the preceding phone up to the first silence.
4. Bug fix: A1-P0 crashed in Praat on very short segments.
5. QDAT: the formant ceiling is set per clip from gender. Unalignable clips are counted and skipped. (Until 16 Dec the gender code was read the wrong way round, so the ceilings were swapped. They feed only the F2 and A1-P0 measures.)
6. `Mode.gop_needs_competitor`: a wrong-letter flag needs another letter to out-score the expected one (GOP < `gop_min`). This was introduced after seeing the reciter results.

**Round 2 (14 Dec), the madd timing fix:**

7. **Diagnosis.** Measured in short-vowel units on the tuning ayat, the reciters' madd tabii was 2.33, munfasil and muttasil 11.5, and madd lazim 19–20. So madd tabii was about right, but long madd was held about three times longer than "n short vowels". A single linear harakah unit cannot represent this.
8. **Calibration.** Harakat are now computed as `a·(duration/unit)^b`, a power law fitted on the tuning ayat through each fixed-length madd type (`validation/calibrate.py`). The fit is a = 1.289 and b = 0.516. It maps the tuning medians to: tabii 2.00, badal 2.12, munfasil 4.54, muttasil 4.53, lazim harfi 5.90, lazim kalimi 6.05. ʿArid is excluded from the fit because its length is a free choice (2, 4 or 6).
9. **Tolerance from measured noise.** On the calibrated scale, a madd now passes if it is within measurement noise of *any* length the route permits. Whichever length the reference reciters happened to choose no longer matters. The noise was measured on the tuning ayat as the mean over madd types of the 90th percentile of |measured − nominal| / nominal: 16.4%, used for teacher mode. The 95th percentile, 19.6%, is used for learner mode.
10. **Outlier reference values ignored.** A reference value more than twice that tolerance from every permitted length is now treated as a mis-measurement, not as a recitation choice. For example, in 5:109 «لنا إنك» the reference had Husary at 1.6 harakat for a munfasil that this route reads as 4 or 5. That one value had been widening the accepted range enough to hide most short munfasil in QDAT. I made this change after seeing the first round-2 QDAT run (munfasil recall fell to 0.002), so the QDAT munfasil number is not fully blind. The factor of 2 was not tuned.
11. When the next phone's CTC spike lands late inside voiced audio (for example a final nasal), the boundary moves to the largest spectral change in between. This had a small effect on its own.

53 tests pass, including new ones for target expansion, the fallback, the calibration fit, and the awjuh tolerance.

## 1. Zero false flags on certified reciters (leave-one-reciter-out)

Each recording is scored against a reference built from the other 7 reciters. Target: 0.

| Run | Ayat | Learner | Teacher |
|---|---|---|---|
| As built | all 28 (224 rec.) | 178 | 559 |
| Round 1 (change 6) | all 28 (224 rec.) | 7 | 163 |
| Round 1, same code | evaluation 16 (128 rec.) | 4 | 87 |
| **Round 2 (changes 7–11)** | **evaluation 16 (128 rec.)** | **3** | **62** |

**Madd flags on the evaluation ayat, teacher mode:** ʿarid 23 → 10, tabii 11 → 1, munfasil 5 → 3. All 10 remaining ʿarid flags read 2.4–3.3 harakat: tawassut (4) measured slightly short, or a reading between qasr and tawassut.

**What is left in round 2:**
- **Learner (3 flags):** qalqalah kubra ×2 and sughra ×1, all `vowelled_release`. The echo measure reads 95–205 ms on Basfar, Ayman Suwayd and Minshawi.
- **Teacher (62 flags):** qalqalah_kubra 13, noon_ikhfa 10, madd_arid 10, ra_tafkhim_tarqiq 6, qalqalah_sughra 5, ghunnah_mushaddadah 4, tafkhim_istila 3, madd_munfasil 3, shaddah 2, lam_jalalah 2, and 1 each for meem_izhar_shafawi, madd_tabii, tafkhim_itbaq and lam_shamsiyya.
- **Next targets:** the qalqalah echo measure, and nasal duration and murmur for ikhfa.

## 2. Precision and recall on QDAT (teacher mode)

Positive = error (QDAT label 0). A clip counts as flagged if the system reports that rule at that word.

| Rule | Round 1 P / R / F1 | **Round 2 P / R / F1** | Round 2 tp / fp / fn / tn |
|---|---|---|---|
| madd_munfasil | 0.959 / 0.247 / 0.393 | **0.965 / 0.510 / 0.667** | 334 / 12 / 321 / 838 |
| ghunnah_mushaddadah | 0.432 / 0.363 / 0.395 | **0.455 / 0.363 / 0.404** | 105 / 126 / 184 / 1089 |
| noon_ikhfa | 0.882 / 0.447 / 0.593 | **0.867 / 0.494 / 0.629** | 346 / 53 / 355 / 751 |

On 400 clips, the calibrated munfasil length separates the classes: clips with no madd have a median of 3.1 harakat (interquartile range 2.4–3.5), and clips with madd have a median of 3.9 (3.6–4.2). Most of the missed errors fall in the overlap.

**Learner mode:** recall is 0 on all three, because all three errors are classed as lahn khafi and learner mode reports only jali.

**Caveat:** QDAT has about 160 speakers with 9–10 takes each, so the rows are not independent.

## 3. Blind labels from 2 or more ijazah-holding teachers (Cohen's kappa per rule)

**Not run, because it needs people.** The protocol and tools are ready:

1. `tajweed export-labeling --audio <recordings> --aligner muaalem --out labeling/` writes randomised clips, `tasks.csv` and `PROTOCOL.md` for the teachers, and `PRIVATE_key.csv` for you alone. Mix in some reciter recordings so teachers cannot assume an item is wrong.
2. Each teacher fills in `labels_TEMPLATE.csv` (`correct` / `khafi` / `jali` / `cannot_judge`) independently.
3. Produce system labels for the same tasks (`labeling.system_labels`, teacher mode).
4. `tajweed kappa --key labeling/PRIVATE_key.csv --teacher A=labels_A.csv --teacher B=labels_B.csv --system system.csv`

This reports, per rule, teacher-teacher and system-teacher kappa (3-class and binary) with bootstrap 95% CIs, and lists the rules below 0.61. **Needs:** two or more ijazah holders, about 4–6 hours each.

## Reproduce

```bash
# test 2: the draw, the downloads, the cuts and both systems (see scripts/test2/README.md for the folders)
cd scripts/test2 && python select_reciters.py && python fetch.py test 4 && python cut.py test && ./run_group.sh test
# round 5: pooled norms from the tuning reciters, leave-one-reciter-out, confidence curves from QDAT,
# then the held-out reciters (folder names of both sets: validation-results/round5/split.json)
pip install -e .[ctc,qdat,phonemes,dev] safetensors huggingface_hub
tajweed zero-flags --audio data/reciters --aligner muaalem --cache cache/ \
  --tuning <21 folders> --held <20 folders> --qdat data/qdat --out norms.json
tajweed qdat --parquet data/qdat --aligner muaalem --mode teacher --speakers qdat_by_speaker.csv --cache cache/
tajweed assess recording.mp3 112 1 --aligner muaalem --mode teacher --route unknown
tajweed kappa --key _analyst/PRIVATE_key.csv --teacher A=labels_A.csv --teacher B=labels_B.csv \
  --system _analyst/system_labels.csv
# round 4: held-out reciters, calibration table, both modes (download the 37 reciters first;
# reciter folder names are in validation-results/round4/split_and_routes.json)
tajweed heldout --audio data/reciters --aligner muaalem --cache cache/ \
  --tune-ayat 1:1-7,2:1-5,78:1-20,87:1-19,97:1-5,108:1-3,111:1-5 --out abstain.json
tajweed export-gold --audio data/reciters --aligner muaalem --out gold/ --n 200
tajweed boundary-error --gold gold_corrected/ --pred gold/_aligner/
pip install -e .[ctc,qdat,phonemes,dev] safetensors huggingface_hub
tajweed download-everyayah --ayat 1:1-7,2:1-5,5:109,112:1-4,113:1-5,114:1-6 --out data/reciters
# calibration (already built into --aligner muaalem): fit on the tuning ayat only, with
# validation.calibrate.fit(reference built with harakat_calibration=(1, 1))
tajweed build-reference --audio data/reciters --aligner muaalem --out ref.json   # evaluation ayat
tajweed false-flags --audio data/reciters --reference ref.json --aligner muaalem
tajweed qdat --parquet data/qdat --reference ref.json --aligner muaalem --mode teacher
# round 3: both detectors are on by default; --detectors acoustic reproduces round 2,
# --cache keeps model outputs so a second run is fast
tajweed tune-phonemes --audio data/reciters --aligner muaalem --ayat 1:1-7,2:1-5
tajweed false-flags --audio data/reciters --reference ref.json --aligner muaalem --ayat 5:109,112:1-4,113:1-5,114:1-6 --cache cache/
tajweed qdat --parquet data/qdat --reference ref.json --aligner muaalem --mode teacher --cache cache/
```

The round 5 `zero-flags` command was run again from start to finish after this page was written (`validation-results/round5/logs/cli_zero_flags.log`). It reproduces, line by line, the leave-one-reciter-out counts, the held-out counts after the loader fix, the QDAT precision and recall, and the `p_reciters` shares. Two notes:
- Before commit `ca9fa64` the command judged with the norms as computed in memory, while the table it saves is rounded. 7 borderline "unsure" notes on QDAT differed. No flag and no held-out count did. It now judges with the table as saved.
- The confidence curves it writes differ from the bundled ones in the fourth decimal (17 values), because the bundled curves were fitted before the table was rounded. The bundled file is the frozen one and was left as it is.

The boundary error against the gold marks, the words that were not found, the check with those words put back, the flag limits and the QDAT lengths come from scripts in `validation-results/round5/scripts/` (`gold_test.py`, `gold_refit.py`, `words_not_found.py`, `words_in_audio.py`, `forced_plan.py`, `flag_limits.py`, `qdat_lengths.py`), with their logs in `logs/`. They are not package commands.

Raw outputs are in `validation-results/` next to the zip in the project files (`round1/` to `round5/`).
