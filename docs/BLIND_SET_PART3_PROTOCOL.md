# Blind set, part 3: a sealed test set from app users' recordings. Rules set before any of its audio is downloaded

Written 23 Dec 2026. At this point no recording of this set has been downloaded, heard by the model or measured in any way.

## 1. What this set is for

Parts 1 and 2 of the teachers' blind set come from few people: QDAT's 152 speakers read one word, and three readers hold 730 of the 1,117 places of part 2. A system retuned on their labels may only have learnt their voices.

Part 3 is the test for that. It is built now and kept sealed: every noon sakinah or tanween before a ta in an open set of app users' recordings, for two teachers to label, on which a later system is scored once.

## 2. The source

`greentechapps/user_recited_verses_full` on Hugging Face, revision `eae2dbb47ac763fb2c0cad00c1699f4b58521987` (last changed 31 March 2026), Creative Commons Attribution 4.0. 8,950 recordings of whole verses, 23 hours.

Its publisher says: the audio was "cleaned and tested from an old Tarteel audio dataset released publicly", and the recordings "are from real users reciting Quranic verses, originally collected by the Tarteel project". Kept were recordings of 1.5 to 20 seconds whose transcript has 0.85 to 1.15 times the length of the verse and which two speech recognisers each transcribed with fewer than 30% of the characters wrong.

What follows from that, before anything is measured:

- **The weakest readings are not in it.** A reading that two recognisers could not follow was removed by the publisher. Errors of the kind sought here, a noon read clear, do not stop a recogniser, but the set is not a sample of all learners.
- **Nothing says who reads.** There are no reader ids, ages or countries. A 2025 review (arXiv 2510.12858) describes the Tarteel collection as over 25,000 recordings from more than 1,200 participants; the original description was not found. If that holds, a person recorded about 20 verses on average, and the 985 recordings used here come from some hundreds of people at most, not from 985. Section 7 says how the number is estimated.
- **These are app users, not pupils of a course.** Their level is unknown.

## 3. What was looked at before these rules

- On 16 December: the columns `sura`, `ayah` and `duration` of all 8,950 rows, to count the verses with a noon before ta.
- On 23 December: the dataset's card, and the columns `text`, `cer_nemo`, `cer_wav` and `completeness`. By the package's own reading of each verse's text, 985 recordings of 549 verses hold 1,132 noons before ta, 3.2 hours of audio. 865 recordings hold one such place, 101 hold two, 19 hold three to five. 281 of the verses have one recording, and the most recorded verse has nine.
- On 23 December: the file name stored beside each audio (the names only, not the audio). Every name is the surah, the ayah and a number. The number differs for every one of the 985 recordings, so it says nothing about who reads.
- No audio. No model output. No label, because none exists.

Parts 1 and 2 are known in every way, including one teacher's first labels of part 2. They are not used to choose, order or cut anything here.

## 4. Which recordings and which places

- **Recordings:** every row of the dataset whose verse, read through without a stop, has a noon sakinah or tanween hidden before a ta (the package's rule `noon_ikhfa` with a ta as the next sound). No other filter. Rows whose audio is the same, sample for sample, count once: the first in the dataset's order is kept.
- **Places:** every such noon in every such recording. One place is one task.
- **Nothing the model says removes a task.** Where the model cannot follow a recording, cannot find the place, or finds that the reader stopped between the two words, the task stays and the clip is the whole recording (at most 20 seconds), with the place marked in the words as everywhere else. The teacher says what is there.

So the set is the 1,132 places, less identical audio. What the model can do decides only how a clip is cut.

## 5. What the model does in the build, and what it does not do

The muaalem model and the module's aligner are used for one thing: to find where the nasal of each place lies in its recording, so that the clip can be cut 3 seconds before it and 2 seconds after it, as in parts 1 and 2.

For that, the module's `measure` step runs on each recording. It reads the letters the model wrote in order to find which words were read, in what order and where the reader stopped, and it lays the verse's sounds on the time line. From it the build keeps: whether the recording could be followed and the module's note why not, the words found, the stops, and the start and end of each sound.

Not written to any file and not looked at, for any recording of this set:

- the module's verdict (flag, unsure, nothing) and its confidence: the `judge` step is not run,
- the model's plain-noon share, the score N and any pre-label: none is computed,
- which letter the model wrote at a place: the heard script is not made,
- how sure the aligner was of a sound, and lengths compared with a norm.

`sites.py` gets a placement mode that leaves these out. The start and end of the nasal are kept, because the cut is made from them. They are not tabulated.

The current system is therefore not scored on this set now, not even as a description. Part 2 had such a description. This part does not.

## 6. Clips, pages, repeats

- **Clip:** 3 seconds before the nasal to 2 seconds after it, 16 kHz mono, set to a common peak level. Or the whole recording, by section 4.
- **What the teacher sees:** the words that fall in the clip with the place in red, and the same questions as in part 2: what is heard (hidden noon; clear noon, short; clear noon, held; something else), the verdict, and a tick for another riwayah. Nothing about the reader, the source's quality columns or any model.
- **One more answer:** "The reader stops between the two words". Parts 1 and 2 held no such clip, because they were cut only where the model found the noon read on. Here every place is a task, so a stop needs its own answer.
- **Two more sentences in the instructions:** some clips are a whole verse, and the red words show which noon is meant; where the reader says the red words more than once, the last time is judged.
- **Pages:** four. All clips of one voice group (section 7) go on one page: the groups are put in random order (seed 20261223) and each in turn goes, whole, to the page that holds the fewest tasks so far. So the pages have nearly the same size, each is a random part of the set, whatever number of pages is labelled is a fair sample of the whole, and no voice is on two pages as far as voices can be told apart. If section 7 gives no groups, or one group holds more than a quarter of the recordings, the recordings are dealt in the same way instead, so that all places of one recording are on one page.
- **Repeats:** 10 tasks of each page, drawn at random, appear on it a second time under another name, to measure each teacher against themselves.
- **Names:** `g1000` onwards, in random order. On a page the clips are in random order.
- **No pre-labels.** Every task goes to the teachers. Part 2's "hidden" pre-label was heard as hidden by the first teacher at 19 of 47 places of its first set and at 17 of 39 check places of its second, far from the 95% it needed, so the model sorts nothing here. A test set chosen by the model would also be no test of it.

## 7. Voices

The dataset has no reader ids, so the number of people is estimated from the voices, before any label exists and with nothing from the list in section 5. Nobody is identified: a voice group is a number.

- **Embedding:** one for each recording, from its first 20 seconds, by the speaker-verification model `microsoft/wavlm-base-plus-sv` (revision `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`), scaled to length one.
- **Grouping:** average-linkage clustering on the cosine distance, cut at one threshold.
- **Setting the threshold:** on recordings whose reader is known: QDAT (152 people, identical audio removed), RecordQuran (readers with an id) and RetaSy (readers with an id), at most 8 recordings a reader drawn with seed 20261223. Each dataset is clustered by itself. The threshold, on a grid from 0.05 to 0.95 in steps of 0.01, is the one with the highest adjusted Rand index averaged over the three datasets.
- **The check:** the readers of each dataset are split at random into two halves. The threshold set on one half is used on the other, both ways round. It passes if, on both held-out halves, the averaged adjusted Rand index is at least 0.8 and the number of groups found is within 20% of the true number of readers.
- **Frozen first:** the threshold set on all those readers, and the check, are pushed in `scripts/ikhfa/voices_frozen.json` before this set's recordings are grouped.
- **If the check fails,** no voice groups are written. The report then says that the number of people is unknown, the pages are dealt by recording, and later intervals are taken over recordings and called too narrow.
- **What is reported:** the number of groups at the frozen threshold and at the two thresholds of the check, and how unevenly the recordings fall on them.
- **What a group is used for:** to say roughly how many people the set holds, to keep a voice on one page, and later as the unit for intervals. It does not choose or cut a clip.

The readers with ids are not app users, and nothing checks the method on this dataset itself. A voice group is an estimate, not a person.

## 8. What the private key holds

For each task: its name, page, whether it is a repeat, the recording (shard and row of the dataset), the verse, the words of the place and their index, whether the clip is cut or whole and why, the nasal's start and end where it was placed, the voice group, and the publisher's own three quality columns.

It holds no verdict, share, score or heard script, by section 5.

## 9. What is checked and what is reported when the set is built

Checked: the zips against the key (every task there once, no key inside), the pages in a browser, a second build from the committed code giving the same files, and the scorer on made-up labels against a separate recount. A sample of the cut clips is read again by the model to see that the marked words are inside the clip. In that comparison the two noon letters count as one letter, and only the number of clips is printed.

Reported: counts only. Recordings and places, identical audio removed, how many clips are cut and how many are whole and why, clips and audio per page, the estimate of the number of voices with its check, and what was verified about the files. Nothing about how any noon is read.

## 10. The seal

- **Labelling does not open the set.** Teachers may label it whenever the owner of the project sends it. No zip of this set goes to anyone before he says so.
- **The labels are for testing only.** They are not used to fit, tune or choose a system, a threshold or a pre-label, and nobody looks through them clip by clip against a system's output to decide what to change.
- **A system is scored on this set only after** the system and the lines it has to meet are frozen in a pushed commit that names this file. Then it is run on the whole recordings, and its answer at each place is compared with the teachers' labels, once.
- **The current system is the baseline** and is scored at that same moment under the same rules, not before.
- **A system tested here must not have learnt from this pool.** That rules out training or tuning on the old Tarteel public dataset and on the publisher's sister sets (`user_recited_verses_1x`, `_2x`, `_partial`, `_ood`), which come from the same source and may hold the same recordings or the same people.
- **Every opening is written into the table below** before its result is read: date, commit, system, what was scored.
- **Changing the purpose is the owner's decision.** If a page is ever to be used for fitting, that is written here first, and that page is no test page from then on. The pages hold different voices, so the others stay a test.
- **A copy of the selected recordings** is kept with the private key in the project files, with the source's credit, so that the test does not depend on the dataset staying online.

| Date | Commit | System | What was scored |
|---|---|---|---|
| | | | |

## 11. What this set cannot show

- How a system does on the weakest readers, who were filtered out by the publisher.
- Anything about a noon before other letters, or about other rules.
- More than the teachers can: where two teachers disagree, no system can be called right or wrong.
- Whether voices are people. Two people who sound alike count as one voice, and one person on two phones may count as two.

## 12. Amendments

**A1, 23 Dec. Made after the check of section 7 on the readers with ids, and before any recording of this set was given to a voice model.**

The check failed for `microsoft/wavlm-base-plus-sv`. On the two held-out halves the agreement is 0.64 and 0.59 (line: 0.8), and the method finds 48% and 42% too many groups (line: 20%). The pair distances show why: for a good share of pairs that model cannot tell one reader from two (equal error rate 6% in QDAT, 16% in RecordQuran, 9% in RetaSy). Its speaker head was trained on 1,211 speakers.

By the rule as written, no groups would be written now. Before that is accepted, one more model is tried under the same check: the WeSpeaker ResNet34 (`Wespeaker/wespeaker-voxceleb-resnet34-LM`, revision `f0c48c298fd835726c27956a5d617bad7115627e`, CC BY 4.0, trained on 5,994 speakers), run from its ONNX file on 80 mel bands with the mean over time removed, as its authors run it.

Everything else stays: the first 20 seconds of a recording, the same sample of readers, the same halves, the same grid, average linkage on the cosine distance, the same two lines. If it passes, its threshold is frozen and pushed before this set is grouped. If it fails, no groups are written, and no third model is tried.

A second model tried after the first was seen to fail makes the check a little easier to pass than it reads. The report says so.

**A2, 23 Dec. A look at the voice groups that these rules did not name. Made after the groups were written and before the set was built. It changes no group, page, clip or rule.**

At the frozen threshold the 985 recordings fall into 285 groups, and the largest holds 236 of them. That is 24.0% of the recordings, under the quarter of section 6, so the pages are dealt by voice group as written. A group of that size raises a question the rules did not foresee: is it one voice, or recordings that only share a microphone? Two things were compared with readers whose id is known (`voices_look.py`, `results/part3_voices.json`):

- **How far apart the group's recordings lie in the speaker model.** The middle nine tenths of its pairs lie at 0.17 to 0.38, median 0.26. Pairs of one known RecordQuran reader lie at 0.12 to 0.49, median 0.25, and pairs of two readers at a median of 0.84. A group cut at 0.32 is close-knit by construction, so this says little alone.
- **How steady the pitch is from one recording to the next.** The median pitch of the first 20 seconds of each recording was measured (Praat's method, 60 to 500 Hz). The middle half of the group's 236 recordings lies within 2.5 semitones. For eight known readers with 26 to 60 recordings each it is 0.4 to 4.3 semitones. For random draws of 236 recordings from the whole set it is 5.1 to 6.8.

So the group behaves as one known reader does. That is not proof. The speaker model hears pitch too, and all 236 recordings have the same stored format (44.1 kHz, two channels), as one person's recordings would and as one version of the app would. Nobody listened.

Nothing of section 5 was read for this. Pitch is taken from the start of a recording, not at any place, and the result file holds no recording and no reader id.

**A3, 23 Dec. The pages record how each clip is played, and say so. Made after the set was built and before any zip of it went to anyone. It changes no task, clip, name, order, repeat, key or rule, and nothing of section 5 was read for it.**

The owner of the project chose, for the second teacher's copy of the earlier sets, that the pages record how each clip is played and that the teacher is told. On the request of the project's coordinator the same is applied to this set before its first teacher gets it. The owner was told, so that he can have it taken out again before the set is sent.

- **What changes.** `scripts/ikhfa/reissue.py add-listening` writes each of the four zips again. The page counts, for every clip, how often it was started and how many seconds of it were played, and saves the two numbers as two more columns of the label file (`plays`, `seconds_played`). The page says so in English and in Arabic, and so does a line added at the end of both instruction files. The page sends nothing anywhere: the record travels only in the file the teacher returns.
- **What does not change.** Every other file of each zip is copied byte for byte: the clips, `tasks.csv`, `labels_TEMPLATE.csv`, the credits and the font licence. In the page, the list of clips and their order, the words shown, the answers offered, the storage key and the name of the label file are the same. A comparison by separate code finds eight insertions in each page and nothing removed. The private key, the voice groups, the counts and the copy of the recordings are untouched.
- **What the record is.** A description of how the page was used. It is no label and no part of any score: `kit3_score.py` prints the same with and without the two columns. `reissue.py listening` reads it when a file returns: the clips never started, those played for less than half or less than the whole of their length, and the same by quarter of the page. A clip played in another player leaves no record, and the record does not say how well anyone listened.
- **No label is left out because of it under these rules.** If labels are ever to be left out or weighted by the record, the rule for that is written here as an amendment before any system is scored on this set, so that it cannot be chosen with a result in view.
- **Every teacher of this set gets these pages**, so that they work under the same condition.
- **Checked.** On each of the four pages in a browser: a clip played once to its end is recorded with one start and its length to within 0.01 s (5.66, 5.20, 3.39 and 5.25 s), played twice with twice its length, and about one second of playing as 0.9 s. A clip answered without being played has no record. The record is kept over a reload and comes back from a saved file. A note with a line break leaves every row of the file with its seven columns. There was no page error, and a second run of the tool gives the same zips.

## 13. Commands

```sh
python scripts/ikhfa/part3_cols.py REVISION COLS.json                            # done before this file: the columns that are not audio
python scripts/ikhfa/part3_select.py COLS.json scripts/ikhfa/part3_list.json     # done before this file: the 985 rows and their places
python scripts/ikhfa/part3_fetch.py scripts/ikhfa/part3_list.json SHARDS AUDIO   # the selected rows' audio, shard by shard
python scripts/ikhfa/sites.py MODEL CACHE scripts/ikhfa/part3_list.json AUDIO SITES 75 2 placement   # where each nasal lies, nothing else
python scripts/ikhfa/voices.py embed LIST.json AUDIO_ROOT OUT.npz 4 capped MODEL   # one embedding per recording (embed-qdat for QDAT)
python scripts/ikhfa/voices.py fit scripts/ikhfa/voices_frozen.json qdat=Q.npz recordquran=R.npz retasy=T.npz   # threshold from readers with ids
python scripts/ikhfa/voices.py group scripts/ikhfa/voices_frozen.json EMB.npz VOICES.json            # this set, after the frozen file is pushed
python scripts/ikhfa/voices_look.py pitch AUDIO LIST.json PITCH.json [TOP CAP]                       # amendment A2: median pitch per recording
python scripts/ikhfa/voices_look.py report VOICES.json EMB.npz PITCH.json KNOWN_EMB.npz KNOWN_PITCH.json OUT.json LIST.json FETCHED.json
python scripts/ikhfa/kit3.py OUT SITES AUDIO scripts/ikhfa/part3_list.json --voices VOICES.json --zips
python scripts/ikhfa/kit3_score.py OUT/_analyst/PRIVATE_key.csv A.csv [B.csv]    # teachers against themselves and each other only
python scripts/ikhfa/reissue.py add-listening OUT-set1_HOLD_until-approved.zip NEW.zip             # amendment A3: the same zip with a record of listening
python scripts/ikhfa/reissue.py listening labels3_appusers-1_A.csv NEW.zip                          # amendment A3: what was played, by quarter of the page
```
