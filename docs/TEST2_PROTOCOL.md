# Test 2: a second clean test, on reciters from another site

This file was written and pushed **before any recording of the test reciters was downloaded**. It fixes what is tested, on whom, how the recordings are cut, what is counted and how the result is read. It does not change once the test has started. Anything that had to be done differently is listed as a deviation in the report ([`VALIDATION.md`](VALIDATION.md)).

## 1. What the test asks

Round 5 was tested once on 20 EveryAyah reciters it had never seen and gave no flag on the 16 evaluation ayat. Those reciters are used up, and three things were left open:

1. **One site.** Every recording so far, for tuning and for testing, came from EveryAyah.
2. **Words not checked.** A word at the start or end of a recording was sometimes reported as "not found" and so was not judged (8 of 1,439 words in that test).
3. **Two flags outside the planned ayat.** A six-count madd was flagged as too short in 2:1 (Qatami) and, once the unfound words were put back, in 1:7 (Hani ar-Rifaʿi). Both are alignment errors.

The question is whether "no flag on a certified reciter" holds for new people, recorded and published elsewhere, for the system as delivered and for a system in which points 2 and 3 are fixed.

This test measures false flags only. Every reading is presumed correct, so it says nothing about how many real errors the system finds. Recall on learners (QDAT) is not part of the test.

## 2. The two systems

| | System A: as delivered | System B: fixed |
|---|---|---|
| Commit | `6cadedb` | `d9b99ff` |
| Git tree of the package folder `tajweed_assessor/` | `893d1d8` | `3e9f15f` |
| Pooled norms, boundary tables, settings | `data/muaalem_norms.json` from 21 tuning reciters, flag beyond every certified value by 1.5 spreads and 3.5 from the median | the same files, unchanged |

System B is system A with two changes. Both were built and checked only on recordings that had already been used.

- **Reading a recording again** (`Assessor.edge_pads`). The model does not hear the first or last word of a recording that is cut right at the speech. When the reading plan cannot be judged, or the ayah's first or last word was not found, the recording is read again with 0.24 s and then 0.48 s of silence added at both ends. The padded model output is cut back to the recording's own frames. It replaces the first reading if its plan can be judged and finds more of the ayah's words. A recording whose first and last words were found is never read twice, so for it system B gives exactly what system A gives.
- **Loose boundaries** (`Assessor.loose_boundary`). On a very long vowel the model writes its madd letters within the first second and nothing until the next consonant. The aligner puts the boundary at the largest spectral change inside that blank stretch, which need not be the real boundary. The stretch is now kept with both sounds, and a length flag stands only if it still holds at the most favourable place for the boundary inside the stretch. Otherwise it is given as "unsure". Boundaries and measured lengths do not change. This step can only turn a flag into "unsure".

### What was known before the test

All on recordings that were already used. Flags are confident flags, teacher mode / learner mode.

| Recordings (already used) | System A | System B |
|---|---|---|
| 21 tuning reciters × 80 ayat, each reciter left out of the pools in turn | 0 / 0 flags, 483 / 260 unsure, 21 of 7,159 words not found, 1 recording not followed | 0 / 0 flags, 483 / 258 unsure, 3 of 7,161 words not found, 0 not followed |
| 4 other-style sets × 80 ayat | 0 / 0 flags, 121 / 45 unsure, 3 words not found, 3 not followed | 0 / 0 flags, 121 / 45 unsure, 1 word not found, 2 not followed |
| First held-out test, 20 reciters × 16 evaluation ayat | 0 / 0 flags, 162 / 93 unsure, 8 of 1,439 words not found, 3 not followed | 0 / 0 flags, 164 / 96 unsure, 4 of 1,445 words not found, 0 not followed |
| The same 20 reciters × all 28 ayat | 1 / 0 flags (Qatami 2:1), 335 / 182 unsure, 12 of 2,739 words not found | 0 / 0 flags, 337 / 184 unsure, 6 of 2,745 words not found. With the loose-boundary step off: 2 / 0 flags (Qatami 2:1 and Hani ar-Rifaʿi 1:7) |
| QDAT, 1,505 learner clips, teacher mode, recall of confident flags (separated madd / ghunnah / ikhfa) | 0.435 / 0.107 / 0.300, no false flag on these rules | 0.441 / 0.118 / 0.315, no false flag on these rules |
| QDAT, flags and unsure together | 0.716 / 0.841 / 0.666 | 0.724 / 0.875 / 0.678 |
| QDAT, words not found / clips not followed | 73 / 10 | 39 / 5 |
| QDAT, confident flags on rules without labels (unchecked) | 142 | 163 |

Recordings whose result differs between the two systems: only the ones read again (18 tuning, 3 other-style, 10 held-out, 38 QDAT). The loose-boundary step changed two verdicts in all of these recordings: the two six-count madd flags above. It changed nothing on QDAT.

## 3. The source and who is eligible

**mp3quran.net**, through its public API (version 3). The site publishes whole-surah recordings and, for some of them, the start and end time of every ayah.

Read from the site's catalogue on 15 December 2026, with no audio opened (`scripts/test2/select_reciters.py`):

| | Recording sets |
|---|---|
| With ayah times | 138 |
| of these in Hafs ʿan ʿAsim | 104 |
| of these the reciter's murattal recording ("Rewayat Hafs A'n Assem - Murattal") | 97 |
| of these by a reciter already used from EveryAyah (matched by name, list in the script) | 32 |
| **New reciters** | **65** |
| of these with ayah times for all six surahs of the test (1, 2, 5, 112, 113, 114) | 65 |

The site presents these recordings as readings in the riwayah of Hafs. Their reading is presumed correct. I did not verify each reciter's ijazah.

## 4. The draw

The 65 new reciters were put in the order of the site's own numbers and shuffled once with Python's `random.Random(20261216)`. The first 30 are the test reciters. The other 35 are a **reserve that stays untouched** for a later clean test: nothing of theirs is downloaded or judged in this test, and no test reciter is replaced from the reserve. The full record of the draw is `scripts/test2/selection.json`, and running the script again reproduces it.

**Test (30):** Alzain Mohammad Ahmad, Khalid Mohammadi, Ahmad Al Nufais, Mohammad Khalil Al-Qari, Abdulaziz Alturki, Abdulmohsin Al-Obaikan, Hasan Saleh, Abdulrasheed Soufi, Raad Al Kurdi, Saber Abdulhakm, Ibrahim Aldosari, Ahmad Deban, Ibrahim Al-Asiri, Tawfeeq As-Sayegh, Abdulwadood Haneef, Saleh Alsahood, Sayed Ahmad Hashemi, Abdulrahman Al-Majed, Khalid Abdulkafi, Salah Alhashim, Abdullah Khayyat, Muhammad Burhaji, Ahmad Al-Hawashi, Anas Alemadi, Abdul Aziz Al-Ahmad, Ahmed Al-trabulsi, Abdulhadi Kanakeri, Jamaan Alosaimi, Abdulbari Mohammad, Khalid Al-Jileel.

**Reserve (35, not opened):** Adel Ryyan, Neamah Al-Hassan, Hassan Aldaghriri, Saleh Alshamrani, Abdulmohsin Al-Harthy, Dawood Hamza, Issa Omar Sanankoua, Abdullah Al-Khalaf, Emad Hafez, Ahmad Saber, Abdullah Albuajan, Abdulwali Al-Arkani, Mohammad Rashad Alshareef, Abdulaziz Az-Zahrani, Majed Al-Zamil, Mohammad Saleh Alim Shah, Mohammad Albukheet, Abdulrahman Aloosi, Ahmed Amer, Idrees Abkr, Abdelbari Al-Toubayti, Bandar Balilah, Shirazad Taher, Abdulrahman Alsuwayid, Peshawa Qadr Al-Kurdi, Ahmad Talib bin Humaid, Abdullah Al-Mousa, Ahmad Shaheen, Wadeea Al-Yamani, Khalid Almohana, Yousef Bin Noah Ahmad, Mansour Al-Salemi, Saleh Al-Habdan, Ahmad Issa Al Maasaraawi, Zaki Daghistani.

**Rehearsal (8 reciters already used, in their recordings on this site):** Mohammad Al-Tablaway, Abdullah Al-Mattrod, Abdulrahman Alsudaes, Akram Alalaqmi, Hani Arrifai, Nasser Alqatami, Ali Hajjaj Alsouasi, Ibrahim Al-Akdar. Drawn the same way (seed 20261217) from the 32 known reciters. Used to write and try the cutting rule and the scripts. Not part of the result.

## 5. The ayat

As in round 5.

- **Planned test: the 16 evaluation ayat**: 5:109, 112:1–4, 113:1–5, 114:1–6.
- **Wider set: all 28 ayat**: the 16 above and 1:1–7, 2:1–5.

## 6. From surah recordings to ayah clips

The site's times say where an ayah begins and ends, to within a few tenths of a second. A clip is cut with those times and the sound level only. The aligner and the model have no part in it (`scripts/test2/cutlib.py`, `cut.py`).

1. The part of the surah file around the needed ayat (20 s either side) is decoded with ffmpeg at the file's own sample rate and channels. The level is the RMS of 25 ms frames every 10 ms, in dB below the 95th percentile of that stretch.
2. **The pause at a site time.** Take the deepest of the levels −40, −35, −30, −25, −20, −15, −10 dB at which the recording stays quiet for at least 0.15 s within 0.5 s of the site's time, and at that level the quiet stretch nearest to the site's time. (Starting from the deepest level keeps a quiet held sound, such as the last nasal of an ayah, with its ayah.)
3. **The cut** is at the middle of that pause, but a clip keeps at most 0.5 s of pause at either end.
4. A site time within 0.3 s of the start or end of the file is the start or end of the file.
5. **No pause, no clip.** If no such pause exists at the start or at the end of an ayah, the reciter runs it into its neighbour and the ayah is **not cut and not tested**. It is counted and listed. A cut shorter than 0.2 s (site times that lie outside the recording) is not a clip either.
6. A clip is **clear** when both its ends are the file's edge or lie in a pause below −20 dB that lasts at least 0.30 s. The clear clips are reported as a stricter subset next to the main result.
7. Clips are saved as 16-bit WAV at the file's own sample rate and channels. Resampling and mixing to mono are done by the module itself, as for any recording.

A surah file that cannot be downloaded after four tries, or cannot be decoded, is listed, and its ayat are left out for that reciter. No reciter is replaced.

On the 8 rehearsal reciters this rule cut 199 of 224 ayat, 118 of them clear. The 25 not cut are in the four fast, reverberant recordings (Matrood 9, Sudais 11, Hani ar-Rifaʿi 3, Qatami 2).

## 7. Running and counting

- Each system measures every clip once and judges it exactly as in the round-5 held-out test: the bundled pooled norms, both detectors, route `unknown` (the readers' routes of the separated madd are not declared), in teacher mode and in learner mode.
- The model's output for a clip is computed once and used by both systems. System B's second readings use the same model.
- `scripts/test2/run_group.sh test` runs everything and writes the logs and tables. The scripts print the git tree of the package each system ran from.

**A flag** is one entry in the module's list of errors: one rule at one word, with a confident verdict. An "unsure" entry is not a flag.

**Primary outcome.** The number of flags on the planned test (16 evaluation ayat, every clip the cutting rule produced), in teacher mode and in learner mode, for system A and for system B. **The target is zero for each.** Every flag on these reciters counts as a false flag, whatever its cause turns out to be.

**Secondary outcomes**, reported for both systems:
- flags on the wider set of 28 ayat;
- the number of clips and of reciters with a flag;
- "unsure" entries, in total and by rule;
- recordings the system could not follow, and words reported as not found;
- the same counts on the clear clips only;
- system B with the loose-boundary step turned off, to show what that step did;
- ayat that could not be cut, by reciter.

With n clips and no flag, the 95% upper bound on the share of recordings that get a flag is 3 / n. With no flagged reciter among 30, the 95% upper bound on the share of reciters is 9.5%. These bounds are reported with the result.

**What decides between the systems.** System B stays as the module's behaviour if, on the planned test and on the wider set, it has no more flags than system A in either mode, and on the planned test it has no more words not found plus recordings not followed than system A. If not, the two changes are taken out again and reported as not adopted.

**The audit.** Every flag from either system, on either set, is drawn as a spectrogram and read next to its measurements, and given one cause: alignment, measurement, rule, permitted variant, the cut or the site's times, the recording (not the stated ayah or reading, or damaged), or a real slip by the reader. I cannot listen: the audit is from spectrograms and numbers. **The audit does not change any count.** No clip is taken out after the run because of what the module said about it.

**Once.** The test is run one time. If a script fails for a reason that has nothing to do with the module (a download, a file format), the script is repaired, the run is repeated, and this is reported as a deviation. Neither system, the norms, the cutting rule nor this file is changed after the first test recording has been downloaded. After the test these 30 reciters are used and cannot serve as a clean test again.

## 8. Rehearsal result

The whole chain (download, cut, both systems, tables) was run on the 8 rehearsal reciters, who are not new to the system.

| 8 known reciters from the new site | Clips | System A | System B |
|---|---|---|---|
| Planned test (16 ayat) | 118 | 0 / 0 flags, 42 / 22 unsure, 3 of 542 words not found | 0 / 0 flags, 42 / 22 unsure, 2 of 542 words not found |
| Wider set (28 ayat) | 199 | 0 / 0 flags, 85 / 38 unsure, 4 of 1,002 words not found | 0 / 0 flags, 85 / 38 unsure, 3 of 1,002 words not found |
| Planned test, clear clips | 65 | 0 / 0 flags, 15 / 5 unsure, 0 words not found | the same |
| Wider set, clear clips | 118 | 0 / 0 flags, 34 / 14 unsure, 1 word not found | the same |

## 9. What this test cannot show

- It does not measure recall. A system that never flags passes it.
- The clips are cut out of continuous recitation by a rule. A learner's recording of a single ayah starts and ends in silence. Ayat that a reciter joins to their neighbours are left out, so fast, joined recitation is under-represented.
- The readers' certification rests on the site's presentation, not on a check of each ijazah.
- No person has listened to any flag or clip. Teacher agreement (kappa) still needs two teachers' labels on the blind set.
