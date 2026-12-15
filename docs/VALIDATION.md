# Validation

Three checks were specified. Two have been run on real audio (13–14 Dec 2026). The third needs human teachers. Every number below comes from an actual run. Nothing is estimated.

**Bottom line: the module still does not pass, but combining it with the app's check (round 3) helped on every QDAT rule.**
- **Round 3 (14 Dec)** adds a second detector, a rebuild of the Tajweed Mufti server's sound-by-sound check (`phonemes.py`). On QDAT in teacher mode, F1 rose from 0.667 to 0.753 (munfasil), 0.404 to 0.911 (ghunnah mushaddadah) and 0.629 to 0.760 (ikhfa).
- **Reciter false flags** on the 128 held-out recordings: learner mode stays at 3, and teacher mode falls from 62 to 59.
- **Learner mode** now catches 12.5% of QDAT ghunnah errors (precision 0.95), where a doubled noon is read single, which is lahn jali. Munfasil and ikhfa errors are lahn khafi, so learner mode still reports none of them.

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

**Ikhfa follow-up: plain-noon posterior, tried and switched off** (`PhonemeDetector.ikhfa_posterior`, `ikhfa_max`). Greedy decoding often hears the nasal ں even when the reader pronounced a clear noon. This check measured how much plain-noon probability was left in the aligned nasal, P(ن) / (P(ن) + P(ں)), and flagged values above a limit. The tuning reciters (8 voices) all stayed below 2.6e-6, so the tuning rule gave a limit of 1e-5. On QDAT that raised ikhfa recall from 0.660 to 0.832, but precision fell from 0.894 to 0.726. **On 20 EveryAyah reciters never used for tuning, it wrongly flagged 47 of 113 correct ikhfa readings** at 1e-5. It still flagged 21 at 1e-4 and 8 at 1e-3, mostly noon before shin («مِن شَرِّ»). Only 0.1 spared them, and at that limit it adds nothing on QDAT. **It is off by default**, so ikhfa results are the ones in the table below. Data: `validation-results/unseen-reciters/ikhfa_shares.csv` in the project files.

**Ikhfa, round 4: three more checks, none worth switching on.** QDAT has 701 ikhfa errors. The merged module catches 463 of them (0.894 / 0.660). In 235 of the 238 it misses, greedy decoding hears a perfect hidden noon (ںںں). Three further checks were tried. Each limit was fitted on 17 EveryAyah reciters, then tested on 20 reciters never used for tuning (189 correct ikhfa readings, evaluation ayat) and on QDAT:

| Check | Limit (fitted on 17 reciters) | Unseen-expert flags (of 189) | QDAT ikhfa P / R |
|---|---|---|---|
| None (merged module) | | 0 | 0.894 / 0.660 |
| Noon residue P(ن)/(P(ن)+P(ں)) | 0.0155 | 1 | 0.894 / 0.660 |
| Ghunnah head of the model, "not nasal" share | 0.379 | 2 | 0.892 / 0.669 |
| Same, per following letter (ت: 0.329) | per letter | 9 | 0.887 / 0.672 |
| Clear-noon vs hidden-noon CTC likelihood ratio | | (experts all at most −29 nats) | no gain: the missed errors score like correct readings |

Fitting the residue limit on 17 voices instead of 8 moves it from 1e-5 to 0.0155. That spares the unseen experts but removes all of its QDAT gain. The model does not hear the remaining errors: its phoneme head, its ghunnah head and the likelihood ratio all score them like correct readings. 132 of them are in clips whose munfasil and ghunnah are both labelled correct. More recall needs either human relabelling of those clips, to check whether they are audible errors, or a different acoustic model. `MuaalemCTC.sifat()` now exposes the model's attribute heads (ghunnah, tafkhim, qalqalah and others) for such work. Features: `validation-results/ikhfa-round4/` in the project files.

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
| QDAT | `obadx/qdat`, 1,505 recordings, all scored (0 failed to align). The audio is the tail of **5:109** («قالوا لا علم لنا إنك أنت علام الغيوب»), confirmed by decoding the clips. The dataset README names a different verse, which is wrong. Gender: 0 male, 1 female. |

## What was changed

**Round 1 (13 Dec):**
1. The aligner expands targets to the model's script (madd letters repeated per harakah, doubled letters for shaddah, ں, ڇ). It falls back to minimal targets on short audio, and raises `AlignmentError` if even those cannot fit.
2. Frame shift is taken from the audio length (w2v-BERT frames are 40 ms).
3. Blanks inside a held sound stay with the preceding phone up to the first silence.
4. Bug fix: A1-P0 crashed in Praat on very short segments.
5. QDAT: the formant ceiling is set per clip from gender. Unalignable clips are counted and skipped.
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

Raw outputs are in `validation-results/` next to the zip in the project files (`round1/`, `round2/` and `round3/`).
