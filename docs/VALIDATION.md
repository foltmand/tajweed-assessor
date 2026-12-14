# Validation

Three checks were specified. Two have been run on real audio (13–14 Dec 2026). The third needs human teachers. Every number below comes from an actual run. Nothing is estimated.

**Bottom line: the module still does not pass.**
- **Learner mode** is close to the zero-false-flag target: 3 flags on 128 held-out reciter recordings, all qalqalah.
- **Teacher mode** still raises 62 flags on those recordings. The madd timing fix cut madd-related flags from 39 to 14.
- **On QDAT** (teacher mode), munfasil recall doubled to 0.51 at precision 0.96, and ikhfa reached precision 0.87 / recall 0.49. Ghunnah mushaddadah is still weak.
- **Learner mode reports none of the QDAT errors**, because the catalogue classes all three as lahn khafi.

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
pip install -e .[ctc,qdat,dev] safetensors huggingface_hub
tajweed download-everyayah --ayat 1:1-7,2:1-5,5:109,112:1-4,113:1-5,114:1-6 --out data/reciters
# calibration (already built into --aligner muaalem): fit on the tuning ayat only, with
# validation.calibrate.fit(reference built with harakat_calibration=(1, 1))
tajweed build-reference --audio data/reciters --aligner muaalem --out ref.json   # evaluation ayat
tajweed false-flags --audio data/reciters --reference ref.json --aligner muaalem
tajweed qdat --parquet data/qdat --reference ref.json --aligner muaalem --mode teacher
```

Raw outputs are in `validation-results/` next to the zip in the project files (`round1/` and `round2/`).
