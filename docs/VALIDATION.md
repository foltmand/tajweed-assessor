# Validation

Every number below comes from an actual run. Nothing is estimated.

**Bottom line (round 4, 15 Dec): the module still does not reach zero false flags, and the earlier "59 / 3" did not hold up on voices it had never heard.**
- On **20 EveryAyah reciters never used for tuning** (319 recordings of the evaluation ayat), the round-3 code gives **459 teacher-mode and 120 learner-mode false flags**. The 8-voice result was overfitted.
- Round 4 removes most of them at the source. With confidence calibration it leaves **11 teacher-mode and 5 learner-mode flags**, plus **105 / 21 "unsure"** findings that a teacher should check.
- **Recall is kept only if "unsure" counts.** On QDAT, flags plus unsure keep round-4 recall: munfasil 0.58, ghunnah 0.82, ikhfa 0.57. Confident flags alone catch far less: 0.31, 0.18 and 0.03. At the error rate that zero false flags requires, the current measures cannot separate most learner errors from what certified reciters do.
- Neither human check has been done yet. The kits are ready (see "Human checks").

## Round 4: why each false flag happens, and fixes at the source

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

## Human checks (kits ready in the project files, `tajweed-assessor/human-kits/`)
- **Blind teacher set:** 298 clips (2.5-3.5 h per teacher) from held-out reciters and QDAT learners. It is stratified by system verdict (flag / unsure / pass) and includes 27 repeated clips to measure each teacher's self-agreement. `tajweed kappa` now also reports self-agreement and how often teachers call flag, unsure and pass items errors.
- **Gold boundaries:** 200 recordings (160 reciters, 40 QDAT) as Praat TextGrids pre-filled by the aligner, with `GOLD_PROTOCOL.md`. `tajweed boundary-error` reports the median, p90 and share within 20 ms per phone class. **Boundary error has not been measured** until a person corrects these files.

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

Raw outputs are in `validation-results/` next to the zip in the project files (`round1/`, `round2/` and `round3/`).
