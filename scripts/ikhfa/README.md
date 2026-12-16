# Held clear noon study: scripts

The scripts behind [`docs/IKHFA_HELD_NOON.md`](../../docs/IKHFA_HELD_NOON.md). The rules, set before any fitting, are in [`docs/IKHFA_HELD_NOON_PROTOCOL.md`](../../docs/IKHFA_HELD_NOON_PROTOCOL.md).

| File | What it does |
|---|---|
| `seal.py`, `split.json` | Draws the sealed third of the speakers and reciters by seed. Opens no audio. |
| `dupes.py`, `persons.json` | Finds QDAT recordings stored more than once, and the people listed under more than one speaker id. |
| `reproduce_bench.py` | The muaalem authors' ikhfa result on the 159 qdat_bench clips, with their model and their scoring rule. |
| `extract.py` | One model pass per recording: where «أَنتَ» is, the plain-noon share, every encoder layer around the word, and the word's audio. |
| `wavlm.py` | WavLM-large layer outputs over the saved audio. |
| `render_marks.py`, `marks/` | Spectrogram sheets for marking by hand, and the 60 marks with what was seen on each sheet. |
| `measures.py` | The Parselmouth measures of the vowel, the nasal and the ta. |
| `tables.py` | One table per group of speakers (development or sealed): measures and layer averages per clip. |
| `lib.py` | Shared: who is sealed, each clip's kind, which speaker ids are one person, the bootstrap. |
| `analyse.py` | Cross-validation on the development speakers, freezing, and the single scoring of the sealed speakers. |
| `frozen.json`, `frozen.npz` | The systems and limits as frozen before the sealed speakers were scored. |
| `freeze_config.json` | The choices made on the development speakers that `analyse.py freeze` turns into the frozen systems. |
| `share_rule.py`, `module_run.py` | The plain-noon share rule applied to the module's report from outside the package, and the run that records the report without and with it. Since the rule passed and went into the package, the run also records whether the package gives the same report. |
| `reserve.py` | Fetches and cuts 5:109 of the 35 reserve reciters (run only for a test that passed on the sealed speakers). |
| `kit.py`, `kit_kappa.py` | The blind set for two teachers, and kappa from the labels they return. |
| `single_measures.py` | Each measure on its own, development speakers. |
| `posthoc.py`, `effect.py`, `share_detail.py` | Looked at after the tests, nothing set from them: scores by group, the rule's effect on every QDAT clip, and what the model's output holds over the nasal. |
| `render_examples.py`, `render_scores.py`, `render_curve.py` | The pictures in the report. |
| `results/` | Every result file the report quotes (listed at the end of the report). |

## Order of a run

Needs the package with its `ctc` and `phonemes` extras, `praat-parselmouth`, `scikit-learn`, `soundfile`, `pyarrow`, `transformers`, and local copies of `obadx/qdat`, `obadx/qdat_bench`, `obadx/muaalem-model-v3_2` and `microsoft/wavlm-large`. `W` is a work folder.

```sh
python seal.py QDAT_BENCH_PARQUET ROUND5_SPLIT_JSON TEST2_SELECTION_JSON    # reproduces split.json
python reproduce_bench.py MODEL QDAT_BENCH_PARQUET OUT.json                 # step 1
python extract.py files MODEL W/feat certified name=path.mp3 ...
python extract.py qdat  MODEL QDAT_DIR W/feat
python dupes.py QDAT_DIR                                # reproduces persons.json
python wavlm.py WAVLM W/feat W/wavlm
python tables.py W/feat W/wavlm W/tables development bench
python tables.py W/feat W/wavlm W/tables development all
python analyse.py explore W/tables bench                # and: explore W/tables all GRID.json
python analyse.py freeze W/tables CONFIG.json           # writes frozen.json, frozen.npz; commit and push
python tables.py W/feat W/wavlm W/tables sealed bench   # only now
python tables.py W/feat W/wavlm W/tables sealed all
python module_run.py MODEL CACHE W/sealed_bench.csv . qdat QDAT_DIR IDS.txt
python module_run.py MODEL CACHE W/sealed_certified.csv . files LIST.tsv
python analyse.py sealed W/tables QDAT_ROWS_B.pkl W/out
python analyse.py module W/tables sealed W/sealed_bench.csv W/sealed_certified.csv W/out
python reserve.py ...                                   # only for a test that passed; see its first lines
python module_run.py MODEL CACHE W/reserve.csv . files W/reserve/list.tsv

# after the tests (descriptive)
python posthoc.py W/tables QDAT_ROWS_B.pkl W/out
python single_measures.py W/tables W/out/single_measures.csv
python module_run.py MODEL CACHE W/qdat_all.csv . qdat QDAT_DIR ALL_IDS.txt
python effect.py QDAT_DIR W/qdat_all.csv W/all_certified.csv W/out/qdat_effect.json
python share_detail.py MODEL CACHE QDAT_DIR W/out/share_detail_qdat.csv
python render_scores.py W/out docs/img/held-noon/scores.png
python render_curve.py W/out docs/img/held-noon/curve.png
```

`QDAT_ROWS_B.pkl` is the module's stored verdict on every QDAT clip (project files, `validation-results/ikhfa-kinds/`).
