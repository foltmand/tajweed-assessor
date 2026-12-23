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
| `sites.py`, `riwayah.py`, `kit2.py`, `kit2_score.py` | The second part of the blind set, made after the study: the noon before ta in other words and other readers (RecordQuran, RetaSy). `sites.py` finds every hidden noon in a recording of an ayah and what the module says there; `riwayah.py` tells from the heard script which readers drop the hamza the Warsh way; `kit2.py` cuts the clips and writes the label pages; `kit2_score.py` reads the returned labels. |
| `prelabel.py`, `nasal_layer.py`, `prelabel_frozen.json`, `prelabel_frozen.npz`, `prelabel_development_scores.npz` | The model's pre-labels for the teachers' sets, by the rules of [`docs/PRELABEL_PROTOCOL.md`](../../docs/PRELABEL_PROTOCOL.md): a score from layer 4 over the nasal alone, frozen from the development speakers, the gates on certified readings, and the pre-label of every clip. `nasal_layer.py` reads that layer at each placed nasal of a recording. `kit2.py --prelabels` splits the second set by them, and `kit2_score.py` and `kit_kappa.py` decide from the teachers' labels whether a pre-label stands. |
| `part3_cols.py`, `part3_select.py`, `part3_list.json`, `part3_fetch.py`, `voices.py`, `voices_frozen.json`, `voices_look.py`, `kit3.py`, `kit3_score.py` | The third part of the blind set: a sealed test set from app users' recordings, by the rules of [`docs/BLIND_SET_PART3_PROTOCOL.md`](../../docs/BLIND_SET_PART3_PROTOCOL.md). `part3_select.py` lists every recording whose verse has a noon before ta, `part3_fetch.py` downloads them, `sites.py ... placement` finds each nasal and writes nothing that judges it, `voices.py` estimates how many voices the recordings hold (threshold frozen on readers with ids first), `voices_look.py` compares the largest groups with known readers, `kit3.py` builds the pages, the key, the held zips and a copy of the recordings, and `kit3_score.py` compares the teachers with themselves and each other. |
| `reissue.py` | The labelled sets again for a second teacher (section 10 of the report, "A second copy"). `build` takes the four zips the first teacher received and copies every clip byte for byte under a new name into sets with new numbers, a new order of the clips and new repeats, and writes a private map and keys that hold the repeats of both copies. `translate` turns a returned label file back into the first copy's names, so that `kit_kappa.py`, `kit2_score.py` and `tajweed kappa` score both teachers as they are. With `--listen` the pages also note how often and for how long each clip was played, and say so; `listening` reads that record in a returned file. The second teacher's copy is built with it. `add-listening` adds the same record to a set made by another script (the third part's four zips, amendment A3 of its rules): only the page and the two instruction files change. |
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

The second part of the blind set (other words, other readers; section 10 of the report). `LIST.json` names the recordings of ayat that hold a noon before ta, with their surah, ayah and reader:

```sh
python sites.py MODEL CACHE LIST.json AUDIO_ROOT W/sites 75      # one model pass per recording, resumable
python riwayah.py W/riwayah.json W/sites
python kit2.py OUT W/sites AUDIO_ROOT --source recordquran --cap 20 --repeats 20 --first-name d1000 --whole 15 --zips \
               --riwayah W/riwayah.json --font FONT.woff2 --font-licence FONT_LICENCE
python kit2.py OUT2 W/sites2 AUDIO_ROOT2 --source retasy --cap 0 --repeats 10 --first-name e5000 --whole 15 --zips \
               --font FONT.woff2 --font-licence FONT_LICENCE
python kit2_score.py OUT/_analyst/PRIVATE_key.csv labels2_A.csv labels2_B.csv    # when the teachers' files are back
```

With the model's pre-labels (`docs/PRELABELS.md`): `prelabel.py places` writes `PRELABELS.csv` for a built set, and the set is built again with `--prelabels PRELABELS.csv --thin clear,hidden --audit 0.2`. The same clips come out, the second page is split into the teachers' page and a page held back, and the key gains the pre-label columns. `kit_kappa.py ... prelabels=PRELABELS_anta.csv` reads the first set's pre-labels.

The third part of the blind set (a sealed test set; section 10 of the report, "Part 3"). The rules list every command in their last section. In short:

```sh
python part3_select.py COLS.json part3_list.json                                  # the 985 recordings and their 1,132 places
python -I part3_fetch.py part3_list.json SHARDS AUDIO                             # their audio
python sites.py MODEL CACHE part3_list.json AUDIO W/sites 75 2 placement          # where each nasal lies, nothing else
python voices.py embed part3_list.json AUDIO W/voices.npz 4 all wespeaker-resnet34
python voices.py group voices_frozen.json W/voices.npz W/voices.json FETCHED.json # after voices_frozen.json is pushed
python kit3.py OUT W/sites AUDIO part3_list.json --fetched FETCHED.json --voices W/voices.json --zips --keep-recordings \
               --font FONT.woff2 --font-licence FONT_LICENCE
python kit3_score.py OUT/_analyst/PRIVATE_key.csv labels3_A.csv labels3_B.csv     # teachers only; a system is scored by section 10 of the rules
python reissue.py add-listening OUT-set1_HOLD_until-approved.zip NEW.zip          # amendment A3: the same zip, its page keeps a record of listening
python reissue.py listening labels3_appusers-1_A.csv NEW.zip                       # what was played, by quarter of the page
```

A second teacher's copy of the four labelled sets (section 10 of the report, "A second copy"). ZIP is a set's zip as the first teacher received it, KEY its private key:

```sh
python reissue.py build OUT --copy 2 --seed 20261224 --order anta,first,more,r5 \
       --anta anta-blind-set_FOR_TEACHERS.zip anta-blind-set/_analyst/PRIVATE_key.csv \
       --first noon-ta-blind-set_FOR_TEACHERS.zip noon-ta-blind-set/_analyst/PRIVATE_key.csv \
       --more noon-ta-blind-set-more_FOR_TEACHERS.zip noon-ta-blind-set/_analyst/PRIVATE_key.csv \
       --r5 teacher-blind-set-r5_FOR_TEACHERS.zip teacher-blind-set-r5/_analyst/PRIVATE_key.csv --listen
python reissue.py listening OUT/_analyst/MAP_PRIVATE.csv set1_labels_B.csv OUT/teacher2-set1.zip   # what was played, by quarter of the page
python reissue.py translate OUT/_analyst/MAP_PRIVATE.csv set1_labels_B.csv set1_B.csv            # back to the first copy's names
python kit_kappa.py OUT/_analyst/KEY_anta.csv labels_A.csv set1_B.csv prelabels=PRELABELS_anta.csv
python kit2_score.py "OUT/_analyst/KEY_first+more.csv" first_A.csv+more_A.csv set2_B.csv+set3_B.csv
tajweed kappa --key OUT/_analyst/KEY_r5.csv --teacher A=r5_A.csv --teacher B=set4_B.csv --system system_labels.csv
```

A third copy adds `--copy 3 --avoid OUT/_analyst/MAP_PRIVATE.csv`, another seed, order and `--prefixes`, so that its repeats are new again.

`QDAT_ROWS_B.pkl` is the module's stored verdict on every QDAT clip (project files, `validation-results/ikhfa-kinds/`).
