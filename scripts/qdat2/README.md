# The ghunnah of the doubled noon on QDAT2: scripts

The rules are in [`docs/GHUNNAH_QDAT2_PROTOCOL.md`](../../docs/GHUNNAH_QDAT2_PROTOCOL.md), pushed before the module judged a clip. The result is in [`docs/GHUNNAH_QDAT2.md`](../../docs/GHUNNAH_QDAT2.md).

| File | What it does |
|---|---|
| `index.py` | Reads QDAT2's two label tables and lists the labelled clips of the eleven new ayat. A reader's name becomes a running number, and no name is printed or stored. |
| `run.py` | One module pass per clip, in teacher and in learner mode. Writes one record per clip. Resumable, and can run as several processes. |
| `score.py` | Scores the records against QDAT2's labels: the four lines set beforehand, with intervals over readers, and the same by part, ayah, gender code and age group. |
| `results.json` | The counts and intervals the report quotes. It holds no clip and no label of a single clip. |
| `look.py` | Written after the run. Recounts the result apart from `score.py` (same numbers), and describes what was missed: the clips by label and verdict, the recordings that stop inside the last word, the two flags on clips labelled correct, and the curve of the length alone. |
| `look.json` | What `look.py` printed: counts and measures, no clip id and no name. |

QDAT2 is the Kaggle dataset `annealdahi/quran-reciting-dataset`. Its page shows no licence, and its tables hold readers' names. Neither its audio nor its tables, nor the index and the per-clip records made from them, are in this repository.

```sh
python scripts/qdat2/index.py DATA W/index.json
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 0 2    # one process per half
python scripts/qdat2/run.py MODEL none W/index.json DATA W/run 1 2
python scripts/qdat2/score.py W/run scripts/qdat2/results.json W/per_clip.csv
python scripts/qdat2/look.py W/run W/index.json DATA scripts/qdat2/look.json
```
