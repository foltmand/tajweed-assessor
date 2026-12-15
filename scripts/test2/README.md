# Test 2 scripts

The scripts that ran the second clean test (reciters from mp3quran.net). The rules of the test are in [`docs/TEST2_PROTOCOL.md`](../../docs/TEST2_PROTOCOL.md), the result in [`docs/VALIDATION.md`](../../docs/VALIDATION.md).

| File | What it does |
|---|---|
| `select_reciters.py` | Reads the site's catalogue and ayah-time lists, finds the eligible reciters and draws the test, reserve and rehearsal groups. Writes `selection.json`. Opens no audio. |
| `selection.json` | The record of the draw. |
| `fetch.py` | Downloads the surah recordings of one group. |
| `cutlib.py`, `cut.py` | Cut the surah recordings into ayah clips with the site's times and the sound level. Write the list of clips. |
| `run_test.py` | Runs the model on every clip, then measures every clip with whichever system is on the Python path. |
| `judge_test.py` | Judges the stored measurements and prints the counts and tables. |
| `compare_systems.py` | Lists where the two systems differ. |
| `run_group.sh` | Runs both systems on one group, in order. |
| `paths.py`, `t2lib.py` | Folders (from environment variables) and shared helpers. |

## Running it

Needs the package with its `ctc` and `phonemes` extras, `soundfile`, `ffmpeg`, `curl`, a local copy of the model `obadx/muaalem-model-v3_2`, and a second checkout of the system as delivered:

```sh
git worktree add ../sysA 6cadedb

export T2_WORK=/path/to/work T2_DATA=/path/to/audio T2_MODEL=/path/to/muaalem-model T2_CACHE=/path/to/emissions
export T2_SYSTEM_A=$(cd ../sysA && pwd)

cd scripts/test2
python select_reciters.py        # reproduces selection.json while the site's lists are unchanged
python fetch.py rehearsal 4 && python cut.py rehearsal && ./run_group.sh rehearsal
python fetch.py test 4      && python cut.py test      && ./run_group.sh test
```

Results are written to `$T2_WORK/out/<group>/`: `judge_A.log`, `judge_B.log`, `judge_B_noguard.log`, `compare.log` and one table of flags and unsure entries per system, set and mode.

The recordings belong to the site and its reciters and are not part of this repository.
