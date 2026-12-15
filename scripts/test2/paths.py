"""Where test 2 keeps its files.

Set these environment variables before running the scripts in this folder:
  T2_WORK   the site's catalogue and ayah times as fetched, the clip lists, the stored measurements and the results
            (default: ./test2_work)
  T2_DATA   the downloaded recordings and the ayah clips cut from them (default: T2_WORK/data)
  T2_MODEL  a local copy of the model obadx/muaalem-model-v3_2
  T2_CACHE  the model's output for every recording (default: T2_WORK/emissions)
The draw itself (selection.json) is kept next to the scripts."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("T2_WORK", "test2_work")).resolve()
DATA = Path(os.environ.get("T2_DATA", str(WORK / "data"))).resolve()
MODEL = os.environ.get("T2_MODEL", "")
CACHE = os.environ.get("T2_CACHE", str(WORK / "emissions"))
SELECTION = HERE / "selection.json"
API = WORK / "api"                      # the site's answers, one JSON file per request
DOWNLOADS = DATA / "mp3quran"           # <slug>/<surah>.mp3
CLIPS = DATA / "mp3quran_clips"         # <group>/<slug>/<surah><ayah>.wav


def clip_list(group: str) -> Path:
    return WORK / f"clips_{group}.json"
