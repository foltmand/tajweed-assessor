"""The 35 reserve reciters (scripts/test2/selection.json, never opened before): 5:109 only.

To be run once, and only for a test that passed on the sealed speakers (docs/IKHFA_HELD_NOON_PROTOCOL.md).

    python reserve.py fetch WORK    the site's ayah times and the recording of surah 5 for each reserve read
    python reserve.py cut WORK      cut 5:109 by the test-2 rule (scripts/test2/cutlib.py), with the weakest
                                    pause level left out: a pause is -15 dB or deeper
                                    -> WORK/clips/<slug>_005109.wav, WORK/clips.json, WORK/list.tsv
The clips then go through module_run.py (list.tsv).  No audio is analysed by this script beyond the sound
level used to place the cuts.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST2 = HERE.parent / "test2"
API = "https://www.mp3quran.net/api/v3/"
UA = "tajweed-validation/1.0"
SURAH, AYAH = 5, 109


def curl(args):
    for k in range(4):
        r = subprocess.run(["curl", "-sS", "-L", "--fail", "-A", UA, "--connect-timeout", "30", "--max-time", "1800"] + args,
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(2 ** (k + 1))
    raise RuntimeError(f"curl failed: {args[-1]} {r.stderr.strip()[:200]}")


def reserve():
    return json.loads((TEST2 / "selection.json").read_text())["reserve"]


def fetch(work):
    work = Path(work)
    (work / "api").mkdir(parents=True, exist_ok=True)
    (work / "mp3").mkdir(exist_ok=True)

    def one(x):
        t = work / "api" / f"timing_{x['read']}_{SURAH}.json"
        m = work / "mp3" / f"{x['slug']}_{SURAH:03d}.mp3"
        try:
            if not t.exists():
                t.write_text(curl([f"{API}ayat_timing?surah={SURAH}&read={x['read']}"]), encoding="utf-8")
            if not m.exists():
                curl(["-o", str(m) + ".part", f"{x['server']}{SURAH:03d}.mp3"])
                os.replace(str(m) + ".part", m)
            return x["slug"], m.stat().st_size
        except Exception as e:                  # noqa: BLE001  (reported, not hidden)
            return x["slug"], f"FAILED {e!r}"[:200]
    with ThreadPoolExecutor(6) as ex:
        for slug, got in ex.map(one, reserve()):
            print(slug, got, flush=True)


def cut(work):
    import soundfile as sf
    work = Path(work)
    os.environ["T2_WORK"] = str(work)           # cutlib reads the site's times from T2_WORK/api
    sys.path.insert(0, str(TEST2))
    import cutlib as K
    K.GAP_LEVELS = tuple(v for v in K.GAP_LEVELS if v <= -15.0)      # the weakest level (-10 dB) is not a pause
    (work / "clips").mkdir(exist_ok=True)
    rows = []
    for x in reserve():
        row = dict(slug=x["slug"], read=x["read"], name=x["name"])
        path = work / "mp3" / f"{x['slug']}_{SURAH:03d}.mp3"
        try:
            if not path.exists():
                raise RuntimeError("no file")
            tm = K.timing(x["read"], SURAH)
            if AYAH not in tm:
                raise RuntimeError("no site time")
            t0, t1 = tm[AYAH]
            y, sr, off = K.decode_region(str(path), t0 - K.MARGIN, t1 + K.MARGIN)
            lv = K.level(K.mono(y), sr)
            c0, g0, w0, l0, k0 = K.boundary(lv, t0, off, 1e9, "start")
            c1, g1, w1, l1, k1 = K.boundary(lv, t1, off, 1e9, "end")
            row.update(site_start=t0, site_end=t1, cut_start=round(c0, 3), cut_end=round(c1, 3), start=w0, end=w1,
                       gap_start_db=l0, gap_end_db=l1, clear=bool(k0 and k1))
            if w0 == "none" or w1 == "none":
                raise RuntimeError("no pause of -15 dB or deeper at the " + ("start" if w0 == "none" else "end"))
            i0, i1 = int(round((c0 - off) * sr)), int(round((c1 - off) * sr))
            f = work / "clips" / f"{x['slug']}_{SURAH:03d}{AYAH:03d}.wav"
            sf.write(f, y[i0:i1], sr, subtype="PCM_16")
            row.update(status="ok", file=str(f), seconds=round((i1 - i0) / sr, 3))
        except RuntimeError as e:
            row["status"] = str(e)[:200]
        rows.append(row)
        print(row["slug"], row["status"], row.get("seconds"), flush=True)
    (work / "clips.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    with open(work / "list.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{r['slug']}\t{r['file']}\t{SURAH}\t{AYAH}\n" for r in rows if r["status"] == "ok")
    print(sum(r["status"] == "ok" for r in rows), "of", len(rows), "cut; clear pauses at both ends:", sum(r.get("clear", False) for r in rows))


if __name__ == "__main__":
    {"fetch": fetch, "cut": cut}[sys.argv[1]](sys.argv[2])
