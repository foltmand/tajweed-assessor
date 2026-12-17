"""Index of the QDAT2 clips that are new (every folder but aya6, which is QDAT's own 5:109).

QDAT2 is the Kaggle dataset annealdahi/quran-reciting-dataset.  Its label tables carry the readers' names
in their first column, on the first row of each reader's block of takes (ids "s<reader>-<take>"; the reader
numbers are not the same people from one folder to the next, the names are).  A name is used here only to
tell readers apart: each distinct name becomes a running number, and no name is printed or written.  Readers
who share a byte-identical recording are counted as one person.

    python index.py DATA OUT.json

DATA is the unpacked archive (train_dataset/, test_dataset/).  OUT.json gets one record per labelled clip:
split, folder, id, surah, ayah, label (1 = the ghunnah of the doubled noon is there, 0 = it is not), gender
and age as given, person, file, md5 of the file, seconds.  It holds QDAT2's labels, so it stays out of the
repository.
"""
import csv, hashlib, io, json, re, sys, collections
from pathlib import Path

import soundfile as sf

VERSE = {"aya1": (79, 1), "aya2": (79, 2), "aya3": (114, 4), "aya4": (114, 5), "aya5": (114, 6),
         "test-data1": (35, 20), "test-data2": (86, 3), "test-data3": (78, 2), "test-data4": (26, 134),
         "test-data5": (85, 5), "test-data6": (77, 3)}
TABLES = (("train", "train_dataset", "allaya.csv"), ("test", "test_dataset", "alltest_data.csv"))
AUDIO = (".wav", ".ogg", ".ac3", ".mp3", ".m4a")


def norm_name(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def reader_number(cid):
    return re.split(r"[-_]", cid.strip().lower())[0]


def text_of(path):
    """The train table is saved in the Arabic Windows code page, the test table in UTF-8."""
    b = Path(path).read_bytes()
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        return b.decode("cp1256")


def main(data, out):
    data = Path(data)
    person_of, recs, report = {}, [], collections.OrderedDict()
    for split, top, table in TABLES:
        rows = list(csv.reader(io.StringIO(text_of(data / top / table))))
        head = rows[0]
        col = {h: i for i, h in enumerate(head)}
        seen = set()
        name_of = {}                                            # (folder, reader number) -> the block's name
        for r in rows[1:]:
            if len(r) >= len(head) and norm_name(r[0]):
                name_of.setdefault((r[col["ayano"]].strip(), reader_number(r[col["ID"]])), norm_name(r[0]))
        for r in rows[1:]:
            if len(r) < len(head):
                continue
            folder, cid = r[col["ayano"]].strip(), r[col["ID"]].strip()
            if folder not in VERSE:
                continue
            rep = report.setdefault(folder, collections.Counter())
            rep["rows"] += 1
            if (folder, cid) in seen:
                rep["id listed twice"] += 1
                continue
            seen.add((folder, cid))
            lab = r[col["emphasized_noon"]].strip()
            if lab not in ("0", "1"):
                rep["no label"] += 1
                continue
            f = next((data / top / folder / (cid + e) for e in AUDIO if (data / top / folder / (cid + e)).exists()), None)
            if f is None:
                rep["no audio file"] += 1
                continue
            try:
                info = sf.info(str(f))
                sec = info.frames / info.samplerate
            except Exception:                                   # unreadable here; the runner tries its own loader
                sec = None
                rep["duration unreadable"] += 1
            name = name_of.get((folder, reader_number(cid))) or f"no name {folder} {reader_number(cid)}"
            rep["clips of a reader block with no name"] += name.startswith("no name ")
            person = person_of.setdefault((split, name), f"{split[:2]}{len([k for k in person_of if k[0] == split]) + 1:03d}")
            age = r[col["age"]].strip()
            recs.append(dict(split=split, folder=folder, id=cid, surah=VERSE[folder][0], ayah=VERSE[folder][1], label=int(lab),
                             gender=r[col["gender"]].strip(), age=age, person=person, file=str(f.relative_to(data)),
                             md5=hashlib.md5(f.read_bytes()).hexdigest(), seconds=sec))
            rep["clips"] += 1
            rep["label 0 (ghunnah missing)"] += lab == "0"
        for folder in VERSE:
            d = data / top / folder
            if d.is_dir():
                have = {x.stem for x in d.iterdir() if x.suffix.lower() in AUDIO}
                report.setdefault(folder, collections.Counter())["audio files with no row"] += len(have - {c for f2, c in seen if f2 == folder})
    same = collections.defaultdict(list)
    for r in recs:
        same[r["md5"]].append(r)
    groups = [g for g in same.values() if len(g) > 1]
    # readers who share a byte-identical recording are one person
    root = {}
    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x
    for g in groups:
        for r in g[1:]:
            root[find(r["person"])] = find(g[0]["person"])
    merged = len({r["person"] for r in recs}) - len({find(r["person"]) for r in recs})
    for r in recs:
        r["person"] = find(r["person"])
    print("readers merged because they share an identical recording:", merged)
    print("groups of byte-identical files:", len(groups), "holding", sum(len(g) for g in groups), "clips;",
          "across two readers:", sum(len({r['person'] for r in g}) > 1 for g in groups),
          "with opposite labels:", sum(len({r['label'] for r in g}) > 1 for g in groups),
          "across two folders:", sum(len({r['folder'] for r in g}) > 1 for g in groups))
    for folder, rep in report.items():
        print(f"{folder:11s} {VERSE[folder][0]}:{VERSE[folder][1]:<4d}", dict(rep))
    for split in ("train", "test"):
        R = [r for r in recs if r["split"] == split]
        print(split, "clips", len(R), "readers", len({r["person"] for r in R}), "label 0:", sum(r["label"] == 0 for r in R),
              "seconds: median %.1f, max %.1f" % (sorted(r["seconds"] or 0 for r in R)[len(R) // 2], max(r["seconds"] or 0 for r in R)))
    kids = [r for r in recs if r["age"].isdigit() and int(r["age"]) < 13]
    print("clips by readers under 13:", len(kids), "readers:", len({r["person"] for r in kids}))
    print("gender codes:", dict(collections.Counter(r["gender"] for r in recs)))
    json.dump(recs, open(out, "w"), ensure_ascii=False)
    print("wrote", out, len(recs), "clips;", "hours %.2f" % (sum(r["seconds"] or 0 for r in recs) / 3600))


if __name__ == "__main__":
    main(*sys.argv[1:3])
