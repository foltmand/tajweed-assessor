"""Read the labels the teachers return for the third part of the blind set (kit3.py).

    python kit3_score.py KIT/_analyst/PRIVATE_key.csv labels3_A.csv [labels3_B.csv]
Several files of one teacher (one per set) may be given joined by a plus sign: A1.csv+A2.csv.

Only the teachers are compared here: each with themselves on the repeats, and two with each other
(Cohen's kappa on what was heard, on clear noon or hidden, on error or not, and on the verdict).
No system is scored.  This set is a sealed test (docs/BLIND_SET_PART3_PROTOCOL.md, section 10): a
system's answers are compared with these labels once, by a script written when that system is frozen,
and this script does not read anything a system said.

Intervals are 95% bootstrap intervals over voice groups, because one person's clips are alike; a key
without voice groups gives intervals over recordings, which are too narrow.  Repeats are used for the
repeat agreement only.
"""
import collections, csv, sys

from kit2_score import CLEAR, ERR, VERDICTS, kap, read

KINDS = ["hidden", "short_clear", "held_clear", "other", "stop"]


def main(key_csv, *specs):
    key = {r["task_id"]: r for r in csv.DictReader(open(key_csv, encoding="utf-8"))}
    by_voice = all(k["voice_group"] for k in key.values())
    unit = {t: (k["voice_group"] if by_voice else k["file"]) for t, k in key.items()}
    print("intervals over", "voice groups" if by_voice else "recordings (no voice groups in the key: too narrow)")
    first = [t for t, k in key.items() if k["repeat"] != "True"]
    sets = sorted({k["page"] for k in key.values()})
    teachers = {s: read(s) for s in specs}
    for name, lab in teachers.items():
        unknown = sorted(set(lab) - set(key))
        get = lambda t, col: (lab.get(t) or {}).get(col, "")
        done = [t for t in first if get(t, "kind") or get(t, "verdict")]
        print(f"\n{name}: {len(done)} of {len(first)} places judged, from {len({unit[t] for t in done})} {'voice groups' if by_voice else 'recordings'}"
              + (f"; {len(unknown)} rows name no task of this set" if unknown else ""))
        print("  heard:", {k: n for k in KINDS + [""] if (n := sum(get(t, "kind") == k for t in done))})
        print("  verdict:", dict(collections.Counter(get(t, "verdict") for t in done)))
        print("  ticked 'another riwayah':", sum(get(t, "other_riwayah") == "yes" for t in done))
        for s in sets:
            print(f"  set {s}: {sum(key[t]['page'] == s for t in done)} of {sum(key[t]['page'] == s for t in first)} judged")
        where = {(k["file"], k["word_index"]): t for t, k in key.items() if k["repeat"] != "True"}
        pairs = [(where[(k["file"], k["word_index"])], t) for t, k in key.items() if k["repeat"] == "True"]
        ts = [b for _, b in pairs]
        col = lambda f: ([f(a) for a, _ in pairs], [f(b) for _, b in pairs])
        kap("own repeats, what was heard", ts, *col(lambda t: get(t, "kind")), KINDS, unit)
        kap("own repeats, clear noon or hidden", ts, *col(lambda t: CLEAR.get(get(t, "kind"), "")), ["hidden", "clear"], unit)
        kap("own repeats, error or not", ts, *col(lambda t: ERR.get(get(t, "verdict"), "")), ["ok", "error"], unit)
    if len(teachers) >= 2:
        (na, la), (nb, lb) = list(teachers.items())[:2]
        print(f"\nbetween {na} and {nb}:")
        for s in sets + [None]:
            ts = [t for t in first if s is None or key[t]["page"] == s]
            if s is None and len(sets) < 2:
                continue
            ga = lambda c: [(la.get(t) or {}).get(c, "") for t in ts]; gb = lambda c: [(lb.get(t) or {}).get(c, "") for t in ts]
            both = sum(1 for x, y in zip(ga("kind"), gb("kind")) if x and y)
            print(" all sets:" if s is None else f" set {s}:", f"{both} places judged by both")
            if both < 2:
                continue
            kap("what was heard", ts, ga("kind"), gb("kind"), KINDS, unit)
            kap("clear noon or hidden", ts, [CLEAR.get(k, "") for k in ga("kind")], [CLEAR.get(k, "") for k in gb("kind")], ["hidden", "clear"], unit)
            kap("error or not", ts, [ERR.get(v, "") for v in ga("verdict")], [ERR.get(v, "") for v in gb("verdict")], ["ok", "error"], unit)
            kap("verdict", ts, ga("verdict"), gb("verdict"), VERDICTS, unit)
            stop = collections.Counter((x == "stop", y == "stop") for x, y in zip(ga("kind"), gb("kind")) if x and y)
            print(f"  a stop between the words: both {stop[(True, True)]}, only {na} {stop[(True, False)]}, only {nb} {stop[(False, True)]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
