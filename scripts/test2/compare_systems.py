"""Test 2: where the two systems differ on one group of clips.
usage: compare_systems.py GROUP        (reads the stores and the result tables that run_group.sh wrote)"""
import collections, csv, pickle, sys

import paths as P
import t2lib as L

group = sys.argv[1]
out = P.WORK / 'out' / group


def table(system, ayat, mode):
    with open(out / f'{group}_{system}_{ayat}_{mode}.csv', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(row):
    return (row['reciter'], row['surah'], row['ayah'], row['word'], row['rule'], row['failure'], row['detector'], row['measure'])


stores = {s: {(r, su, a): ms for r, su, a, ms, err in pickle.load(open(P.WORK / 'store' / f'{group}_{s}.pkl', 'rb'))} for s in 'AB'}
again = sorted(k for k, ms in stores['B'].items() if ms is not None and any('silence added' in n for n in ms.notes))
print(f'{group}: {len(stores["A"])} clips; for {len(again)} of them the fixed system kept a reading with silence added')
for k in again:
    a, b = stores['A'][k], stores['B'][k]
    print(f'   {k[0]} {k[1]}:{k[2]}  A: {"could not be followed" if a.status != "ok" else "words not found " + str(L.missing_of(a))}'
          f'  B: {"could not be followed" if b.status != "ok" else "words not found " + str(L.missing_of(b))}')
for ayat, name in (('eval', 'planned test'), ('all28', 'wider set')):
    for mode in ('teacher', 'learner'):
        ta, tb, tn = table('A', ayat, mode), table('B', ayat, mode), table('B_noguard', ayat, mode)
        for tier in ('flag', 'unsure'):
            ka = collections.Counter(key(r) for r in ta if r['tier'] == tier)
            kb = collections.Counter(key(r) for r in tb if r['tier'] == tier)
            only_a, only_b = ka - kb, kb - ka
            print(f'{name}, {mode}, {tier}: A {sum(ka.values())}, B {sum(kb.values())}; only in A {sum(only_a.values())}, only in B {sum(only_b.values())}')
            if tier == 'flag':
                for k in sorted(only_a):
                    print('      only A:', ' '.join(k))
                for k in sorted(only_b):
                    print('      only B:', ' '.join(k))
        # what the loose-boundary guard did: flags of the fixed system with the guard off that the guard holds back
        kn = collections.Counter(key(r) for r in tn if r['tier'] == 'flag')
        kb = collections.Counter(key(r) for r in tb if r['tier'] == 'flag')
        held = kn - kb
        print(f'{name}, {mode}: flags with the guard off {sum(kn.values())}, held back by the guard {sum(held.values())}')
        for k in sorted(held):
            print('      held back:', ' '.join(k))
