"""Test 2: judge the stored measurements of one system and print the counts.
usage: judge_test.py GROUP STORE [noguard]      (run with the same code on the Python path as the store was made with)"""
import collections, csv, os, pickle, sys

import paths as P
import t2lib as L
from tajweed_assessor import norms as N
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import PhonemeDetector
from tajweed_assessor.validation import zero_flags as Z

group, store = sys.argv[1], sys.argv[2]
guard = 'noguard' not in sys.argv[3:]
al = L.cached_aligner(); det = PhonemeDetector()
NM = N.Norms.load()
assert NM.kappa_both == 0.75 and NM.kappa == 1.5 and NM.z_flag == 3.5 and len(NM.meta['reciters']) == 21
kw = {} if guard else {'loose_boundary': False}
asr_for = lambda mode, norms, route: Assessor(al, mode=mode, phonemes=det, norms=norms, route=route, abstain=None, **kw)
print('system:', L.system_name(), '' if guard else '(loose-boundary guard off)')
raw = pickle.load(open(store, 'rb'))
recs = [(r, s, a, ms) for r, s, a, ms, err in raw if ms is not None]
man = {(r['slug'], r['surah'], r['ayah']): r for r in L.all_ayat(group)}
names = sorted({r for r, *_ in recs})
EA, WA = set(L.EVAL_AYAT), set(L.WIDER_AYAT)
tag = os.path.basename(store).replace('.pkl', '') + ('' if guard else '_noguard')
outdir = P.WORK / 'out' / group
os.makedirs(outdir, exist_ok=True)
print(group, 'ayat:', len(man), '| not cut:', sum(r['status'] != 'ok' for r in man.values()), '| clips in the store:', len(raw),
      '| failed to measure:', len(raw) - len(recs), '| reciters:', len(names))


def line(r, e):
    return (f'{r[:22]:22s} {e.surah}:{e.ayah} w{e.word_index + 1} «{e.word}» {e.rule_id} {e.failure} [{e.lahn}] {e.detector} '
            f'{e.measure} {e.value:.3f} z {e.z if e.z is None else round(e.z, 2)} pool {e.group} at {e.start:.2f}-{e.end:.2f}s')


def words(sub):
    tot = miss = una = again = 0
    for r, s, a, ms in sub:
        if ms.status != 'ok':
            una += 1; continue
        tot += len(ms.an.utterance.words); miss += len(L.missing_of(ms)); again += any('silence added' in n for n in ms.notes)
    return una, miss, tot, again


out = {}
for lab, ayat, only_clear in (('planned test: 16 evaluation ayat', EA, False), ('wider set: all 28 ayat', WA, False),
                              ('planned test, clips with a clear pause at both ends', EA, True),
                              ('wider set, clips with a clear pause at both ends', WA, True)):
    sub = [x for x in recs if (x[1], x[2]) in ayat and (not only_clear or man[(x[0], x[1], x[2])]['clear'])]
    una, miss, tot, again = words(sub)
    print(f'\n== {lab}: {len(sub)} clips of {len({x[0] for x in sub})} reciters; {una} could not be followed; {miss} of {tot} words not found; '
          f'{again} read again with silence added')
    for mode in ('teacher', 'learner'):
        res = Z.judge(sub, asr_for, mode, set(names), ayat, NM, None, route='unknown')
        flagged = {(r, e.surah, e.ayah) for r, e in res.flags}
        print(f'   {mode:8s} flags {len(res.flags):3d} in {len(flagged)} clips of {len({k[0] for k in flagged})} reciters   unsure {len(res.unsure):4d}')
        out[(lab, mode)] = (len(res.flags), len(res.unsure), len(sub), una, miss, tot, len(flagged), len({k[0] for k in flagged}))
        for r, e in res.flags:
            print('      FLAG', line(r, e))
        if not only_clear:
            rows = []
            for tier, lst in (('flag', res.flags), ('unsure', res.unsure)):
                for r, e in lst:
                    rows.append(dict(tier=tier, reciter=r, surah=e.surah, ayah=e.ayah, word=e.word_index + 1, text=e.word, rule=e.rule_id,
                                     failure=e.failure, lahn=e.lahn, detector=e.detector, measure=e.measure,
                                     value=round(float(e.value), 4) if e.value == e.value else '', z='' if e.z is None else round(e.z, 3),
                                     confidence='' if e.confidence is None else round(e.confidence, 3), start=round(e.start, 3), end=round(e.end, 3),
                                     clear_pauses=man[(r, e.surah, e.ayah)]['clear']))
            cols = ['tier', 'reciter', 'surah', 'ayah', 'word', 'text', 'rule', 'failure', 'lahn', 'detector', 'measure', 'value', 'z',
                    'confidence', 'start', 'end', 'clear_pauses']
            with open(outdir / f'{tag}_{"eval" if ayat is EA else "all28"}_{mode}.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
            cf = collections.Counter(r for r, e in res.flags); cu = collections.Counter(r for r, e in res.unsure)
            cn = collections.Counter(x[0] for x in sub)
            print('      by reciter (clips/flags/unsure): ' + '  '.join(f'{n[:14]} {cn[n]}/{cf[n]}/{cu[n]}' for n in names))
            print('      unsure by rule: ' + ', '.join(f'{k[0]} {k[1]} {v}' for k, v in collections.Counter((e.rule_id, e.failure) for _, e in res.unsure).most_common(12)))
pickle.dump(out, open(outdir / f'{tag}_counts.pkl', 'wb'))
# recordings the system could not follow, and words not found
for r, s, a, ms in recs:
    if ms.status != 'ok':
        print('   could not be followed:', r, f'{s}:{a}', '|', ms.notes[0][:110] if ms.notes else '')
for r, s, a, ms in recs:
    if ms.status == 'ok' and L.missing_of(ms):
        print('   words not found:', r, f'{s}:{a}', L.missing_of(ms), 'of', len(ms.an.utterance.words))
