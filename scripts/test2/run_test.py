"""Test 2: run one system on a group of clips.
  run_test.py emit GROUP [A_STORE]     model output of every clip into the cache; with A_STORE also the
                                       padded readings of the clips the fixed system reads again
  run_test.py measure GROUP OUT [workers]   measure every clip with the code on the Python path"""
import pickle, sys, time

import numpy as np

import t2lib as L

_A = None


def assessor():
    global _A
    if _A is None:
        import torch; torch.set_num_threads(1)
        from tajweed_assessor.assess import Assessor
        from tajweed_assessor.phonemes import PhonemeDetector
        _A = Assessor(L.cached_aligner(), abstain=None, phonemes=PhonemeDetector())
    return _A


def one(row):
    try:
        ms = assessor().measure(row['file'], row['surah'], row['ayah'])
        ms.emission = None
        return (row['slug'], row['surah'], row['ayah'], ms, None)
    except Exception as e:
        return (row['slug'], row['surah'], row['ayah'], None, repr(e))


if __name__ == '__main__':
    what, group = sys.argv[1], sys.argv[2]
    rows = L.clips(group)
    t = time.time()
    if what == 'emit':
        from tajweed_assessor.acoustics import load_audio
        al = L.model_aligner(4)
        again = set()
        if len(sys.argv) > 3:
            from tajweed_assessor.assess import EDGE_PADS      # the fixed system's lengths of added silence
            for slug, s, a, ms, err in pickle.load(open(sys.argv[3], 'rb')):
                if ms is None or ms.status != 'ok' or L.missing_of(ms):
                    again.add((slug, s, a))
        n = 0
        for k, r in enumerate(rows):
            y = load_audio(r['file'], 16000)
            if len(sys.argv) > 3:
                if (r['slug'], r['surah'], r['ayah']) not in again:
                    continue
                for pad in EDGE_PADS:
                    m = int(round(pad * 16000))
                    z = np.concatenate([np.zeros(m, np.float32), np.asarray(y, np.float32), np.zeros(m, np.float32)])
                    if not L.is_cached(z):
                        al.emit(z); n += 1
            elif not L.is_cached(y):
                al.emit(y); n += 1
            if k % 50 == 0:
                print(f'  {k}/{len(rows)} clips, {n} new emissions, {round(time.time() - t)} s', flush=True)
        print(group, 'emit:', len(rows), 'clips,', n, 'new emissions,', len(again), 'clips to read again,', round(time.time() - t), 's', flush=True)
    else:
        out = sys.argv[3]
        nw = int(sys.argv[4]) if len(sys.argv) > 4 else 4
        from multiprocessing import Pool
        print('system:', L.system_name(), flush=True)
        with Pool(nw) as p:
            res = p.map(one, rows, chunksize=4)
        pickle.dump(res, open(out, 'wb'))
        bad = [x for x in res if x[-1] is not None]
        print(group, len(res), 'clips measured,', len(bad), 'failed,', round(time.time() - t), 's', flush=True)
        for x in bad[:20]:
            print('   FAIL', x[:3], x[-1][:200])
