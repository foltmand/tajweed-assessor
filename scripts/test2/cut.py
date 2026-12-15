"""Test 2: cut the site's surah recordings into ayah clips (see cutlib.py for the rule).
usage: cut.py rehearsal|test"""
import collections, json, os, sys

import soundfile as sf

import cutlib as K
import paths as P


def cut_surah(group, x, s, ayat):
    """One row per ayah.  status 'ok' and a clip file, or why the ayah has no clip."""
    path = f"{P.DOWNLOADS}/{x['slug']}/{s:03d}.mp3"
    base = dict(group=group, slug=x['slug'], read=x['read'], name=x['name'], surah=s)

    def none(why):
        return [dict(base, ayah=a, status=why, clear=False) for a in ayat]

    if not (os.path.exists(path) and os.path.exists(path[:-4] + '.json')):
        return none('no file')
    tm = K.timing(x['read'], s)
    if any(a not in tm for a in ayat):
        return none('no site time')
    meta = json.load(open(path[:-4] + '.json'))
    t0, t1 = tm[ayat[0]][0] - K.MARGIN, tm[ayat[-1]][1] + K.MARGIN
    try:
        y, sr, off = K.decode_region(path, t0, t1)
    except RuntimeError as e:
        print('  ', e, flush=True)
        return none('file could not be decoded')
    m = K.mono(y); lv = K.level(m, sr)
    got_end = off + len(m) / sr
    # the length of the whole file: known from the decode when the region reached its end
    whole = (not meta['partial']) and got_end < t1 - 0.05
    dur = got_end if whole else 1e9
    out = f"{P.CLIPS}/{group}/{x['slug']}"
    os.makedirs(out, exist_ok=True)
    rows = []
    for a in ayat:
        c0, g0, w0, l0, k0 = K.boundary(lv, tm[a][0], off, dur, 'start')
        c1, g1, w1, l1, k1 = K.boundary(lv, tm[a][1], off, dur, 'end')
        row = dict(base, ayah=a, site_start=tm[a][0], site_end=tm[a][1],
                   cut_start=round(c0, 3), cut_end=round(min(c1, got_end), 3), start=w0, end=w1,
                   gap_start=None if g0 is None else round(g0, 3), gap_end=None if g1 is None else round(g1, 3),
                   gap_start_db=l0, gap_end_db=l1, sr=sr, channels=int(y.shape[1]))
        row['status'] = 'ok' if w0 != 'none' and w1 != 'none' else ('no gap at the start' if w0 == 'none' else 'no gap at the end')
        if w0 == 'none' and w1 == 'none':
            row['status'] = 'no gap at either end'
        i0, i1 = int(round((c0 - off) * sr)), int(round((min(c1, got_end) - off) * sr))
        if row['status'] == 'ok' and i1 - i0 < int(0.2 * sr):
            row['status'] = 'site times outside the recording'
        row['clear'] = bool(row['status'] == 'ok' and k0 and k1)
        if row['status'] == 'ok':
            f = f"{out}/{s:03d}{a:03d}.wav"
            sf.write(f, y[i0:i1], sr, subtype='PCM_16')
            row['file'] = f; row['seconds'] = round((i1 - i0) / sr, 3)
        rows.append(row)
    return rows


if __name__ == '__main__':
    group = sys.argv[1]
    sel = json.load(open(P.SELECTION))
    reads = sel['rehearsal_known_reciters'] if group == 'rehearsal' else sel['test']
    rows = []
    for x in reads:
        for s, ayat in K.AYAT.items():
            rows += cut_surah(group, x, s, ayat)
    json.dump(rows, open(P.clip_list(group), 'w'), ensure_ascii=False, indent=0)
    st = collections.Counter(r['status'] for r in rows)
    print(group, len(reads), 'reads', len(rows), 'ayat:', dict(st), '| clear pauses at both ends:', sum(r['clear'] for r in rows))
    for x in reads:
        rr = [r for r in rows if r['slug'] == x['slug']]
        print(f"  {x['slug']:22s} clips {sum(r['status'] == 'ok' for r in rr):2d}/28  clear {sum(r['clear'] for r in rr):2d}  not cut: "
              + ' '.join(f"{r['surah']}:{r['ayah']}" for r in rr if r['status'] != 'ok'))
