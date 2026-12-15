"""Test 2: which mp3quran.net reads are eligible, and which are drawn for the test.
Uses only the site's catalogue and its ayah-timing lists.  No audio is read here.
usage: select_reciters.py  (writes selection.json next to this script)"""
import json, os, random, time, urllib.request

import paths as P

API = 'https://www.mp3quran.net/api/v3/'
UA = {'User-Agent': 'tajweed-validation/1.0'}
SEED = 20261216
N_TEST = 30
SURAHS = [1, 2, 5, 112, 113, 114]
# the same people as the 41 EveryAyah reciters already used for tuning, rehearsal or the first held-out test
USED = {'ibrahim-akhdar', 'abubakr-shatri', 'ahmad-ajmi', 'ahmad-naina', 'akram-alaqmi', 'khalid-qahtani', 'khalifa-tunaiji',
        'saad-ghamdi', 'saud-shuraim', 'sahl-yassin', 'salah-budair', 'salah-bukhatir', 'abdulbasit-abdulsamad',
        'abdulrahman-sudais', 'abdullah-matrood', 'abdullah-basfar', 'abdullah-juhani', 'abdulmohsen-qasim', 'ali-hudhaifi',
        'ali-jaber', 'ali-souissi', 'fares-abbad', 'nasser-qatami', 'nabil-rifai', 'hani-rifai', 'yasser-dosari',
        'muhammad-tablawi', 'muhammad-ayyub', 'muhammad-minshawi', 'muhammad-abdulkareem', 'mahmoud-husary', 'mahmoud-banna',
        'mishary-alafasy', 'maher-muaiqly', 'mustafa-ismail', 'ayman-rushdi-swaid',
        # on EveryAyah but not on this site's Hafs timing list (kept here so the list is complete)
        'karim-mansoori', 'aziz-alili', 'parhizgar', 'muhammad-jibreel', 'yaser-salamah'}


def get(url, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                d = json.loads(r.read().decode('utf-8'))
            json.dump(d, open(cache, 'w'))
            return d
        except Exception as e:
            err = e
            time.sleep(2 ** (k + 1))
    raise err


if __name__ == '__main__':
    os.makedirs(P.API, exist_ok=True)
    reads = get(API + 'ayat_timing/reads', f'{P.API}/reads.json')
    cat = get(API + 'reciters?language=eng', f'{P.API}/reciters_eng.json')['reciters']
    by_server = {m['server'].rstrip('/'): (r['name'], m['name']) for r in cat for m in r['moshaf']}
    rows = []
    for r in reads:
        server = r['folder_url'].rstrip('/')
        slug = server.replace('https://cdn.mp3quran.net/audio/', '').split('/')[0]
        name, moshaf = by_server.get(server, ('?', '?'))
        rows.append(dict(read=r['id'], slug=slug, server=server + '/', name=name, name_ar=r['name'], rewaya=r['rewaya'], moshaf=moshaf,
                         surahs=r['soar_count']))
    hafs = [x for x in rows if x['rewaya'].strip() == 'حفص عن عاصم']
    murattal = [x for x in hafs if x['moshaf'] == "Rewayat Hafs A'n Assem - Murattal"]
    new = [x for x in murattal if x['slug'] not in USED]
    known = [x for x in murattal if x['slug'] in USED]
    # timings must exist for the six surahs of the test
    for x in new + known:
        t = {}
        for s in SURAHS:
            d = get(f"{API}ayat_timing?surah={s}&read={x['read']}", f"{P.API}/timing_{x['read']}_{s}.json")
            t[s] = len([a for a in d if a.get('ayah', 0) >= 1])
        x['timed_ayat'] = t
        x['complete'] = (t[1] >= 7 and t[2] >= 5 and t[5] >= 109 and t[112] >= 4 and t[113] >= 5 and t[114] >= 6)
    elig = sorted([x for x in new if x['complete']], key=lambda x: x['read'])
    rng = random.Random(SEED)
    order = elig[:]
    rng.shuffle(order)
    test, reserve = order[:N_TEST], order[N_TEST:]
    kn = sorted([x for x in known if x['complete']], key=lambda x: x['read'])
    rng2 = random.Random(SEED + 1)
    rng2.shuffle(kn)
    rehearsal = kn[:8]
    json.dump(dict(source='mp3quran.net API v3 (ayat_timing/reads, reciters, ayat_timing)', seed=SEED, surahs=SURAHS,
                   counts=dict(reads=len(rows), hafs=len(hafs), hafs_murattal=len(murattal), new=len(new), eligible=len(elig)),
                   test=test, reserve=reserve, rehearsal_known_reciters=rehearsal,
                   not_complete=[x for x in new if not x['complete']]),
              open(P.SELECTION, 'w'), ensure_ascii=False, indent=1)
    print('reads', len(rows), '| Hafs', len(hafs), '| Hafs murattal', len(murattal), '| new people', len(new),
          '| with timings for the six surahs', len(elig))
    print('not complete:', [(x['slug'], x['timed_ayat']) for x in new if not x['complete']])
    print('TEST (%d):' % len(test), ', '.join(x['slug'] for x in test))
    print('RESERVE (%d):' % len(reserve), ', '.join(x['slug'] for x in reserve))
    print('REHEARSAL, known reciters (%d):' % len(rehearsal), ', '.join(x['slug'] for x in rehearsal))
