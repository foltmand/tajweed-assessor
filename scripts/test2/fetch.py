"""Test 2: download the surah recordings of a group of reads from mp3quran.net (no audio is analysed here).
Surahs 1, 5, 112, 113, 114 whole; of surah 2 only the start of the file (through ayah 5 plus a margin).
A file that cannot be had after four tries is reported and left out (cut.py lists its ayat as "no file").
usage: fetch.py rehearsal|test [workers]"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import paths as P

UA = 'tajweed-validation/1.0'


def curl(args):
    for k in range(4):
        r = subprocess.run(['curl', '-sS', '-L', '--fail', '-A', UA, '--connect-timeout', '30', '--max-time', '1800'] + args,
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(2 ** (k + 1))
    raise RuntimeError(f'curl failed: {args[-1]} {r.stderr.strip()[:200]}')


def head_len(url):
    out = curl(['-I', url])
    n = None
    for line in out.splitlines():
        if line.lower().startswith('content-length:'):
            n = int(line.split(':')[1])
    if n is None:
        raise RuntimeError(f'{url}: the site gave no file length')
    return n


def one(job):
    x, s = job
    d = f"{P.DOWNLOADS}/{x['slug']}"
    os.makedirs(d, exist_ok=True)
    url = f"{x['server']}{s:03d}.mp3"
    dst = f'{d}/{s:03d}.mp3'
    meta = f'{d}/{s:03d}.json'
    if os.path.exists(meta):
        return (x['slug'], s, 'have', json.load(open(meta))['bytes'])
    total = head_len(url)
    if s == 2:
        t = json.load(open(f"{P.API}/timing_{x['read']}_2.json"))
        end5 = max(a['end_time'] for a in t if a['ayah'] == 5)
        dur = max(a['end_time'] for a in t)
        want = min(total, int((end5 + 15000) / dur * total * 1.25) + 400000)
        curl(['-r', f'0-{want - 1}', '-o', dst, url])
    else:
        want = total
        curl(['-o', dst, url])
    got = os.path.getsize(dst)
    if got != want:
        os.remove(dst)
        raise RuntimeError(f'{url}: got {got} bytes, wanted {want}')
    json.dump(dict(url=url, bytes=got, file_bytes=total, partial=(got != total)), open(meta, 'w'))
    return (x['slug'], s, 'new', got)


if __name__ == '__main__':
    sel = json.load(open(P.SELECTION))
    group = sys.argv[1]
    reads = sel['rehearsal_known_reciters'] if group == 'rehearsal' else sel['test']
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = [(x, s) for x in reads for s in (1, 112, 113, 114, 2, 5)]
    t0 = time.time(); tot = 0; bad = []
    with ThreadPoolExecutor(nw) as ex:
        futs = [(j, ex.submit(one, j)) for j in jobs]
        for j, f in futs:
            try:
                slug, s, st, n = f.result()
                tot += n
            except Exception as e:
                bad.append((j[0]['slug'], j[1], repr(e)[:300]))
                print('FAIL', bad[-1], flush=True)
    print(group, len(reads), 'reads', len(jobs), 'files', round(tot / 1e6), 'MB', len(bad), 'failed', round(time.time() - t0), 's', flush=True)
