"""Test 2 helpers.  Which system runs is decided by the code on the Python path:
the round-5 system as delivered (a checkout of commit 6cadedb) or the fixed one."""
import hashlib, json, os, subprocess
from pathlib import Path

import numpy as np

import paths as P

EVAL_AYAT = [(5, 109)] + [(112, a) for a in range(1, 5)] + [(113, a) for a in range(1, 6)] + [(114, a) for a in range(1, 7)]
WIDER_AYAT = [(1, a) for a in range(1, 8)] + [(2, a) for a in range(1, 6)] + EVAL_AYAT


def system_name():
    """Which system is on the Python path: its name, the git tree of its package folder, and where it was loaded from."""
    import tajweed_assessor, tajweed_assessor.assess as a
    root = os.path.dirname(os.path.dirname(os.path.abspath(tajweed_assessor.__file__)))

    def git(*args):
        try:
            return subprocess.run(['git', '-C', root, *args], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''

    tree = git('rev-parse', '--short', 'HEAD:tajweed_assessor') or '?'
    changed = ' WITH UNCOMMITTED CHANGES' if git('status', '--porcelain', '--', 'tajweed_assessor') else ''
    return (('B (fixed)' if hasattr(a, 'EDGE_PADS') else 'A (as delivered)')
            + f", package tree {tree}{changed}, commit {git('rev-parse', '--short', 'HEAD') or '?'}, from {root}")


def model_aligner(threads=4):
    """The aligner as the package builds it (bundled boundary correction and norms), emissions cached on disk."""
    import torch; torch.set_num_threads(threads)
    from tajweed_assessor.align.muaalem import muaalem_aligner
    return muaalem_aligner(P.MODEL, cache_dir=P.CACHE)


class CacheOnly:
    """The model's output read from the cache only (no model in memory)."""
    def __init__(self):
        self.vocab = json.loads((Path(P.MODEL) / 'vocab.json').read_text())['phonemes']
        self.inv_vocab = {i: c for c, i in self.vocab.items()}
        self._memo = (None, None)

    def __call__(self, wav):
        key = hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()
        if self._memo[0] == key:
            return self._memo[1]
        f = Path(P.CACHE) / f'{key}.npy'
        if not f.exists():
            raise FileNotFoundError(f'emission not cached: {key}')
        out = np.load(f)
        self._memo = (key, out)
        return out


def cached_aligner():
    """The same aligner as model_aligner(), with the model's output taken from the cache."""
    from tajweed_assessor.align import CTCAligner
    from tajweed_assessor.align import muaalem as mu
    m = CacheOnly()
    pm = {k: [m.vocab[c] for c in v] for k, v in mu.PHONE_MAP.items()}
    al = CTCAligner(m, pm, blank=0, frame_shift=None, expand=mu._expander(m.vocab), refine=True)
    al.inv_vocab = m.inv_vocab
    return mu.configure(al, corrected=True)


def is_cached(wav):
    key = hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()
    return (Path(P.CACHE) / f'{key}.npy').exists()


def all_ayat(group):
    """Every ayah of the group, cut or not."""
    return json.load(open(P.clip_list(group)))


def clips(group):
    return [r for r in all_ayat(group) if r['status'] == 'ok']


def missing_of(ms):
    for n in ms.notes:
        if n.startswith('not found in the recording: words'):
            return [int(x) for x in n.split('words', 1)[1].split(',')]
    return []
