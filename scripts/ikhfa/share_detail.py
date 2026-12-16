"""Written AFTER the sealed speakers and the reserve were scored (descriptive, nothing set by it).

What the model's output holds over the nasal of «أَنتَ» for every QDAT clip: the summed probability of
the plain noon (ن), of the hidden noon (ں), and the most probable symbol other than blank.  The share
rule divides the first by the sum of the first two; this shows how much probability that ratio rests on.

    python share_detail.py MODEL CACHE QDAT_DIR OUT.csv
"""
import csv
import sys
import numpy as np

from tajweed_assessor import norms as N
from tajweed_assessor.align.muaalem import muaalem_aligner
from tajweed_assessor.assess import Assessor
from tajweed_assessor.phonemes import NASAL_CHAR, PhonemeDetector
from tajweed_assessor.validation import qdat as Q

import share_rule as R


def main(model, cache, root, out):
    al = muaalem_aligner(model, cache_dir=cache)
    asr = Assessor(al, mode="teacher", phonemes=PhonemeDetector(ikhfa_at={}), norms=N.Norms.load(), route="shatibiyyah", abstain=None)
    inv = al.inv_vocab
    voc = {c: i for i, c in inv.items()}
    word = R.PLACES[0][2]
    w = csv.writer(open(out, "w", newline="", encoding="utf-8"))
    w.writerow(["clip", "frames", "noon", "hidden_noon", "share", "top_symbol", "top_mass", "all_symbols_mass", "blank_symbol"])
    for row in Q.iter_parquet(root):
        try:
            _, ms = Q.measure_clip(row, asr)
        except Exception:                       # noqa: BLE001
            continue
        if ms.status != "ok" or ms.emission is None:
            continue
        P = np.exp(np.asarray(ms.emission, dtype=np.float64))
        shift = ms.duration / P.shape[0]
        pos = {sg.phone_index: sg for sg in ms.segs}
        for inst in ms.an.instances:
            if inst.rule_id != "noon_ikhfa" or inst.word != word or not inst.phone_idx or inst.phone_idx[0] not in pos:
                continue
            sg = pos[inst.phone_idx[0]]
            a = int(sg.start / shift); b = max(a + 1, int(np.ceil(sg.end / shift)))
            mass = P[a:b].sum(0)
            blank = int(np.argmax(P.sum(0)))                         # the symbol that fills most frames
            order = [i for i in np.argsort(-mass) if i != blank]
            pn, png = mass[voc["ن"]], mass[voc[NASAL_CHAR]]
            w.writerow([row["id"], b - a, f"{pn:.6g}", f"{png:.6g}", f"{pn / (pn + png + 1e-12):.6g}", inv[order[0]],
                        f"{mass[order[0]]:.6g}", f"{mass.sum() - mass[blank]:.6g}", repr(inv[blank])])


if __name__ == "__main__":
    main(*sys.argv[1:5])
