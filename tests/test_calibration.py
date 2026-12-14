import numpy as np

from tajweed_assessor.config import get_mode
from tajweed_assessor.scoring import Reference, _harakat_variant_ok
from tajweed_assessor.validation import calibrate


def test_power_law_fit_recovers_nominal_lengths():
    a, b = 1.3, 0.5
    ref = Reference()
    for rule, nom in [("madd_tabii", 2.0), ("madd_munfasil", 4.5), ("madd_lazim_kalimi", 6.0)]:
        d = (nom / a) ** (1 / b)                       # measured length that maps to nominal
        for r in range(6):
            ref.add(f"1:1:{rule}:0:{r}", f"r{r}", {"harakat": d * (1 + 0.02 * (r - 2.5))})
    (fa, fb), med = calibrate.fit(ref)
    assert abs(fa - a) < 0.05 and abs(fb - b) < 0.02
    assert set(med) == {"madd_tabii", "madd_munfasil", "madd_lazim_kalimi"}


def test_calibrated_awjuh_accept_any_permitted_length_and_ignore_mismeasured_reciters():
    mode = get_mode("teacher", harakat_rel_tol=0.16)
    opts = [4, 5]
    ref = [3.9, 4.1, 4.0, 1.6, 4.2]                    # 1.6 = a mis-measured reciter
    assert _harakat_variant_ok(4.6, ref, opts, mode, 0.35)      # a permitted length
    assert not _harakat_variant_ok(2.0, ref, opts, mode, 0.35)  # qasr is not this route
    arid = [2.1, 2.3, 4.0, 3.8]                        # nobody in the reference chose 6
    assert _harakat_variant_ok(5.7, arid, [2, 4, 6], mode, 0.35)
