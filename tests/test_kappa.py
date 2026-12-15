import numpy as np
import pytest

from tajweed_assessor.validation.kappa import agreement_report, cohen_kappa, fleiss_kappa


def test_cohen_textbook():
    # 2x2 table [[20, 5], [10, 15]] -> po=0.70, pe=0.50, kappa=0.40
    a = ["correct"] * 25 + ["jali"] * 25
    b = ["correct"] * 20 + ["jali"] * 5 + ["correct"] * 10 + ["jali"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_fleiss_wikipedia_example():
    t = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
                  [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
    assert fleiss_kappa(t) == pytest.approx(0.210, abs=1e-3)


def test_report_flags_rule_with_low_system_agreement():
    rng = np.random.default_rng(0)
    tasks = {f"t{i}": ("madd_tabii" if i < 40 else "noon_ikhfa") for i in range(80)}
    truth = {t: rng.choice(["correct", "khafi", "jali"]) for t in tasks}
    t1 = dict(truth)
    t2 = {t: (l if rng.random() > 0.05 else "correct") for t, l in truth.items()}
    system = {t: (truth[t] if tasks[t] == "madd_tabii" else rng.choice(["correct", "khafi"])) for t in tasks}
    res = {r.rule_id: r for r in agreement_report(tasks, {"A": t1, "B": t2}, system)}
    assert res["madd_tabii"].passes
    assert not res["noon_ikhfa"].passes and "system" in res["noon_ikhfa"].reason


def test_rule_without_errors_or_with_few_items_is_not_tested():
    tasks = {f"a{i}": "tafkhim_istila" for i in range(12)}
    tasks.update({f"b{i}": "noon_izhar" for i in range(4)})
    tasks.update({f"c{i}": "madd_arid" for i in range(12)})
    t1 = {t: "correct" for t in tasks}
    t1.update({"b0": "khafi", "c0": "khafi", "c1": "khafi", "c2": "khafi"})
    t2 = dict(t1)
    system = {t: "correct" for t in tasks}
    res = {r.rule_id: r for r in agreement_report(tasks, {"A": t1, "B": t2}, system)}
    assert not res["tafkhim_istila"].tested and not res["tafkhim_istila"].passes and "no teacher" in res["tafkhim_istila"].reason
    assert not res["noon_izhar"].tested and "only 4 items" in res["noon_izhar"].reason
    assert res["madd_arid"].tested and not res["madd_arid"].passes and "system" in res["madd_arid"].reason
