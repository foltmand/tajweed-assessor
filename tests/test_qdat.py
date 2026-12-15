"""QDAT helper: the gender code decides the formant ceiling."""
from tajweed_assessor.validation import qdat


def test_gender_code_is_female_zero_male_one():
    # Checked against voice pitch and obadx/qdat_bench: code 0 is female, code 1 is male.
    assert qdat.GENDER_NAMES == {0: "female", 1: "male"}


def test_formant_ceiling_is_raised_for_women_only():
    assert qdat.formant_ceiling({"gender": 0}, 5000.0) == 5500.0
    assert qdat.formant_ceiling({"gender": 1}, 5000.0) == 5000.0
    assert qdat.formant_ceiling({}, 5000.0) == 5000.0


def test_speaker_table_names_the_genders():
    table = [dict(rule="noon_ikhfa", speaker=s, gender=g, clips=10, errors=10, false_flags=0,
                  recall_flag=r, recall_flag_or_unsure=r) for s, g, r in (("s1", 0, 0.5), ("s2", 1, 1.0))]
    text = qdat.format_speakers(table)
    female = next(line for line in text.splitlines() if "female" in line)
    male = next(line for line in text.splitlines() if " male" in line and "female" not in line)
    assert "0.500" in female and "1.000" in male
