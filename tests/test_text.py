import pytest

from tajweed_assessor.text.loader import normalise
from tajweed_assessor.text.phonemizer import phone_string, phonemize


def ph(quran, s, a, **kw):
    return phone_string(phonemize(quran[(s, a)].text, s, a, **kw).phones, surface=False)


def test_all_ayat_load_and_parse(quran):
    assert len(quran) == 6236
    for a in quran:
        assert phonemize(a.text, a.surah, a.ayah).phones


def test_kfgqpc_codepoints_normalise():
    # KFGQPC sukun and open tanween map onto the internal convention
    assert normalise("مِنْۡ") == "مِنْْ"
    assert normalise("هُد\u08F0ى") == "هُد\u064B\u06EDى"
    assert normalise("آ") == "آ"


@pytest.mark.parametrize("key,expected", [
    ((1, 1), "b i s m i l: aː h i r: a ħ m aː n i r: a ħ iː m"),
    ((1, 2), "ʔ a l ħ a m d u l i l: aː h i r a b: i l ʕ aː l a m iː n"),
    ((112, 1), "q u l h u w a l: aː h u ʔ a ħ a d"),
    ((19, 1), "k aː f h aː j aː ʕ a j n sˤ aː d"),            # letter names
    ((11, 41), None),                                          # imala checked below
])
def test_phonemes(quran, key, expected):
    if expected:
        assert ph(quran, *key) == expected


def test_hamzat_wasl_ibtida_and_wasl(quran):
    # ibtida on hamzat al-wasl of the article: ʔa ; mid-utterance: silent
    assert ph(quran, 1, 2).startswith("ʔ a l ħ")
    assert " i l ʕ aː l a m" in ph(quran, 1, 2)
    # nun al-wiqaya: tanween before hamzat al-wasl takes kasra (14:26)
    assert "x a b iː θ a t i n i ʒ t u θ: a t" in ph(quran, 14, 26)


def test_long_vowel_shortened_before_sakin(quran):
    # فِى ٱلْأَرْضِ -> fil-ʔarḍ (2:255)
    assert "f i l ʔ a r dˤ" in ph(quran, 2, 255)


def test_waqf_forms(quran):
    assert ph(quran, 2, 2).endswith("q iː n")            # final vowel dropped
    assert ph(quran, 75, 27).endswith("r aː q")          # tanween dropped
    assert ph(quran, 76, 4).endswith("s a ʕ iː r aː")    # fathatan -> alif (madd ʿiwad)


def test_special_readings(quran):
    assert "m a ʒ r eː h aː" in ph(quran, 11, 41)        # imala
    assert "ʔ a ʔ a ʕ ʒ a m i j: u n" in ph(quran, 41, 44)  # tashil hamza
    assert "t aː n i j a l: aː h u" in ph(quran, 27, 36)    # ءَاتَىٰنِۦَ ٱللَّهُ in wasl
    assert "w a j a b s u tˤ u" in ph(quran, 2, 245)        # يبصط with seen
    assert "n u ħ j i j a" in ph(quran, 25, 49)


def test_provenance_points_at_the_letter(quran):
    u = phonemize(quran[(1, 1)].text, 1, 1)
    for p in u.phones:
        assert u.text[p.char] == p.letter or p.letter == ""
