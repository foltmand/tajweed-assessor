import collections

import pytest

from tajweed_assessor.rules import REGISTRY, analyse
from tajweed_assessor.rules.base import JALI, KHAFI
from tajweed_assessor.text.phonemizer import phonemize

LONG_MADD = {"madd_muttasil", "madd_muttasil_waqf", "madd_munfasil", "madd_silah_kubra",
             "madd_lazim_kalimi", "madd_lazim_harfi", "madd_farq"}


def rules_at(an, word):
    return {i.rule_id for i in an.instances if i.word == word}


def test_every_rule_has_source_and_severity():
    for r in REGISTRY.values():
        assert r.sources, r.id
        assert r.severity and set(r.severity.values()) <= {JALI, KHAFI}, r.id


def test_positive_examples(analyses):
    for r in REGISTRY.values():
        for s, a, w in r.positive:
            assert r.id in rules_at(analyses[(s, a)], w), (r.id, s, a, w)


def test_madd_classes_agree_with_mushaf_madd_sign(analyses, quran):
    """The mushaf writes the madd sign (U+0653) exactly on madd longer than natural.
    Our context rules must agree everywhere, except at an ayah's last word, where
    the sign anticipates joining the next ayah (our default is waqf)."""
    bad = []
    for (s, a), an in analyses.items():
        nwords = len(an.utterance.words)
        for i in an.instances:
            if not i.rule_id.startswith("madd") or i.rule_id.startswith("madd_leen"):
                continue
            has = "maddah" in an.phones[i.phone_idx[0]].tags
            if has != (i.rule_id in LONG_MADD) and i.word != nwords - 1:
                bad.append((s, a, i.rule_id, an.utterance.words[i.word]))
    assert bad == []


def test_noon_meem_rules_agree_with_mushaf_marks(analyses):
    """Izhar is written with sukun; idgham/ikhfa bare; iqlab with a small meem.
    Muqattaʿat letters carry no marks and are excluded."""
    bad = []
    for (s, a), an in analyses.items():
        for i in an.instances:
            if not (i.rule_id.startswith("noon_") or i.rule_id.startswith("meem_")):
                continue
            p = an.utterance.phones[i.phone_idx[0]]
            if "muqattaat" in p.tags or i.rule_id == "noon_izhar_sakt":
                continue
            bare, iq = "written_bare" in p.tags, "iqlab_mark" in p.tags
            if i.rule_id == "noon_iqlab":
                ok = iq or (bare and "tanween" in p.tags)   # kasratan iqlab uses the low meem
            elif "izhar" in i.rule_id:
                ok = not bare and not iq
            else:
                ok = bare or iq
            if not ok:
                bad.append((s, a, i.rule_id, an.utterance.words[i.word]))
    assert bad == []


@pytest.mark.parametrize("key,word,rule", [
    ((2, 2), 5, "noon_idgham_no_ghunnah"),        # هُدًى لِّلْمُتَّقِينَ
    ((11, 42), 4, "noon_ikhfa"),                  # مَوْجٍ كَٱلْجِبَالِ
    ((30, 54), 7, "noon_iqlab"),                  # مِنۢ بَعْدِ
    ((5, 109), 11, "ghunnah_mushaddadah"),        # إِنَّكَ
    ((5, 109), 10, "madd_munfasil"),              # لَنَآ إِنَّكَ
    ((1, 7), 8, "madd_lazim_kalimi"),             # ٱلضَّآلِّينَ
    ((7, 176), 19, "idgham_mutajanisayn_mutaqaribayn"),  # يَلْهَث ذَّٰلِكَ
    ((11, 42), 13, "idgham_mutajanisayn_mutaqaribayn"),  # ٱرْكَب مَّعَنَا
    ((75, 27), 1, "sakt"),                        # مَنْ ۜ رَاقٍ
    ((75, 27), 1, "noon_izhar_sakt"),
    ((68, 1), 0, "noon_izhar_mutlaq"),            # نٓ وَٱلْقَلَمِ (Hafs: izhar)
    ((112, 4), 4, "qalqalah_kubra"),              # أَحَدٌ at the pause
    ((26, 1), 0, "noon_idgham_ghunnah"),          # طسٓمٓ : sin-mim
])
def test_rule_fires(analyses, key, word, rule):
    assert rule in rules_at(analyses[key], word), analyses[key].utterance.words[word]


def test_izhar_mutlaq_inside_word(quran):
    # الدُّنْيَا: noon before ya in one word -> izhar mutlaq, not idgham
    an = analyse(phonemize(quran[(2, 85)].text, 2, 85))
    w = [i for i, x in enumerate(an.utterance.words) if "دُّنْيَا" in x][0]
    assert "noon_izhar_mutlaq" in rules_at(an, w)
    assert "noon_idgham_ghunnah" not in rules_at(an, w)


def _ra(an, word):
    return [i.expected["heavy"] for i in an.instances if i.rule_id == "ra_tafkhim_tarqiq" and i.word == word]


def test_ra_contexts(analyses):
    assert _ra(analyses[(1, 7)], 4) == [False]          # غَيْرِ (kasra)
    assert _ra(analyses[(1, 1)], 2) == [True]           # ٱلرَّحْمَـٰنِ (fatha)
    assert _ra(analyses[(89, 1)], 0) == [True]          # ٱلْفَجْرِ at the pause (fatha before)
    assert _ra(analyses[(78, 21)], 3) == [True]         # مِرْصَادًا: heavy letter after
    fajr_like = analyses[(38, 1)]                        # ذِى ٱلذِّكْرِ at the pause -> tarqiq
    assert _ra(fajr_like, len(fajr_like.utterance.words) - 1) == [False]
    assert _ra(analyses[(26, 63)], 10) == [[True, False]]  # فِرْقٍ: both (route variant)


def test_lam_jalalah(analyses):
    get = lambda an, w: [i.expected["heavy"] for i in an.instances if i.rule_id == "lam_jalalah" and i.word == w]
    assert get(analyses[(1, 1)], 1) == [False]     # بِسْمِ ٱللَّهِ (after kasra)
    assert get(analyses[(112, 2)], 0) == [True]    # ٱللَّهُ at the start
    assert get(analyses[(112, 1)], 2) == [True]    # هُوَ ٱللَّهُ (after fatha)


def test_route_lengths(analyses):
    exp = lambda an, rid: [i.expected["harakat"] for i in an.instances if i.rule_id == rid]
    assert exp(analyses[(5, 109)], "madd_munfasil")[0] == [4, 5]          # no qasr by Shatibiyyah
    assert exp(analyses[(1, 1)], "madd_arid")[0] == [2, 4, 6]
    assert exp(analyses[(1, 7)], "madd_lazim_kalimi")[0] == [6]
    assert exp(analyses[(19, 1)], "madd_leen_lazim")[0] == [4, 6]


def test_lahn_classes():
    assert REGISTRY["madd_tabii"].severity["too_short"] == JALI
    assert REGISTRY["madd_munfasil"].severity["too_short"] == KHAFI
    assert REGISTRY["ghunnah_mushaddadah"].severity["no_nasal"] == KHAFI
    assert REGISTRY["tafkhim_itbaq"].severity["not_heavy"] == JALI
    assert REGISTRY["makharij"].severity["wrong_phone"] == JALI
