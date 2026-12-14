import pytest

from tajweed_assessor.text.loader import load_quran


@pytest.fixture(scope="session")
def quran():
    return load_quran()


@pytest.fixture(scope="session")
def analyses(quran):
    from tajweed_assessor.rules import analyse
    from tajweed_assessor.text.phonemizer import phonemize
    return {(a.surah, a.ayah): analyse(phonemize(a.text, a.surah, a.ayah)) for a in quran}
