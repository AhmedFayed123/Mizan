
import pytest

from mizan.normalization import normalize_arabic


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("أحمد", "احمد"),
        ("إدارة", "ادارة"),
        ("آثار", "اثار"),
        ("ٱلْعَرَبِيَّة", "العربية"),
        ("مُحَمَّد", "محمد"),
        ("السَّلام", "السلام"),
        ("العـربية", "العربية"),
        ("على", "علي"),
        ("فتى", "فتي"),
        ("مسؤول", "مسؤول"),
        ("بيئة", "بيئة"),
    ],
)
def test_basic_normalization(text, expected):
    assert normalize_arabic(text, mode="basic") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("مسؤول", "مسوول"),
        ("بيئة", "بييه"),
        ("مدرسة", "مدرسه"),
    ],
)
def test_aggressive_normalization(text, expected):
    assert normalize_arabic(text, mode="aggressive") == expected


def test_none_mode_preserves_text():
    text = "مُحَمَّد"

    assert normalize_arabic(text, mode="none") == text


def test_normalization_preserves_english_and_numbers():
    text = "Python 3.15 مع الذكاء الاصطناعي"

    assert normalize_arabic(text, mode="basic") == (
        "Python 3.15 مع الذكاء الاصطناعي"
    )


def test_invalid_mode_raises_value_error():
    with pytest.raises(ValueError):
        normalize_arabic("مرحبا", mode="unknown")


def test_empty_string():
    assert normalize_arabic("", mode="basic") == ""

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("الكتاب", "كتب"),
        ("والمدرسة", "درس"),
        ("يكتبون", "كتب"),
    ],
)
def test_stem_normalization(text, expected):
    assert normalize_arabic(text, mode="stem") == expected


def test_stem_normalization_preserves_english_and_numbers():
    text = "Python 3.15 والكتاب"

    assert normalize_arabic(text, mode="stem") == "Python 3.15 كتب"


def test_stem_mode_removes_diacritics():
    assert normalize_arabic("مُحَمَّد", mode="stem") == "حمد"
