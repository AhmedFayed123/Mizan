
import re
import unicodedata

from nltk.stem.isri import ISRIStemmer


TASHKEEL_PATTERN = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)

ARABIC_WORD_PATTERN = re.compile(r"[\u0621-\u064A\u0671]+")

TATWEEL = "\u0640"

BASIC_TRANSLATION = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
})

AGGRESSIVE_TRANSLATION = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
    "ة": "ه",
})

STEMMER = ISRIStemmer()


def normalize_arabic(text: str, mode: str = "basic") -> str:
    """
    Normalize Arabic text using the selected mode.

    Modes:
        none: Preserve the original text.
        basic: Remove diacritics and tatweel, normalize alef variants.
        aggressive: Apply basic and additional orthographic normalization.
        stem: Apply basic normalization and Arabic stemming.
    """
    supported_modes = {"none", "basic", "aggressive", "stem"}

    if mode not in supported_modes:
        raise ValueError(f"Unsupported normalization mode: {mode}")

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if mode == "none":
        return text

    text = unicodedata.normalize("NFKC", text)
    text = TASHKEEL_PATTERN.sub("", text)
    text = text.replace(TATWEEL, "")

    if mode == "aggressive":
        text = text.translate(AGGRESSIVE_TRANSLATION)
    else:
        text = text.translate(BASIC_TRANSLATION)

    if mode == "stem":
        text = ARABIC_WORD_PATTERN.sub(
            lambda match: STEMMER.stem(match.group()),
            text,
        )

    return text
