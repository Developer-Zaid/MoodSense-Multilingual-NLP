
import re
from typing import Optional


# Common Roman Urdu spelling variations.
URDU_NORMALIZATION = {
    "nahii": "nahi",x``
    "nahee": "nahi",
    "nahin": "nahi",
    "naheen": "nahi",
    "nahe": "nahi",
    "nhai": "nahi",

    "buhat": "bohat",
    "bohot": "bohat",

    "khushii": "khushi",
    "khushee": "khushi",

    "mujhy": "mujhe",
    "mujhay": "mujhe",
    "mjhe": "mujhe",

    "hain": "hai",
    "hy": "hai",
    "h": "hai",
}


# Initial common Roman Sindhi spelling variations.
SINDHI_NORMALIZATION = {

}


def normalize_repeated_characters(word: str) -> str:
    """
    Reduce excessive repeated characters conservatively.
    Example: khushiiii -> khushii
    """
    return re.sub(r"(.)\1{2,}", r"\1\1", word)


def normalize_text(
    text: str,
    language: Optional[str] = None
) -> str:
    """
    Normalize safe spelling variations while preserving
    the original input separately.
    """

    if not text:
        return text

    normalized = text.strip().lower()

    # Normalize excessive repeated characters.
    words = normalized.split()
    words = [normalize_repeated_characters(word) for word in words]
    normalized = " ".join(words)

    # Apply language-specific word replacements.
    if language == "Roman Urdu":
        dictionary = URDU_NORMALIZATION

    elif language == "Roman Sindhi":
        dictionary = SINDHI_NORMALIZATION

    else:
        dictionary = {}

    # Replace complete words only.
    words = normalized.split()
    words = [dictionary.get(word, word) for word in words]

    return " ".join(words)
