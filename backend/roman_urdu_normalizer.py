
import re

ROMAN_URDU_DICTIONARY = {
    "bohot": "bohat",
    "buhat": "bohat",
    "boht": "bohat",
    "mujhy": "mujhe",
    "mujhay": "mujhe",
    "mjhe": "mujhe",
    "khusii": "khushi",
    "khushee": "khushi",
    "nahii": "nahi",
    "nahee": "nahi",
    "naheen": "nahi",
    "pather": "pathar",
    "zra": "zara",
    "aj": "aaj"
}

PROTECTED_WORDS = {
    "am", "is", "are", "in", "me", "he", "no",
    "nahi", "nahin", "na", "mat",
    "main", "hai", "ho", "tum"
}


def normalize_roman_urdu(text, language="Roman Urdu"):
    """
    Normalize selected Roman Urdu spelling variations.

    English and Roman Sindhi inputs remain unchanged.
    Mixed text uses selective dictionary replacement.
    """

    if not isinstance(text, str) or not text.strip():
        return text

    if language in ("English", "Roman Sindhi"):
        return text

    if language not in ("Roman Urdu", "Mixed"):
        return text

    emoticons = {}

    def protect_emoticon(match):
        key = f"__MOODSENSE_EMO_{len(emoticons)}__"
        emoticons[key] = match.group(0)
        return key

    text = re.sub(
        r"(?::|;|=|8)(?:-)?(?:\)|\(|p|d)",
        protect_emoticon,
        text,
        flags=re.IGNORECASE
    )

    def replace_word(match):
        word = match.group(0)
        lookup_word = word.lower()

        if lookup_word in PROTECTED_WORDS:
            return word

        corrected = ROMAN_URDU_DICTIONARY.get(lookup_word)

        if corrected is None:
            return word

        if word.isupper():
            return corrected.upper()

        if word.istitle():
            return corrected.capitalize()

        return corrected

    text = re.sub(r"[a-zA-Z]+", replace_word, text)

    for key, original in emoticons.items():
        text = text.replace(key, original)

    return text
