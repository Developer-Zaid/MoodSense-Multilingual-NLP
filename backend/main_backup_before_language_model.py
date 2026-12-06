
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re

# ============================================================
# MoodSense Model Configuration
# ============================================================

MODEL_PATH = "./model/MoodSense_Model_Final_V3"

print("Loading MoodSense XLM-RoBERTa model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model.eval()
print("MoodSense model loaded successfully!")

# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="MoodSense API",
    description=(
        "Multilingual NLP-based emotion classification "
        "for English, Roman Urdu, and Roman Sindhi."
    ),
    version="2.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Request Model
# ============================================================

class PredictionRequest(BaseModel):
    text: str
    language: str = "Roman Urdu"


SUPPORTED_LANGUAGES = {
    "Auto",
    "English",
    "Roman Urdu",
    "Roman Sindhi",
}

# ============================================================
# Language vocabulary
# These are clues, NOT complete dictionaries.
# Roman Urdu and Roman Sindhi share some words.
# ============================================================

ENGLISH_WORDS = set("""
a an the and or but if then because so although
i me my mine you your yours he him his she her hers
it its we us our ours they them their theirs this that these those
am is are was were be been being have has had do does did
can could will would should may might must not no yes
very really too also just only still already even
what when where why how who which whose
today tomorrow yesterday now later before after
good bad happy sad angry afraid scared worried worry
love like hate enjoy feel feeling think know understand
want need hope wish believe remember forget
work school university class teacher student project
exam test result success failed finish learn study
family friend home house people person time day night
come go went going see saw look tell say said speak
make made get got give gave take took help try use
with for from to in on at by about into over under
please thanks thank sorry welcome fine okay well
everything nothing sometimes always never again together
beautiful difficult easy important excited nervous disappointed
frustrated successful meeting problem answer question
""".split())

ROMAN_URDU_WORDS = set("""
main mein mai mujhe mujhy mujh mera meri mere
hum ham humein humen hamara hamari hamare
tum tumhe tumhain tumhara tumhari tumhare
aap ap apko aapko apka apki apke
woh wo us uska uski uske un unka unki unke
ye yeh yehh yehi iska iski iske
kya kia kyun kyon kaise kaisay kese kahan kab
hai hain ho hun hoon tha thi the thay
nahi nahin nai mat bilkul bohat bahut zyada
aur lekin magar agar kyunke isliye phir
ka ki ke ko se par pe tak
raha rahi rahe rahay rahega
karta karti karte karna karni karne
kiya kiye gaya gayi gaye aaya aayi aaye
humko tumko usko unko
acha achha achi achay ache bura buri
khushi khush udaas gham ghussa gussa naraz
pareshan pareshaan fikar fikr dar darr dard
mohabbat pyar pyaar nafrat pasand
zindagi dil baat waqt din raat ghar
dost masla mushkil asaan zaroor
chahiye sakta sakti sakte lagta lagti
mila milay dekha dekhi suna sunna
karo karunga karungi karega karenge
hogaya hogayi hogaye hoga hogi honge
khud sab kuch koi
rahega rahegi
""".split())

ROMAN_SINDHI_WORDS = set("""
munjhe munhan munhjo munhji munhanjo munhanji
tawhan tawhanjo tawhanji tawhanja tuhin tohn
maan mun khe mukhe moko tokhe toke
aahe aahyan aahein aaheyan ahyan ahyo aahen
aahyo aahiyun aaheyo chaa cha chha
kehro kehri kehra kithay kithe
hik hika hiko hin hite hun hunan hunanjo
saan khan lae lai tho thi thiyan thiyo thiyun
kando kandi karan karyan karyo karyun
ghurje ghurjay sagho saghi saghan
naah naahi natho nathi pyo pay pai
waya wiyo wiya wanjan wanjay wanje
achan acho
dost ghar baba amaa bhau bahin
khushi dukh sukh pyar dil
zindagi haal sawal jawab
hikro hikri kado
rasto raste elhi
aj sabh subh sutho suthi suthan
ghano ghani ghana wadho wadhi wadha
asan asaan
""".split())

# Only words that are comparatively useful as language clues.
# Do not treat shared words as decisive evidence.
URDU_DISTINCTIVE = set("""
mujhy mujh bohat bahut kyunke ghussa pareshan pareshaan
fikar chahiye aik ek galti ghalti waja wajah
""".split())

SINDHI_DISTINCTIVE = set("""
munhan munhjo munhanjo
tawhanjo tawhanji tawhanja
aahyan aaheyan
hik hika hiko kithay kehro chha
ghurje sagho saghi
""".split())

# ============================================================
# Text helpers
# ============================================================

def normalize_words(text: str) -> list[str]:
    """Convert text into lowercase Latin-script word tokens."""
    return re.findall(r"[a-z']+", text.lower())


def contains_unsupported_script(text: str) -> bool:
    """
    Reject text that contains substantial non-Latin letters.
    Supported input should use Roman/Latin characters.
    """
    letters = [char for char in text if char.isalpha()]

    if not letters:
        return False

    latin_letters = sum(
        1 for char in letters
        if "a" <= char.lower() <= "z"
    )

    return (latin_letters / len(letters)) < 0.85


# ============================================================
# Language scoring
# Scores are vocabulary counts, NOT probabilities.
# ============================================================

def calculate_language_scores(text: str) -> dict:
    words = set(normalize_words(text))

    english_score = sum(
        word in ENGLISH_WORDS for word in words
    )
    urdu_score = sum(
        word in ROMAN_URDU_WORDS for word in words
    )
    sindhi_score = sum(
        word in ROMAN_SINDHI_WORDS for word in words
    )

    urdu_score += 2 * sum(
        word in URDU_DISTINCTIVE for word in words
    )
    sindhi_score += 2 * sum(
        word in SINDHI_DISTINCTIVE for word in words
    )

    return {
        "English": english_score,
        "Roman Urdu": urdu_score,
        "Roman Sindhi": sindhi_score,
    }


def detect_language(text: str):
    """
    Lightweight vocabulary estimate.
    It is not a trained language-identification model.
    """
    scores = calculate_language_scores(text)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_language, best_score = ranked[0]

    if best_score < 2:
        return None, scores

    # Do not claim a language if the leading scores are tied.
    top_scores = [
        language for language, score in ranked
        if score == best_score
    ]

    if len(top_scores) > 1:
        return None, scores

    return best_language, scores


# ============================================================
# Language validation
# ============================================================

def validate_selected_language(
    text: str,
    selected_language: str,
):
    """
    Validate the input script and flag only strong mismatches.

    Because Roman Urdu and Roman Sindhi overlap, the vocabulary
    check should not be treated as definitive language detection.
    """
    selected_language = (
        selected_language or ""
    ).strip()

    if selected_language not in SUPPORTED_LANGUAGES:
        return (
            False,
            None,
            "Please select Auto, English, Roman Urdu, or Roman Sindhi.",
            {},
        )

    if contains_unsupported_script(text):
        return (
            False,
            None,
            "Unsupported script. Please enter English, Roman Urdu, "
            "or Roman Sindhi using Roman/Latin characters.",
            {},
        )

    words_list = normalize_words(text)

    if not words_list:
        return (
            False,
            None,
            "Please enter a valid sentence using letters.",
            {},
        )

    words = set(words_list)
    scores = calculate_language_scores(text)
    estimated_language, _ = detect_language(text)

    urdu_hits = len(words & URDU_DISTINCTIVE)
    sindhi_hits = len(words & SINDHI_DISTINCTIVE)

    # Auto is only a vocabulary-based estimate.
    if selected_language == "Auto":
        if estimated_language is None:
            return (
                False,
                None,
                "We could not estimate the language confidently. "
                "Please select the language manually.",
                scores,
            )

        return True, estimated_language, None, scores

    # For Roman Sindhi, flag a mismatch only if there are
    # multiple Urdu clues and no Sindhi-specific clues.
    if selected_language == "Roman Sindhi":
        if urdu_hits >= 2 and sindhi_hits == 0:
            return (
                False,
                "Roman Urdu",
                "This sentence contains clues associated with "
                "Roman Urdu. Please check the selected language. "
                "This check is heuristic and may be mistaken.",
                scores,
            )

    # For Roman Urdu, apply the reverse check.
    if selected_language == "Roman Urdu":
        if sindhi_hits >= 2 and urdu_hits == 0:
            return (
                False,
                "Roman Sindhi",
                "This sentence contains clues associated with "
                "Roman Sindhi. Please check the selected language. "
                "This check is heuristic and may be mistaken.",
                scores,
            )

    # For English, require several English words and a clear
    # difference from both South Asian language scores.
    if selected_language == "English":
        other_language, other_score = max(
            (
                (language, score)
                for language, score in scores.items()
                if language != "English"
            ),
            key=lambda item: item[1],
        )

        if (
            other_score >= 4
            and other_score >= scores["English"] + 2
        ):
            return (
                False,
                other_language,
                f"This sentence contains clues associated with "
                f"{other_language}. Please check the selected language.",
                scores,
            )

    # If evidence is inconclusive, respect the manual selection.
    return True, selected_language, None, scores


# ============================================================
# Root endpoint
# ============================================================

@app.get("/")
def root():
    return {
        "message": "MoodSense API is running!",
        "status": "success",
        "supported_languages": [
            "English",
            "Roman Urdu",
            "Roman Sindhi",
        ],
        "language_validation_note": (
            "Automatic language estimation uses vocabulary heuristics. "
            "Roman Urdu and Roman Sindhi may share words and spellings. "
            "Manual selection is not proof of detected language."
        ),
    }


# ============================================================
# Prediction endpoint
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):
    text = request.text.strip()
    selected_language = request.language.strip()

    if not text:
        return {
            "success": False,
            "error_type": "input_validation",
            "message": "Please enter some text.",
        }

    (
        language_valid,
        estimated_language,
        language_message,
        language_scores,
    ) = validate_selected_language(
        text,
        selected_language,
    )

    if not language_valid:
        return {
            "success": False,
            "error_type": "language_validation",
            "message": language_message,
            "selected_language": selected_language,
            "detected_language": estimated_language,
            "language_scores": language_scores,
        }

    # Tokenize input for the existing MoodSense model.
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    # Inference only; this does not retrain the model.
    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1,
    )

    prediction = torch.argmax(
        probabilities,
        dim=-1,
    ).item()

    id2label = model.config.id2label

    emotion = id2label.get(
        prediction,
        id2label.get(str(prediction), str(prediction)),
    )

    confidence = (
        probabilities[0][prediction].item() * 100
    )

    # In manual mode, report the selected language separately.
    # Do not pretend that the language was automatically detected.
    if selected_language == "Auto":
        displayed_language = estimated_language
        detected_language = estimated_language
    else:
        displayed_language = selected_language
        detected_language = None

    return {
        "success": True,
        "text": text,
        "language": displayed_language,
        "selected_language": selected_language,
        "detected_language": detected_language,
        "language_mode": (
            "auto"
            if selected_language == "Auto"
            else "manual"
        ),
        "language_check": (
            "heuristic; not guaranteed"
        ),
        "emotion": emotion,
        "confidence": round(confidence, 2),
        "language_scores": language_scores,
    }
