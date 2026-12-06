
from pathlib import Path
import re

import joblib
import torch

from roman_urdu_normalizer import normalize_roman_urdu
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

EMOTION_MODEL_PATH = (
    BASE_DIR / "model" / "MoodSense_Model_Final_V3"
)

LANGUAGE_MODEL_PATH = (
    BASE_DIR / "language_model" / "language_detector.pkl"
)
LANGUAGE_CONFIDENCE_THRESHOLD = 0.70
LANGUAGE_MARGIN_THRESHOLD = 0.15

# Manual language mismatch validation
MANUAL_MISMATCH_CONFIDENCE_THRESHOLD = 0.60
MANUAL_MISMATCH_MARGIN_THRESHOLD = 0.15

SUPPORTED_LANGUAGES = [
    "English",
    "Roman Urdu",
    "Roman Sindhi",
]

VALID_LANGUAGE_SELECTIONS = [
    "Auto",
    *SUPPORTED_LANGUAGES,
]


# ============================================================
# 2. LOAD EMOTION MODEL (XLM-RoBERTa)
# ============================================================

print("Loading MoodSense XLM-RoBERTa emotion model...")

if not EMOTION_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Emotion model folder not found: {EMOTION_MODEL_PATH}"
    )

tokenizer = AutoTokenizer.from_pretrained(
    str(EMOTION_MODEL_PATH),
    local_files_only=True,
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(EMOTION_MODEL_PATH),
    local_files_only=True,
)

model.eval()

print("MoodSense emotion model loaded successfully!")


# ============================================================
# 3. LOAD TRAINED LANGUAGE DETECTOR
# ============================================================

print("Loading MoodSense trained language detector...")

if not LANGUAGE_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Language detector not found: {LANGUAGE_MODEL_PATH}"
    )

language_detector = joblib.load(LANGUAGE_MODEL_PATH)

detector_classes = [
    str(label) for label in language_detector.classes_
]

print("Language detector loaded. Classes:", detector_classes)

missing_classes = (
    set(SUPPORTED_LANGUAGES) - set(detector_classes)
)

if missing_classes:
    raise ValueError(
        "Language detector is missing classes: "
        + ", ".join(sorted(missing_classes))
    )


# ============================================================
# 4. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="MoodSense API",
    description=(
        "Multilingual emotion classification for English, "
        "Roman Urdu, and Roman Sindhi."
    ),
    version="3.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 5. REQUEST MODEL
# ============================================================

class PredictionRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
    )

    language: str = "Auto"


# ============================================================
# 6. INPUT VALIDATION
# ============================================================

def contains_unsupported_script(text: str) -> bool:

    letters = [
        char for char in text
        if char.isalpha()
    ]

    if not letters:
        return False

    latin_letters = sum(
        1
        for char in letters
        if "a" <= char.lower() <= "z"
    )

    return (
        latin_letters / len(letters)
    ) < 0.85


# ============================================================
# 7. TRAINED LANGUAGE DETECTION
# ============================================================

def detect_language(text: str) -> dict:

    probabilities = language_detector.predict_proba(
        [text]
    )[0]

    classes = language_detector.classes_

    ranked = sorted(
        zip(classes, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    predicted_language = str(ranked[0][0])

    confidence = float(ranked[0][1])

    second_confidence = (
        float(ranked[1][1])
        if len(ranked) > 1
        else 0.0
    )

    margin = confidence - second_confidence

    return {
        "detected_language": predicted_language,
        "confidence": confidence,
        "second_confidence": second_confidence,
        "margin": margin,

        "probabilities": {
            str(label): round(
                float(probability) * 100,
                2,
            )
            for label, probability in zip(
                classes,
                probabilities,
            )
        },
    }


# ============================================================
# 8. LANGUAGE VALIDATION
# ============================================================

def validate_selected_language(
    text: str,
    selected_language: str,
) -> dict:

    selected_language = (
        selected_language or ""
    ).strip()

    # Check dropdown selection

    if selected_language not in VALID_LANGUAGE_SELECTIONS:

        return {
            "valid": False,
            "status": "invalid_selection",
            "message": (
                "Please select Auto Detect, English, "
                "Roman Urdu, or Roman Sindhi."
            ),
        }

    # Check unsupported scripts

    if contains_unsupported_script(text):

        return {
            "valid": False,
            "status": "unsupported_script",
            "message": (
                "Unsupported script. Please enter English, "
                "Roman Urdu, or Roman Sindhi using "
                "Roman/Latin characters."
            ),
        }

    # Check whether input contains letters

    if not re.search(r"[a-zA-Z]", text):

        return {
            "valid": False,
            "status": "invalid_text",
            "message": (
                "Please enter a valid sentence using letters."
            ),
        }

    # Run trained language detector

    detection = detect_language(text)

    detected_language = detection["detected_language"]

    confidence = detection["confidence"]

    margin = detection["margin"]

    confidence_percent = round(
        confidence * 100,
        2,
    )

    margin_percent = round(
        margin * 100,
        2,
    )

    # Check detector confidence

    is_confident = (
        confidence >= LANGUAGE_CONFIDENCE_THRESHOLD
        and margin >= LANGUAGE_MARGIN_THRESHOLD
        and detected_language in SUPPORTED_LANGUAGES
    )

    # --------------------------------------------------------
    # AUTO DETECT MODE
    # --------------------------------------------------------

    if selected_language == "Auto":

        if not is_confident:

            return {
                "valid": False,
                "status": "uncertain",

                "message": (
                    "MoodSense could not identify the language "
                    "confidently. Please select English, "
                    "Roman Urdu, or Roman Sindhi manually."
                ),

                "selected_language": selected_language,
                "detected_language": detected_language,

                "language_confidence": confidence_percent,
                "language_margin": margin_percent,

                "language_probabilities": (
                    detection["probabilities"]
                ),
            }

        return {
            "valid": True,
            "status": "auto_detected",

            "message": "Language detected successfully.",

            "selected_language": selected_language,
            "detected_language": detected_language,
            "language": detected_language,

            "language_confidence": confidence_percent,
            "language_margin": margin_percent,

            "language_probabilities": (
                detection["probabilities"]
            ),
        }

    # --------------------------------------------------------
    # MANUAL LANGUAGE SELECTION
    # --------------------------------------------------------

    # Use separate thresholds for manual mismatch validation.
    # This helps catch mismatches even when confidence is
    # slightly below the Auto detection threshold.

    manual_mismatch_is_confident = (
        confidence >= MANUAL_MISMATCH_CONFIDENCE_THRESHOLD
        and margin >= MANUAL_MISMATCH_MARGIN_THRESHOLD
        and detected_language in SUPPORTED_LANGUAGES
    )

    # Reject when the detector confidently identifies
    # a different language from the user's selection.

    if (
        manual_mismatch_is_confident
        and detected_language != selected_language
    ):

        return {
            "valid": False,
            "status": "language_mismatch",

            "message": (
                f"You selected {selected_language}, but "
                f"MoodSense detected {detected_language}. "
                "Please select the correct language "
                "and try again."
            ),

            "selected_language": selected_language,
            "detected_language": detected_language,

            "language_confidence": confidence_percent,
            "language_margin": margin_percent,

            "language_probabilities": (
                detection["probabilities"]
            ),
        }

    # If detection is uncertain, trust manual selection.
    # Do not reject potentially mixed Urdu/Sindhi text.

    return {
        "valid": True,

        "status": (
            "manual_selection"
            if manual_mismatch_is_confident
            else "manual_selection_uncertain"
        ),

        "message": (
            "Language selection validated."
            if manual_mismatch_is_confident
            else (
                "Language detector is uncertain; "
                "using your manual selection."
            )
        ),

        "selected_language": selected_language,
        "detected_language": detected_language,
        "language": selected_language,

        "language_confidence": confidence_percent,
        "language_margin": margin_percent,

        "language_probabilities": (
            detection["probabilities"]
        ),
    }


# ============================================================
# 9. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "MoodSense API is running!",
        "status": "success",
        "version": "3.2.0",

        "supported_languages": SUPPORTED_LANGUAGES,

        "language_selection_options": (
            VALID_LANGUAGE_SELECTIONS
        ),

        "language_detector": (
            "Character TF-IDF + Logistic Regression"
        ),

        "emotion_model": "XLM-RoBERTa",
    }


# ============================================================
# 10. EMOTION PREDICTION ENDPOINT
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

    # Validate language before emotion prediction

    validation = validate_selected_language(
        text,
        selected_language,
    )

    if not validation["valid"]:

        return {
            "success": False,

            "error_type": "language_validation",

            "message": validation["message"],

            "selected_language": selected_language,

            "detected_language": validation.get(
                "detected_language"
            ),

            "language_confidence": validation.get(
                "language_confidence"
            ),

            "language_margin": validation.get(
                "language_margin"
            ),

            "language_probabilities": validation.get(
                "language_probabilities"
            ),

            "language_validation_status": (
                validation["status"]
            ),
        }

    # --------------------------------------------------------
    # ROMAN URDU TEXT NORMALIZATION
    # --------------------------------------------------------

    # Use the language established by the existing validation logic.
    processing_language = validation["language"]

    normalized_text = normalize_roman_urdu(
        text,
        language=processing_language
    )

    normalization_applied = normalized_text != text

    # --------------------------------------------------------
    # EMOTION MODEL INFERENCE
    # --------------------------------------------------------

    # Preserve original input; pass normalized text to the emotion model.
    inputs = tokenizer(
        normalized_text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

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
        id2label.get(
            str(prediction),
            str(prediction),
        ),
    )

    emotion_confidence = float(
        probabilities[0][prediction].item() * 100
    )

    # --------------------------------------------------------
    # FINAL RESPONSE
    # --------------------------------------------------------

    return {
        "success": True,

        "text": text,

        "normalized_text": normalized_text,

        "normalization_applied": normalization_applied,

        "language": validation["language"],

        "selected_language": selected_language,

        "detected_language": (
            validation["detected_language"]
        ),

        "language_mode": (
            "auto"
            if selected_language == "Auto"
            else "manual"
        ),

        "language_confidence": (
            validation["language_confidence"]
        ),

        "language_margin": (
            validation["language_margin"]
        ),

        "language_probabilities": (
            validation["language_probabilities"]
        ),

        "language_validation_status": (
            validation["status"]
        ),

        "language_check": (
            "trained_language_detector"
        ),

        "emotion": emotion,

        "confidence": round(
            emotion_confidence,
            2,
        ),
    }
