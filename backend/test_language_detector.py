import joblib
from pathlib import Path

MODEL_PATH = Path("language_model/language_detector.pkl")

print("Loading MoodSense Language Detector...")

model = joblib.load(MODEL_PATH)

print("\nModel loaded successfully!")
print("Supported languages:", model.classes_)

tests = [
    "I am feeling happy today.",
    "Mujhe bohat khushi ho rahi hai.",
    "Munhan khe ghani khushi aahe."
]

for text in tests:
    probabilities = model.predict_proba([text])[0]
    prediction = model.predict([text])[0]
    confidence = max(probabilities) * 100

    print("\nText:", text)
    print("Detected language:", prediction)
    print(f"Confidence: {confidence:.2f}%")