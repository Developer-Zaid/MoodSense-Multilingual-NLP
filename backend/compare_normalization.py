import torch
from main import model, tokenizer
from roman_urdu_normalizer import normalize_roman_urdu

tests = [
    "Mujhay bohot khushi hai",
    "Mujhy boht khushi hai",
    "Mujhay tou dusri dafa sacha pyaar ho gaya hai",
    "Bohot zabardast drama han",
    "Aj main bohot khush hun"
]

def predict_emotion(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)
    prediction = torch.argmax(probabilities, dim=-1).item()

    labels = model.config.id2label
    emotion = labels.get(prediction, labels.get(str(prediction)))

    confidence = probabilities[0][prediction].item() * 100

    return emotion, round(confidence, 2)

print("\nMOODSENSE: ORIGINAL VS NORMALIZED COMPARISON")
print("=" * 75)

for original in tests:
    normalized = normalize_roman_urdu(
        original,
        language="Roman Urdu"
    )

    original_emotion, original_confidence = predict_emotion(original)
    normalized_emotion, normalized_confidence = predict_emotion(normalized)

    print("\nOriginal:           ", original)
    print("Normalized:         ", normalized)
    print("Original prediction:", original_emotion, f"({original_confidence}%)")
    print("Normalized prediction:", normalized_emotion, f"({normalized_confidence}%)")
    print("Emotion changed:    ", original_emotion != normalized_emotion)
    print("Confidence change:  ", round(normalized_confidence - original_confidence, 2), "percentage points")
    print("-" * 75)
