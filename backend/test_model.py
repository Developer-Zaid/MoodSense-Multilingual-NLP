import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./model/MoodSense_Model_Final_V3"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.eval()

text = "I am sad today because my project was not successful."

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

label = model.config.id2label[prediction]
confidence = probabilities[0][prediction].item() * 100

print("\nMoodSense Prediction")
print("--------------------")
print("Text:", text)
print("Emotion:", label)
print(f"Confidence: {confidence:.2f}%")
