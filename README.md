# MoodSense: Emotion and Mental Health Risk Screening System using English, Roman Urdu, and Roman Sindhi with NLP

**MoodSense** is an AI-powered multilingual web application designed to detect human emotions and screen for potential mental health risks across **English**, **Roman Urdu**, and **Roman Sindhi**.

## Key Features
* **Multilingual Support:** Accurately processes code-mixed and transliterated text in English, Roman Urdu, and Roman Sindhi.
* **Automated Language Identification:** Uses **TF-IDF** vectorization to detect the input language prior to emotion inference.
* **Emotion & Risk Classification:** Powered by a fine-tuned **XLM-RoBERTa** transformer model trained on a custom dataset (**10,567** semantic-verified entries) across five core emotion classes (`Happy`, `Sad`, `Neutral`, `Angry`, `Fear`) achieving **81% accuracy**.
* **Text Normalization:** Includes custom preprocessing and normalization pipelines for Roman Urdu and multilingual text.
* **Lightweight Full-Stack Architecture:** Built with a fast **Python FastAPI** backend and a responsive **HTML5, CSS3, and Vanilla JavaScript** frontend.

## Tech Stack
* **Frontend:** HTML5, CSS3, JavaScript
* **Backend:** Python, FastAPI, Uvicorn
* **Machine Learning & NLP:** PyTorch, Hugging Face Transformers (XLM-RoBERTa), Scikit-Learn (TF-IDF)

## Public Dataset
The cleaned, semantic-verified multilingual dataset (**10,567** annotated sentences across English, Roman Urdu, and Roman Sindhi) is publicly available on Hugging Face under the `CC-BY-4.0` license:
* **Hugging Face Dataset:** [Developer-Zaid/MoodSense-Multilingual-Emotion-Dataset](https://huggingface.co/datasets/Developer-Zaid/MoodSense-Multilingual-Emotion-Dataset)

```python
from datasets import load_dataset

dataset = load_dataset("Developer-Zaid/MoodSense-Multilingual-Emotion-Dataset")
