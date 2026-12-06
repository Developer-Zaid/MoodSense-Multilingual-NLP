# MoodSense: Emotion and Mental Health Risk Screening System using English, Roman Urdu, and Roman Sindhi with NLP

**MoodSense** is an AI-powered multilingual web application designed to detect human emotions and screen for potential mental health risks across **English**, **Roman Urdu**, and **Roman Sindhi**.

## Key Features

- **Multilingual Support:** Accurately processes code-mixed and transliterated text in English, Roman Urdu, and Roman Sindhi.
- **Language Identification:** Uses **TF-IDF** vectorization to automatically detect the input language.
- **Emotion & Risk Classification:** Powered by a fine-tuned **XLM-RoBERTa** transformer model trained on a custom dataset (~10,555 entries) across five core emotion classes (`Happy`, `Sad`, `Neutral`, `Angry`, `Fear`) with **81% accuracy**.
- **Modern Full-Stack Architecture:** Built with a high-performance **FastAPI** backend and a responsive **React + Vite + Tailwind CSS** frontend.

## Tech Stack

- **Frontend:** React, Vite, Tailwind CSS, Axios, Lucide-React
- **Backend:** Python, FastAPI, Uvicorn
- **Machine Learning & NLP:** PyTorch / Transformers (XLM-RoBERTa), Scikit-Learn (TF-IDF)

## Project Structure

```text
MoodSense/
├── backend/      # FastAPI server, NLP inference pipeline, and language detection
├── frontend/     # React + Vite user interface
└── README.md
```
