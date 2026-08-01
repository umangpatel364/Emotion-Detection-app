# 🎭 Emotion Detection App

A Machine Learning web application that detects emotions from text using **Multinomial Naive Bayes** and **TF-IDF**.

The app predicts six emotions:

😊 Joy · 😢 Sadness · 😡 Anger · 😨 Fear · ❤️ Love · 😲 Surprise

## ✨ Features

* 📝 Text-based emotion detection
* 🧹 Text preprocessing with NLTK
* 🤖 Multinomial Naive Bayes model
* 🔤 TF-IDF text vectorization
* 📊 Prediction confidence scores
* 🎨 Streamlit web interface
* 😊 Emotion-based emojis

## 🛠️ Tech Stack

* Python
* Streamlit
* Scikit-learn
* NLTK
* NumPy
* Joblib

## 📂 Project Structure

```text
emotion-detection-app/
├── app.py
├── emotion.pkl
├── tfidf_vectorizer.pkl
├── emotion_mapping.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd emotion-detection-app
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the App

```bash
streamlit run app.py
```

## 🧠 How It Works

```text
User Text
    ↓
Text Preprocessing
    ↓
Tokenization & Stopword Removal
    ↓
TF-IDF Vectorization
    ↓
Multinomial Naive Bayes
    ↓
Emotion Prediction
    ↓
Confidence Scores
```

## 🎯 Supported Emotions

* Joy
* Sadness
* Anger
* Fear
* Love
* Surprise

## 📌 Model

**Algorithm:** Multinomial Naive Bayes
**Feature Extraction:** TF-IDF
**Text Processing:** NLTK

## 👨‍💻 Built With

Built as a Machine Learning project to practice **Natural Language Processing (NLP)**, text classification, and Streamlit application development.
