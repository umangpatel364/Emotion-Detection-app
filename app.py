import streamlit as st
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Download required NLTK data (only first time)
try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    nltk.download("punkt")
    nltk.download("punkt_tab")
    stop_words = set(stopwords.words("english"))

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_files():
    model = joblib.load("emotion.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    emotion_mapping = joblib.load("emotion_mapping.pkl")
    return model, vectorizer, emotion_mapping

model, vectorizer, emotion_mapping = load_files()

# Reverse Mapping
number_to_emotion = {v: k for k, v in emotion_mapping.items()}

# -----------------------------
# Text Preprocessing
# -----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = word_tokenize(text)

    cleaned = []
    for word in words:
        if word not in stop_words:
            cleaned.append(word)

    return " ".join(cleaned)

# -----------------------------
# Emotion Emoji
# -----------------------------
emoji = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲"
}

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🎭",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>

.main{
background:#f4f6f9;
}

.big-font{
font-size:40px;
font-weight:bold;
text-align:center;
color:#4B0082;
}

.subtitle{
text-align:center;
font-size:18px;
color:gray;
}

.result{
padding:20px;
border-radius:15px;
background:#ffffff;
box-shadow:0px 0px 10px rgba(0,0,0,0.2);
text-align:center;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.markdown("<p class='big-font'>🎭 Emotion Detection App</p>", unsafe_allow_html=True)

st.markdown("<p class='subtitle'>Detect human emotions from text using Machine Learning</p>", unsafe_allow_html=True)

st.write("")

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.title("📌 About")

    st.info("""
    **Model:** Multinomial Naive Bayes

    **Vectorizer:** TF-IDF

    Built with:
    - Scikit-Learn
    - Streamlit
    - NLTK
    """)

    st.write("---")

    st.subheader("Examples")

    st.write("😊 I got my dream job today!")

    st.write("😢 I miss my family.")

    st.write("😡 I hate this service!")

    st.write("😨 I'm scared of the future.")

# -----------------------------
# User Input
# -----------------------------
text = st.text_area(
    "Enter your text",
    height=180,
    placeholder="Type something here..."
)

# -----------------------------
# Predict
# -----------------------------
if st.button("🔍 Detect Emotion", use_container_width=True):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:

        clean_text = preprocess(text)

        vector = vectorizer.transform([clean_text])

        prediction = model.predict(vector)[0]

        emotion = number_to_emotion[prediction]

        st.write("")

        st.markdown(
            f"""
            <div class="result">
            <h1>{emoji.get(emotion,'🙂')}</h1>
            <h2>{emotion.upper()}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.subheader("Processed Text")

        st.success(clean_text)

        # Probability
        if hasattr(model, "predict_proba"):

            probs = model.predict_proba(vector)[0]

            st.subheader("Prediction Confidence")

            for i, p in enumerate(probs):
                st.write(f"**{number_to_emotion[i]}**")
                st.progress(float(p))
                st.write(f"{p*100:.2f}%")