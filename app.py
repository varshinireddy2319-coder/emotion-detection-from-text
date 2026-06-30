import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

st.markdown("""
    <style>
    .stApp {
        background-color: #DDE6E9;
    h1 {
        color: #16221F;
        text-align: center;
        text-style: Arial;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and vectorizer
model = joblib.load("model/emotion_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

STOPWORDS = set(stopwords.words('english'))
ps = PorterStemmer()

# Cleaning function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in STOPWORDS]
    return " ".join(words)

# UI
st.markdown("<h1>Emotion Detection from Text 😊</h1>",unsafe_allow_html=True)


user_input = st.text_area("Enter your text here:")

if st.button("Predict Emotion"):
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)
    
    st.markdown(f"<h3 style='color: #060709;'>Predicted Emotion: {prediction[0]}</h3>", unsafe_allow_html=True)