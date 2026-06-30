import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

model = joblib.load("model/emotion_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Keep important negation words
negation_words = {"not", "no", "nor", "don't", "didn't", "won't", "isn't", "aren't", "couldn't", "shouldn't"}

stop_words = stop_words - negation_words


emotion_examples = {

    # Positive
    "😊 Happy": "I am feeling very happy today!",
    "🙏 Grateful": "I am thankful for everything I have.",
    "🎉 Excited": "I am so excited for my new project!",
    "🏆 Proud": "I am proud of my achievements.",
    "😌 Relaxed": "I feel calm and relaxed.",
    "💙 Loved": "I feel loved by my family and friends.",
    "💪 Confident": "I am confident about my future.",

    # Neutral
    "🙂 Okay": "Today feels like a normal day.",
    "😴 Tired": "I feel tired after working all day.",
    "😐 Bored": "I don't have anything interesting to do.",
    "🤷 Indifferent": "I don't really have any strong feelings.",

    # Negative
    "😰 Stressed": "I am stressed because of my exams.",
    "😟 Anxious": "I am feeling anxious about tomorrow.",
    "😢 Sad": "I feel very lonely today.",
    "😔 Lonely": "I feel like nobody understands me.",
    "😤 Frustrated": "Nothing is going as planned.",
    "😡 Angry": "I am extremely angry today."
}


def clean_text(text):

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    text = text.lower()

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

div.stButton > button{
    height:85px;
    border-radius:18px;
    background:white;
    border:1px solid #EAEAEA;
    font-size:18px;
    font-weight:600;
    transition:0.3s;
}

div.stButton > button:hover{
    border:2px solid #3B82F6;
    transform:scale(1.03);
    box-shadow:0px 6px 15px rgba(0,0,0,0.15);
}

</style>
""", unsafe_allow_html=True)


st.markdown("<h1>🧠 Emotion Detection from Text</h1>",unsafe_allow_html=True)

st.markdown(
"""
<p style='text-align:center;color:gray;'>
Analyze emotions from text using Natural Language Processing and Machine Learning
</p>
""",
unsafe_allow_html=True
)


if "text_input" not in st.session_state:
    st.session_state.text_input = ""

with st.sidebar:

    st.title("How are you feeling today?")

    st.write(
        "Log daily to see connections between how you feel and your daily stress management score."
    )

    st.divider()

    st.write("🟢 Positive")

    col1, col2, col3 = st.columns(3)

    if col1.button("😊 Happy"):
        st.session_state.text_input = emotion_examples["😊 Happy"]

    if col2.button("🙏 Grateful"):
        st.session_state.text_input = emotion_examples["🙏 Grateful"]

    if col3.button("🎉 Excited"):
        st.session_state.text_input = emotion_examples["🎉 Excited"]

    col1, col2, col3 = st.columns(3)

    if col1.button("🏆 Proud"):
        st.session_state.text_input = emotion_examples["🏆 Proud"]

    if col2.button("😌 Relaxed"):
        st.session_state.text_input = emotion_examples["😌 Relaxed"]

    if col3.button("💙 Loved"):
        st.session_state.text_input = emotion_examples["💙 Loved"]

    col1, col2, col3 = st.columns(3)

    if col1.button("💪 Confident"):
        st.session_state.text_input = emotion_examples["💪 Confident"]

    st.divider()

    st.write("🟡 Neutral")

    col1, col2, col3 = st.columns(3)

    if col1.button("🙂 Okay"):
        st.session_state.text_input = emotion_examples["🙂 Okay"]

    if col2.button("😴 Tired"):
        st.session_state.text_input = emotion_examples["😴 Tired"]

    if col3.button("😐 Bored"):
        st.session_state.text_input = emotion_examples["😐 Bored"]

    col1, col2, col3 = st.columns(3)

    if col1.button("🤷 Indifferent"):
        st.session_state.text_input = emotion_examples["🤷 Indifferent"]

    st.divider()

    st.write("🔴 Negative")

    col1, col2, col3 = st.columns(3)

    if col1.button("😰 Stressed"):
        st.session_state.text_input = emotion_examples["😰 Stressed"]

    if col2.button("😟 Anxious"):
        st.session_state.text_input = emotion_examples["😟 Anxious"]

    if col3.button("😢 Sad"):
        st.session_state.text_input = emotion_examples["😢 Sad"]

    col1, col2, col3 = st.columns(3)

    if col1.button("😔 Lonely"):
        st.session_state.text_input = emotion_examples["😔 Lonely"]

    if col2.button("😤 Frustrated"):
        st.session_state.text_input = emotion_examples["😤 Frustrated"]

    if col3.button("😡 Angry"):
        st.session_state.text_input = emotion_examples["😡 Angry"]


    st.write("")

st.subheader("📝 Enter Text") 

user_input = st.text_area(
    "",
    value=st.session_state.text_input,
    placeholder="Type your sentence here...",
    height=180
)


if st.button("🔍 Predict Emotion", use_container_width=True):

    if user_input.strip() == "":
        st.warning("Please enter some text.")

    else:

        cleaned = clean_text(user_input)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        probability = model.predict_proba(vector)[0]

        confidence = max(probability) * 100

        description = {
            "joy": "This text expresses happiness, excitement and positive feelings.",
            "sadness": "This text indicates sadness, disappointment or loneliness.",
            "anger": "This text expresses frustration or anger.",
            "fear": "This text reflects fear, worry or anxiety.",
            "love": "This text expresses affection and care.",
            "surprise": "This text reflects surprise or amazement."
        }

        emoji = {
            "joy": "😊",
            "happy": "😄",
            "love": "❤️",
            "sadness": "😢",
            "sad": "😭",
            "anger": "😠",
            "fear": "😨",
            "surprise": "😲",
            "neutral": "😐",
            "disgust": "🤢"
        }

        st.markdown("---")
        st.markdown("## 🎯 Prediction Result")

        st.success(f"{emoji.get(prediction, '😊')} **{prediction.upper()}**")

        st.write(f"### Confidence: {confidence:.2f}%")

        st.progress(confidence / 100)

        st.info(description.get(prediction, "Emotion detected successfully."))