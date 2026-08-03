import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Download NLTK resources
# -----------------------------
nltk.download("stopwords")

# -----------------------------
# Stopwords & Stemmer
# -----------------------------
STOPWORDS = set(stopwords.words("english"))

# Keep important negation words
negation_words = {
    "not", "no", "nor", "don't", "didn't",
    "won't", "isn't", "aren't", "couldn't",
    "shouldn't"
}
STOPWORDS = STOPWORDS - negation_words

ps = PorterStemmer()

print("Setup complete ✅")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data.csv", low_memory=False)

print("\nOriginal Dataset Shape:", df.shape)

# Keep only required columns
df = df[["text", "Emotion"]]

# Remove missing values
df = df.dropna(subset=["text", "Emotion"])

# Remove duplicate rows
df = df.drop_duplicates()

# Convert to string
df["text"] = df["text"].astype(str)
df["Emotion"] = df["Emotion"].astype(str)

# Reset index
df = df.reset_index(drop=True)

print("Dataset Shape after Cleaning:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSample Data:")
print(df.head())

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtags
    text = re.sub(r"#\w+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in STOPWORDS
    ]

    return " ".join(words)

print("\nCleaning text...")

df["clean_text"] = df["text"].apply(clean_text)

print("Text cleaning completed ✅")

print(df[["text", "clean_text"]].head())

# -----------------------------
# TF-IDF Feature Extraction
# -----------------------------
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)

X = tfidf.fit_transform(df["clean_text"])
y = df["Emotion"]

print("\nTF-IDF conversion done ✅")
print("Feature shape:", X.shape)

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData split done ✅")

# -----------------------------
# Logistic Regression Model
# -----------------------------
model = LogisticRegression(
    max_iter=2000,
    C=2.0,
    solver="lbfgs"
)

print("Training started...")

model.fit(X_train, y_train)

print("Training completed ✅")

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print(f"Accuracy: {accuracy:.4f}")
print("==============================")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "model/emotion_model.pkl")
joblib.dump(tfidf, "model/vectorizer.pkl")

print("\nModel saved successfully ✅")

# -----------------------------
# Test Custom Sentences
# -----------------------------
while True:

    user_input = input("\nEnter a sentence (type 'exit' to quit): ")

    if user_input.lower() == "exit":
        break

    cleaned = clean_text(user_input)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = probability.max() * 100

    print("\nPredicted Emotion :", prediction)
    print(f"Confidence         : {confidence:.2f}%")