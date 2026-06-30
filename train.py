import pandas as pd
import numpy as np
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))
ps = PorterStemmer()

print("Setup complete ✅")

# Load dataset
df = pd.read_csv("data.csv")

print("\nDataset Loaded:")
print(df.head())

# Text cleaning function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', text)   # remove special characters
    text = text.lower()                      # convert to lowercase
    words = text.split()
    words = [ps.stem(w) for w in words if w not in STOPWORDS]
    return " ".join(words)

# Apply cleaning
df['clean_text'] = df['text'].apply(clean_text)

print("\nCleaned Data:")
print(df[['text', 'clean_text']].head())

# Convert text to numerical features using TF-IDF
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)

X = tfidf.fit_transform(df['clean_text'])
y = df['Emotion']

print("\nTF-IDF conversion done ✅")
print("Feature shape:", X.shape)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nData split done ✅")

# Train model
model = LogisticRegression(
    max_iter=2000,
    C=2.0,
    solver="lbfgs"
)
model.fit(X_train, y_train)

print("Model training done ✅")

# Predictions
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, "model/emotion_model.pkl")
joblib.dump(tfidf, "model/vectorizer.pkl")

print("\nModel saved successfully ✅")

# Test with custom input
while True:
    user_input = input("\nEnter a sentence (or type 'exit'): ")
    
    if user_input.lower() == 'exit':
        break
    
    cleaned = clean_text(user_input)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)
    
    print("Predicted Emotion:", prediction[0])