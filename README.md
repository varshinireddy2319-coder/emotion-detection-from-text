🧠 Emotion Detection from Text

An AI-powered web application that detects human emotions from text using "Natural Language Processing (NLP)" and "Machine Learning". The application analyzes user input, preprocesses the text, and predicts the underlying emotion through an interactive Streamlit interface.

🚀 Live Demo

🌐 Live Application: "https://varshinireddy2319-coder-emotion-detection-from-te-app-v2-cdz8ik.streamlit.app/"

📖 Project Overview

Understanding emotions expressed in text is an important task in Natural Language Processing. This project classifies text into different emotional categories using "TF-IDF feature extraction" and a "Logistic Regression" machine learning model.

The application provides an easy-to-use web interface where users can enter any sentence and instantly receive the predicted emotion along with the model's confidence score.

✨ Features

- 📝 Predict emotions from user-entered text
- 🤖 Machine Learning-based emotion classification
- 📊 Displays prediction confidence
- 😊 Interactive emotion selection sidebar
- ⚡ Real-time predictions
- 🎨 Clean and user-friendly Streamlit interface

🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Streamlit | Web Application Framework |
| Scikit-learn | Machine Learning |
| TF-IDF Vectorizer | Feature Extraction |
| Logistic Regression | Emotion Classification |
| Pandas | Data Processing |
| NumPy | Numerical Computing |
| NLTK | Text Preprocessing |
| Joblib | Saving and Loading Trained Models |

📂 Project Structure

emotion-detection-from-text/
│
├── app_v2.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model/
│   ├── emotion_model.pkl
│   └── vectorizer.pkl
│
├── data/
│   └── train.csv
│
└── screenshots/
    ├── home.png
    └── model_accuracy.png

⚙️ Workflow

1. Load the emotion dataset.
2. Clean and preprocess the text.
3. Convert text into numerical features using TF-IDF.
4. Train a Logistic Regression model.
5. Save the trained model using Joblib.
6. Build an interactive web interface using Streamlit.
7. Predict emotions from user input in real time.

🧹 Text Preprocessing

The following preprocessing techniques are applied before prediction:

- Convert text to lowercase
- Remove punctuation and special characters
- Tokenize text
- Remove stop words
- Apply stemming using Porter Stemmer

📈 Model Performance

| Metric | Value |
|--------|-------|
| Model | Logistic Regression |
| Feature Extraction | TF-IDF |
| Accuracy | **97.75%** |

 >Note: The model may not always correctly understand complex negation (e.g., "I am not happy") because it uses a traditional machine learning     approach rather than transformer-based language models.

🏠 Home Page & 🎯 Prediction Result!

![alt text](homepage.png)

🎯 Accuracy Result!

![alt text](accuracy.png)

▶️ Installation

Clone the repository

```bash
git clone https://github.com/varshinireddy2319-coder/emotion-detection-from-text.git
```

Navigate into the project

```bash
cd emotion-detection-from-text
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app_v2.py
```

💡 Future Improvements

- Improve handling of negation (e.g., "not happy")
- Add support for multiple languages
- Implement transformer-based models such as BERT
- Save prediction history
- Add user authentication
- Deploy using Docker and cloud platforms