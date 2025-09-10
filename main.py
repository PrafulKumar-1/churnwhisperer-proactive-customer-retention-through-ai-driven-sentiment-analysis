import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
nltk.download('vader_lexicon', quiet=True)

# Synthetic Data Generation
data = {
    'CustomerID': range(1, 21),
    'Usage': np.random.randint(50, 500, 20),
    'Tenure': np.random.randint(1, 12, 20),
    'Reviews': [
        "Great service, very happy!",
        "Okay, but could be better.",
        "Terrible! I'm switching providers.",
        "Love the features, excellent value.",
        "Unreliable connection, very frustrating.",
        "Good experience overall.",
        "Extremely disappointed with the support.",
        "Happy with the current plan.",
        "Thinking of cancelling, not worth it.",
        "Best service I've ever had!",
        "The app is buggy and slow.",
        "Decent, but overpriced.",
        "I'm leaving, too many issues.",
        "Very satisfied with the performance.",
        "Customer service is unhelpful.",
        "No complaints, everything is fine.",
        "Considering other options.",
        "The billing is confusing.",
        "I'm staying for now.",
        "The worst experience ever!"
    ],
    'Churn': [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1]
}
df = pd.DataFrame(data)

# Sentiment Analysis
def analyze_sentiment(text):
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    return scores['compound']

df['Sentiment'] = df['Reviews'].apply(analyze_sentiment)

# Text Preprocessing (simple cleaning)
def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    text = text.lower() # Lowercase
    return text

df['Reviews_Cleaned'] = df['Reviews'].apply(preprocess_text)

# Feature Engineering
X = df[['Usage', 'Tenure', 'Sentiment', 'Reviews_Cleaned']]
y = df['Churn']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=10) # Limiting features for simplicity
X_text = vectorizer.fit_transform(X['Reviews_Cleaned']).toarray()
X_text_df = pd.DataFrame(X_text, columns=vectorizer.get_feature_names_out())

X = pd.concat([X[['Usage', 'Tenure', 'Sentiment']].reset_index(drop=True), X_text_df.reset_index(drop=True)], axis=1)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print("Classification Report:\n", report)

# Prediction Example (using the first row of the test set)
sample_customer = X_test.iloc[[0]]
churn_probability = model.predict_proba(sample_customer)[0][1] # Probability of churning
print(f"\nChurn probability for sample customer: {churn_probability:.4f}")