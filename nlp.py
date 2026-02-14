# ==========================================
# TASK 4 - SENTIMENT ANALYSIS WITH VISUALS
# ==========================================

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords (first time only)
nltk.download('stopwords')

print("Loading Dataset...\n")

# Load dataset
df = pd.read_csv("IMDB-Movie-Data.csv")

print("Dataset Loaded Successfully!")
print("Columns Available:", df.columns)
print("Dataset Shape:", df.shape)

# =========================
# CREATE SENTIMENT COLUMN
# =========================
# Rating >= 7 -> Positive (1)
# Rating < 7  -> Negative (0)

df['sentiment'] = df['Rating'].apply(lambda x: 1 if x >= 7 else 0)

# Keep only required columns
df = df[['Description', 'sentiment']].dropna()

# =========================
# TEXT CLEANING
# =========================

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['Description'].apply(clean_text)

# =========================
# FEATURE EXTRACTION (TF-IDF)
# =========================

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# =========================
# MODEL TRAINING
# =========================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("\nModel Training Completed!\n")

# =========================
# MODEL EVALUATION
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", round(accuracy * 100, 2), "%\n")
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# VISUAL 1 - CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================
# VISUAL 2 - SENTIMENT DISTRIBUTION
# =========================

plt.figure()
sns.countplot(x=y)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
plt.ylabel("Count")
plt.show()

# =========================
# CUSTOM TEST
# =========================

print("\n----- Custom Movie Description Test -----")

sample_review = input("Enter a movie description: ")

sample_clean = clean_text(sample_review)
sample_vector = vectorizer.transform([sample_clean])

prediction = model.predict(sample_vector)

if prediction[0] == 1:
    print("Predicted Sentiment: Positive")
else:
    print("Predicted Sentiment: Negative")

print("\nTask 4 Completed Successfully!")
