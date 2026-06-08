
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv(
    "data/twitter_training.csv",
    header=None
)

# Keep only Sentiment and Text
df = df[[2,3]]

df.columns = [
    "sentiment",
    "text"
]

# Remove missing rows
df = df.dropna()

print(df.head())

X = df["text"]
y = df["sentiment"]

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)

pred = model.predict(X_test)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        pred
    )
)

# Save
joblib.dump(
    model,
    "models/sentiment_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/sentiment_vectorizer.pkl"
)

print(
    "Sentiment Model Saved Successfully"
)

