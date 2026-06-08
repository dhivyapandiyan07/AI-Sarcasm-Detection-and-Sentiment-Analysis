
import joblib

model = joblib.load(
    "models/sentiment_model.pkl"
)

vectorizer = joblib.load(
    "models/sentiment_vectorizer.pkl"
)

def predict_sentiment(text):

    x = vectorizer.transform([text])

    prediction = model.predict(x)[0]

    probability = model.predict_proba(x)[0]

    confidence = round(
        max(probability) * 100,
        2
    )

    return prediction, confidence

