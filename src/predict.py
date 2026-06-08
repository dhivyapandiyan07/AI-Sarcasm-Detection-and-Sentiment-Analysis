import joblib

model = joblib.load("models/sarcasm_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

def predict_sarcasm(text):
    x = vectorizer.transform([text])

    prediction = model.predict(x)[0]
    probability = model.predict_proba(x)[0]

    confidence = round(max(probability) * 100, 2)

    if prediction == 1:
        label = "Sarcastic"
    else:
        label = "Non-Sarcastic"

    return label, confidence