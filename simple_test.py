import joblib

model = joblib.load("models/sarcasm_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

text = "Great, another Monday morning meeting."

x = vectorizer.transform([text])

prediction = model.predict(x)[0]

print("Prediction:", prediction)