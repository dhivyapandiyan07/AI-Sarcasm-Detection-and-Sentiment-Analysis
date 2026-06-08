import joblib

vectorizer = joblib.load("models/vectorizer.pkl")

print(type(vectorizer))
print(hasattr(vectorizer, "idf_"))