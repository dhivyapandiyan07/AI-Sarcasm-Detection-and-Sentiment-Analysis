
from src.predict_sentiment import predict_sentiment

text = "I love this new AI project"

label, confidence = predict_sentiment(text)

print("Sentiment:", label)
print("Confidence:", confidence)
