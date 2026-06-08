
from src.predict_roberta import predict_sarcasm

text = "Wow, I absolutely love getting stuck in traffic."

label, confidence = predict_sarcasm(text)

print("Prediction:", label)
print("Confidence:", confidence)

