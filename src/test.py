from predict import predict_sarcasm

text = "Great, another Monday morning meeting."

label, confidence = predict_sarcasm(text)

print("Prediction:", label)
print("Confidence:", confidence, "%")