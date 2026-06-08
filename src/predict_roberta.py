
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

import torch

tokenizer = AutoTokenizer.from_pretrained(
    "models/roberta_model"
)

model = AutoModelForSequenceClassification.from_pretrained(
    "models/roberta_model"
)

def predict_sarcasm(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=32
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(
        outputs.logits,
        dim=1
    )

    confidence = round(
        torch.max(probs).item() * 100,
        2
    )

    prediction = torch.argmax(
        probs,
        dim=1
    ).item()

    if prediction == 1:
        label = "Sarcastic"
    else:
        label = "Non-Sarcastic"

    return label, confidence

