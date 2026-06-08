
import pandas as pd
import json

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# Load Dataset
data = []

with open(
    "data/Sarcasm_Headlines_Dataset_v2.json",
    "r",
    encoding="utf-8"
) as f:

    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# Keep required columns
df = df[["headline", "is_sarcastic"]]

# Rename target column
df = df.rename(
    columns={
        "is_sarcastic": "labels"
    }
)

# Use smaller sample for faster training
df = df.sample(
    n=5000,
    random_state=42
)

# Convert to HuggingFace Dataset
dataset = Dataset.from_pandas(df)

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "roberta-base"
)

# Tokenization
def tokenize(batch):

    return tokenizer(
        batch["headline"],
        truncation=True,
        padding="max_length",
        max_length=32
    )

dataset = dataset.map(tokenize)

# Remove text column
dataset = dataset.remove_columns(
    ["headline"]
)

# Convert to torch tensors
dataset.set_format("torch")

# Load Model
model = AutoModelForSequenceClassification.from_pretrained(
    "roberta-base",
    num_labels=2
)

# Training Settings
training_args = TrainingArguments(
    output_dir="models/roberta_model",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    save_strategy="epoch",
    logging_steps=100
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# Train
trainer.train()

# Save Model
model.save_pretrained(
    "models/roberta_model"
)

tokenizer.save_pretrained(
    "models/roberta_model"
)

print("RoBERTa Model Saved Successfully")

