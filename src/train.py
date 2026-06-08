import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report

data=[]

with open(
    "data/Sarcasm_Headlines_Dataset_v2.json",
    "r",
    encoding="utf-8"
) as f:
    for line in f:
        data.append(json.loads(line))

df=pd.DataFrame(data)

X=df["headline"]
y=df["is_sarcastic"]

vectorizer=TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X=vectorizer.fit_transform(X)

X_train,X_test,y_train,y_test=\
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model=LogisticRegression(
    max_iter=1000
)

model.fit(X_train,y_train)

pred=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))
print(classification_report(y_test,pred))

joblib.dump(
    model,
    "models/sarcasm_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/vectorizer.pkl"
)

print("Model Saved Successfully")