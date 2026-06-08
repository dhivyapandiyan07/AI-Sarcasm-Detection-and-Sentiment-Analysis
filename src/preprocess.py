import pandas as pd
import json

data=[]

with open(
    "data/Sarcasm_Headlines_Dataset_v2.json",
    "r",
    encoding="utf-8"
) as f:
    for line in f:
        data.append(json.loads(line))

df=pd.DataFrame(data)

print(df.head())
print("\nShape:",df.shape)
print("\nColumns:",df.columns.tolist())
print("\nClass Distribution:")
print(df["is_sarcastic"].value_counts())