import pandas as pd

df = pd.read_csv(
    "data/twitter_training.csv",
    header=None
)

print(df.head())
print(df.shape)