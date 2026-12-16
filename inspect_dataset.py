
import pandas as pd
import os

files = [
    "data/raw/Data.csv",
    "data/raw/Label.csv",
    "data/raw/CICFlowMeter_out.csv"
]

for path in files:
    print("\n" + "=" * 60)
    print("FILE:", path)

    if not os.path.exists(path):
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path, nrows=5)

    print("Columns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nTotal rows and columns:")
    print(pd.read_csv(path).shape)

if os.path.exists("data/raw/Label.csv"):
    labels = pd.read_csv("data/raw/Label.csv")

    print("\nLABEL DISTRIBUTION:")
    print(labels.iloc[:, 0].value_counts(dropna=False))
