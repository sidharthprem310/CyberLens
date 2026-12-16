
import pandas as pd

# 1. Numeric labels in Label.csv
labels = pd.read_csv("data/raw/Label.csv")

print("\nNUMERIC LABEL DISTRIBUTION")
print(labels["Label"].value_counts().sort_index())

# 2. Text labels in CICFlowMeter_out.csv
print("\nTEXT LABEL DISTRIBUTION")

counts = {}

for chunk in pd.read_csv(
    "data/raw/CICFlowMeter_out.csv",
    usecols=["Label"],
    chunksize=200000
):
    values = chunk["Label"].value_counts()

    for label, count in values.items():
        counts[label] = counts.get(label, 0) + count

for label, count in sorted(counts.items()):
    print(f"{label}: {count}")

# 3. Compare feature columns
data = pd.read_csv("data/raw/Data.csv", nrows=1)
flow = pd.read_csv("data/raw/CICFlowMeter_out.csv", nrows=1)

data_features = set(data.columns)
flow_features = set(flow.columns)

print("\nFEATURE COMPARISON")
print("Data.csv feature count:", len(data_features))
print("CICFlowMeter feature count:", len(flow_features))

print("\nFeatures in Data.csv but not CICFlowMeter:")
print(sorted(data_features - flow_features))

print("\nFeatures in CICFlowMeter but not Data.csv:")
print(sorted(flow_features - data_features))
