
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading Data.csv...")
X = pd.read_csv(RAW / "Data.csv")

print("Loading Label.csv...")
y = pd.read_csv(RAW / "Label.csv")

# Verify row alignment at the structural level
if len(X) != len(y):
    raise ValueError(
        f"Row count mismatch: Data={len(X)}, Labels={len(y)}"
    )

if "Label" not in y.columns:
    raise ValueError("Label.csv must contain a Label column")

if y["Label"].isna().any():
    raise ValueError("Missing labels found")

# Numeric label to attack category mapping
label_mapping = {
    0: "Benign",
    1: "Analysis",
    2: "Backdoor",
    3: "DoS",
    4: "Exploits",
    5: "Fuzzers",
    6: "Generic",
    7: "Reconnaissance",
    8: "Shellcode",
    9: "Worms"
}

y["Label"] = pd.to_numeric(y["Label"], errors="raise").astype(int)

unknown = set(y["Label"].unique()) - set(label_mapping)
if unknown:
    raise ValueError(f"Unknown numeric labels: {unknown}")

# Preserve original multiclass label
prepared = X.copy()
prepared["attack_cat"] = y["Label"].map(label_mapping)

# Binary target: 0 = Benign, 1 = Attack
prepared["binary_label"] = (
    prepared["attack_cat"] != "Benign"
).astype(int)

# Validate output
print("\nMulticlass distribution:")
print(prepared["attack_cat"].value_counts())

print("\nBinary distribution:")
print(prepared["binary_label"].value_counts())

print("\nMissing values:", prepared.isna().sum().sum())

# Save separate datasets
prepared.to_csv(
    OUT / "cyberlens_multiclass.csv",
    index=False
)

prepared.to_csv(
    OUT / "cyberlens_binary.csv",
    index=False
)

print("\nPrepared datasets saved successfully.")
print("Multiclass:", OUT / "cyberlens_multiclass.csv")
print("Binary:", OUT / "cyberlens_binary.csv")
print("Shape:", prepared.shape)
