
import torch
import pandas as pd
import os
import platform

print("===== SYSTEM INFORMATION =====")
print("Python platform:", platform.platform())
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n===== DATASET CHECK =====")

for path in [
    "data/processed/cyberlens_binary.csv",
    "data/processed/cyberlens_multiclass.csv"
]:
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=5)
        print(path, "FOUND")
        print("Columns:", len(df.columns))
    else:
        print(path, "NOT FOUND")
