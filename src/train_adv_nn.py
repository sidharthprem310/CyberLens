#!/usr/bin/env python3
"""
CyberLens HPC training starter.

Binary classification:
  0 = Benign/Normal
  1 = Attack

Implements:
  - CSV audit and explicit binary-label mapping
  - leakage-aware train/validation/test split
  - train-only imputation, one-hot encoding and scaling
  - FFNN baseline
  - ADV_NN with curriculum PGD, clean/adversarial CE,
    input-gradient alignment and hidden-feature smoothing
  - clean, FGSM and PGD evaluation at multiple epsilon budgets

IMPORTANT:
  Verify the dataset's label semantics and excluded columns before running.
  This starter does not automatically merge CICFlowMeter.csv with another
  dataset. Only train on records with verified labels and compatible schemas.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class Config:
    seed = 42
    test_size = 0.15
    val_size = 0.15
    batch_size = 1024
    epochs = 50
    learning_rate = 1e-3
    weight_decay = 1e-5
    hidden1 = 128
    hidden2 = 64
    epsilon_max = 0.10
    pgd_steps = 5
    pgd_step_size = 0.02
    lambda_align = 0.01
    lambda_smooth = 0.01
    patience = 8
    num_workers = 0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_columns(df):
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
    return df


def map_binary_labels(series, benign_labels, attack_labels):
    """Map only explicitly configured labels; reject unknown values."""
    normalized = series.astype("string").str.strip().str.lower()
    if normalized.isna().any():
        raise ValueError("Target column contains missing labels.")

    # Also accept numeric 0/1 when the complete observed set is exactly {0,1}.
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and set(numeric.unique()).issubset({0, 1}):
        return numeric.astype("int64")

    benign = {str(x).strip().lower() for x in benign_labels}
    attacks = {str(x).strip().lower() for x in attack_labels}
    observed = set(normalized.unique())
    unknown = observed - benign - attacks
    if unknown:
        raise ValueError(
            "Unmapped target labels found: "
            + repr(sorted(unknown))
            + ". Set --benign-labels and --attack-labels explicitly."
        )
    return normalized.map(lambda x: 0 if x in benign else 1).astype("int64")


def load_data(path, target, drop_columns, benign_labels, attack_labels):
    df = normalize_columns(pd.read_csv(path, low_memory=False))
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found. Columns: {list(df.columns)}")

    audit = {
        "source": str(path),
        "sha256": sha256_file(path),
        "rows_before_deduplication": int(len(df)),
        "columns": list(df.columns),
        "missing_by_column": df.isna().sum().astype(int).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    df = df.drop_duplicates().reset_index(drop=True)
    y = map_binary_labels(df[target], benign_labels, attack_labels)

    excluded = {target}
    excluded.update(drop_columns or [])
    # Conservative default identifier exclusions. Review before using.
    excluded_names = {
        "id", "flow_id", "src_ip", "dst_ip", "source_ip",
        "destination_ip", "srcip", "dstip"
    }
    excluded.update(c for c in df.columns if c.lower() in excluded_names)

    missing_drop = sorted(set(drop_columns or []) - set(df.columns))
    if missing_drop:
        raise ValueError(f"Requested drop columns not found: {missing_drop}")

    X = df.drop(columns=list(excluded), errors="ignore").copy()
    if X.empty:
        raise ValueError("No predictor columns remain after exclusions.")

    # Convert object columns to numeric only when all non-null values parse.
    for col in X.select_dtypes(include=["object", "string"]).columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        non_null = X[col].notna()
        if non_null.any() and converted[non_null].notna().all():
            X[col] = converted

    X = X.replace([np.inf, -np.inf], np.nan)
    all_missing = [c for c in X.columns if X[c].isna().all()]
    X = X.drop(columns=all_missing)
    if X.empty:
        raise ValueError("All predictor columns are empty.")

    audit.update({
        "rows_after_deduplication": int(len(X)),
        "predictor_columns": list(X.columns),
        "all_missing_columns_removed": all_missing,
        "class_distribution": y.value_counts().sort_index().astype(int).to_dict(),
    })
    return X, y, audit


def make_preprocessor(X):
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", num_pipe, numeric))

    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                    dtype=np.float32)
        except TypeError:  # compatibility with older scikit-learn
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False,
                                    dtype=np.float32)
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder)
        ])
        transformers.append(("categorical", cat_pipe, categorical))

    return ColumnTransformer(transformers, remainder="drop"), numeric


class CyberLensFFNN(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.output = nn.Linear(hidden2, 2)

    def forward(self, x, return_features=False):
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        logits = self.output(h2)
        return (logits, h2) if return_features else logits


def make_numeric_mask(feature_names, device):
    # Only continuous numeric outputs are perturbed. One-hot outputs remain fixed.
    mask = np.array([1.0 if str(n).startswith("numeric__") else 0.0
                     for n in feature_names], dtype=np.float32)
    if not mask.any():
        raise ValueError(
            "No numeric transformed features found. PGD requires eligible "
            "numeric features; inspect the input schema."
        )
    return torch.tensor(mask, dtype=torch.float32, device=device)


def pgd_attack(model, x, y, epsilon, steps, step_size, mask):
    model.eval()
    original = x.detach()
    adv = original + torch.empty_like(original).uniform_(-epsilon, epsilon) * mask
    adv = torch.maximum(torch.minimum(adv, original + epsilon * mask),
                        original - epsilon * mask)

    for _ in range(steps):
        adv.requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        grad = torch.autograd.grad(loss, adv)[0]
        with torch.no_grad():
            adv = adv.detach() + step_size * grad.sign() * mask
            adv = torch.maximum(torch.minimum(adv, original + epsilon * mask),
                                original - epsilon * mask)
    return adv.detach()


def fgsm_attack(model, x, y, epsilon, mask):
    model.eval()
    adv = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(adv), y)
    grad = torch.autograd.grad(loss, adv)[0]
    return (adv.detach() + epsilon * grad.sign() * mask).detach()


def evaluate_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            total += F.cross_entropy(model(xb), yb).item()
            count += 1
    return total / max(count, 1)


def train_baseline(model, train_loader, val_loader, cfg, device, out_dir):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    best, stale, history = float("inf"), 0, []
    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        start = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item()
        val = evaluate_loss(model, val_loader, device)
        train_loss = running / max(len(train_loader), 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_loss": val})
        print(f"[BASELINE] {epoch+1}/{cfg.epochs} train={train_loss:.5f} "
              f"val={val:.5f} seconds={time.time()-start:.1f}", flush=True)
        if val < best:
            best, stale = val, 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            stale += 1
        if stale >= cfg.patience:
            print("[BASELINE] Early stopping.", flush=True)
            break
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out_dir / "best_model.pt",
                                     map_location=device, weights_only=True))
    return model


def train_adv_nn(model, train_loader, val_loader, mask, cfg, device, out_dir):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    best, stale, history = float("inf"), 0, []
    for epoch in range(cfg.epochs):
        epsilon = cfg.epsilon_max * (epoch + 1) / cfg.epochs
        model.train()
        totals = np.zeros(5, dtype=np.float64)
        start = time.time()

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            x_adv = pgd_attack(model, xb, yb, epsilon,
                               cfg.pgd_steps, cfg.pgd_step_size, mask)

            x_clean = xb.detach().clone().requires_grad_(True)
            x_adv = x_adv.detach().clone().requires_grad_(True)

            optimizer.zero_grad(set_to_none=True)
            logits_clean, feat_clean = model(x_clean, return_features=True)
            logits_adv, feat_adv = model(x_adv, return_features=True)

            loss_clean = F.cross_entropy(logits_clean, yb)
            loss_adv = F.cross_entropy(logits_adv, yb)

            grad_clean = torch.autograd.grad(
                loss_clean, x_clean, create_graph=True, retain_graph=True
            )[0]
            grad_adv = torch.autograd.grad(
                loss_adv, x_adv, create_graph=True, retain_graph=True
            )[0]

            loss_align = ((grad_clean - grad_adv) ** 2).mean()
            loss_smooth = ((feat_clean - feat_adv) ** 2).mean()
            total = (loss_clean + loss_adv
                     + cfg.lambda_align * loss_align
                     + cfg.lambda_smooth * loss_smooth)
            total.backward()
            optimizer.step()

            totals += np.array([
                total.item(), loss_clean.item(), loss_adv.item(),
                loss_align.item(), loss_smooth.item()
            ])

        totals /= max(len(train_loader), 1)
        val = evaluate_loss(model, val_loader, device)
        record = {
            "epoch": epoch + 1, "epsilon": epsilon,
            "total_loss": float(totals[0]),
            "clean_ce": float(totals[1]),
            "adversarial_ce": float(totals[2]),
            "gradient_alignment": float(totals[3]),
            "feature_smoothing": float(totals[4]),
            "val_loss": val
        }
        history.append(record)
        print(f"[ADV_NN] {epoch+1}/{cfg.epochs} eps={epsilon:.4f} "
              f"total={totals[0]:.5f} val={val:.5f} "
              f"seconds={time.time()-start:.1f}", flush=True)

        if val < best:
            best, stale = val, 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            stale += 1
        if stale >= cfg.patience:
            print("[ADV_NN] Early stopping.", flush=True)
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out_dir / "best_model.pt",
                                     map_location=device, weights_only=True))
    return model


def evaluate(model, loader, mask, device, attack, epsilon, cfg):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if attack == "fgsm":
            x_eval = fgsm_attack(model, xb, yb, epsilon, mask)
        elif attack == "pgd":
            x_eval = pgd_attack(model, xb, yb, epsilon,
                                cfg.pgd_steps, cfg.pgd_step_size, mask)
        else:
            x_eval = xb
        with torch.no_grad():
            probs = torch.softmax(model(x_eval), dim=1)
            pred = probs.argmax(dim=1)
        y_true.extend(yb.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        y_prob.extend(probs[:, 1].cpu().numpy())

    y_true, y_pred, y_prob = map(np.asarray, (y_true, y_pred, y_prob))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "attack": attack or "clean",
        "epsilon": float(epsilon),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted",
                                      zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1],
            target_names=["Benign", "Attack"],
            zero_division=0, output_dict=True
        )
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to labelled CSV")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--drop-columns", nargs="*", default=[])
    parser.add_argument("--benign-labels", nargs="*",
                        default=["benign", "normal"])
    parser.add_argument("--attack-labels", nargs="*",
                        default=["attack", "dos", "ddos", "reconnaissance",
                                 "exploits", "fuzzers", "analysis", "backdoor",
                                 "shellcode", "worms", "generic"])
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--epsilon-max", type=float, default=Config.epsilon_max)
    parser.add_argument("--eval-epsilons", nargs="*", type=float,
                        default=[0.025, 0.05, 0.10])
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    cfg = Config()
    cfg.seed, cfg.epochs, cfg.batch_size = args.seed, args.epochs, args.batch_size
    cfg.epsilon_max = args.epsilon_max
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    output = Path(args.output)
    baseline_dir, adv_dir = output / "baseline", output / "adv_nn"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    adv_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    X, y, audit = load_data(
        data_path, args.target, args.drop_columns,
        args.benign_labels, args.attack_labels
    )
    audit["class_distribution"] = {
        str(k): int(v) for k, v in y.value_counts().sort_index().items()
    }
    (output / "dataset_audit.json").write_text(json.dumps(audit, indent=2,
                                                          default=str))
    print("Rows:", len(X), "features before encoding:", X.shape[1])
    print("Class distribution:", audit["class_distribution"])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=cfg.test_size + cfg.val_size,
        stratify=y, random_state=cfg.seed
    )
    test_fraction_of_temp = cfg.test_size / (cfg.test_size + cfg.val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_fraction_of_temp,
        stratify=y_temp, random_state=cfg.seed
    )

    preprocessor, _ = make_preprocessor(X_train)
    X_train_np = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_val_np = np.asarray(preprocessor.transform(X_val), dtype=np.float32)
    X_test_np = np.asarray(preprocessor.transform(X_test), dtype=np.float32)
    feature_names = preprocessor.get_feature_names_out().tolist()

    bundle = {
        "preprocessor": preprocessor,
        "input_columns": list(X.columns),
        "feature_names": feature_names,
        "target_column": args.target,
        "label_mapping": {"Benign": 0, "Attack": 1}
    }
    joblib.dump(bundle, adv_dir / "preprocessing_bundle.joblib")
    joblib.dump(bundle, baseline_dir / "preprocessing_bundle.joblib")

    split_dir = output / "splits"
    split_dir.mkdir(exist_ok=True)
    for name, idx in [("train", X_train.index), ("validation", X_val.index),
                      ("test", X_test.index)]:
        pd.Series(idx, name="original_row_index").to_csv(
            split_dir / f"{name}_indices.csv", index=False
        )

    def loader(a, b, shuffle):
        ds = TensorDataset(torch.tensor(a, dtype=torch.float32),
                           torch.tensor(np.asarray(b), dtype=torch.long))
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=cfg.num_workers,
                          pin_memory=(device.type == "cuda"))

    train_loader = loader(X_train_np, y_train, True)
    val_loader = loader(X_val_np, y_val, False)
    test_loader = loader(X_test_np, y_test, False)

    mask = make_numeric_mask(feature_names, device)
    input_dim = X_train_np.shape[1]

    baseline = CyberLensFFNN(input_dim, cfg.hidden1, cfg.hidden2).to(device)
    baseline = train_baseline(baseline, train_loader, val_loader,
                              cfg, device, baseline_dir)

    adv_model = CyberLensFFNN(input_dim, cfg.hidden1, cfg.hidden2).to(device)
    adv_model = train_adv_nn(adv_model, train_loader, val_loader,
                             mask, cfg, device, adv_dir)

    results = {"baseline": {}, "adv_nn": {}}
    results["baseline"]["clean"] = evaluate(
        baseline, test_loader, mask, device, None, 0.0, cfg
    )
    results["adv_nn"]["clean"] = evaluate(
        adv_model, test_loader, mask, device, None, 0.0, cfg
    )

    for eps in args.eval_epsilons:
        results["adv_nn"][f"fgsm_eps_{eps}"] = evaluate(
            adv_model, test_loader, mask, device, "fgsm", eps, cfg
        )
        results["adv_nn"][f"pgd_eps_{eps}"] = evaluate(
            adv_model, test_loader, mask, device, "pgd", eps, cfg
        )

    (output / "evaluation_results.json").write_text(
        json.dumps(results, indent=2)
    )

    metadata = {
        "model": "CyberLens_ADV_NN",
        "architecture": [input_dim, cfg.hidden1, cfg.hidden2, 2],
        "task": "binary_classification",
        "seed": cfg.seed,
        "epochs_requested": cfg.epochs,
        "batch_size": cfg.batch_size,
        "epsilon_max": cfg.epsilon_max,
        "pgd_steps": cfg.pgd_steps,
        "pgd_step_size": cfg.pgd_step_size,
        "lambda_align": cfg.lambda_align,
        "lambda_smooth": cfg.lambda_smooth,
        "feature_names": feature_names,
        "dataset": str(data_path),
        "dataset_sha256": sha256_file(data_path),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_version": torch.version.cuda
    }
    (adv_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\nTraining and evaluation complete.")
    print("Artifacts:", output.resolve())


if __name__ == "__main__":
    main()
