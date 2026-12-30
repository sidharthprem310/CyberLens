#!/usr/bin/env python
"""
Independent CyberLens robustness validation.
Loads existing checkpoints and saved preprocessing bundles. Does not train models
or overwrite the original artifacts.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

# Import the project's existing data/model definitions.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from train_adv_nn import load_data, CyberLensFFNN, make_numeric_mask


def load_state_dict_compat(path, device):
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    return state


def metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_pred = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_attack": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if tn + fp else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if np.unique(y_true).size == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return result


def logits_and_probs(model, x):
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
    return probs.detach().cpu().numpy()


def attack_pgd(model, x, y, mask, epsilon, steps, step_size, random_start=True):
    """Single random-start L-infinity PGD; returns final sample and loss trace."""
    model.eval()
    if random_start:
        adv = x + torch.empty_like(x).uniform_(-epsilon, epsilon) * mask
        adv = torch.maximum(torch.minimum(adv, x + epsilon * mask), x - epsilon * mask)
    else:
        adv = x.clone()

    trace = []
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), y, reduction="mean")
        grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        with torch.no_grad():
            adv = adv + step_size * grad.sign() * mask
            adv = torch.maximum(torch.minimum(adv, x + epsilon * mask), x - epsilon * mask)
            delta = (adv - x).abs()
            trace.append({
                "mean_ce": float(loss.detach().item()),
                "mean_abs_delta": float(delta.mean().item()),
                "max_abs_delta": float(delta.max().item()),
            })
    return adv.detach(), trace


def attack_multi(model, x, y, mask, epsilon, steps, step_size, restarts):
    """Retain the highest per-sample CE candidate over random restarts."""
    model.eval()
    with torch.no_grad():
        best_adv = x.clone()
        best_loss = F.cross_entropy(model(x), y, reduction="none")

    restart_losses = []
    for _ in range(restarts):
        candidate, _ = attack_pgd(
            model, x, y, mask, epsilon, steps, step_size, random_start=True
        )
        with torch.no_grad():
            candidate_loss = F.cross_entropy(model(candidate), y, reduction="none")
            replace = candidate_loss > best_loss
            best_adv = torch.where(replace[:, None], candidate, best_adv)
            best_loss = torch.maximum(best_loss, candidate_loss)
            restart_losses.append(float(candidate_loss.mean().item()))
    return best_adv.detach(), restart_losses


def gradient_diagnostics(model, x, y, mask, epsilon):
    model.eval()
    x0 = x.detach().requires_grad_(True)
    clean_loss = F.cross_entropy(model(x0), y)
    clean_grad = torch.autograd.grad(clean_loss, x0)[0].detach()

    adv, _ = attack_pgd(
        model, x.detach(), y, mask, epsilon,
        steps=10, step_size=epsilon / 4.0, random_start=True
    )
    xa = adv.detach().requires_grad_(True)
    adv_loss = F.cross_entropy(model(xa), y)
    adv_grad = torch.autograd.grad(adv_loss, xa)[0].detach()

    g1 = clean_grad * mask
    g2 = adv_grad * mask
    flat1, flat2 = g1.flatten(), g2.flatten()
    cosine = F.cosine_similarity(flat1, flat2, dim=0).item()
    return {
        "clean_ce": float(clean_loss.item()),
        "adversarial_ce": float(adv_loss.item()),
        "clean_gradient_l2": float(torch.linalg.vector_norm(g1).item()),
        "adversarial_gradient_l2": float(torch.linalg.vector_norm(g2).item()),
        "clean_gradient_mean_abs": float(g1.abs().mean().item()),
        "adversarial_gradient_mean_abs": float(g2.abs().mean().item()),
        "gradient_cosine_similarity": float(cosine),
        "gradient_difference_l2": float(torch.linalg.vector_norm(g1 - g2).item()),
        "gradient_nonzero_fraction": float((g1 != 0).float().mean().item()),
    }


def split_conflict_audit(X, y, split_map):
    """Hash-screen feature rows, then exactly group candidates to detect conflicts."""
    hashes = pd.util.hash_pandas_object(X, index=False)
    frame = pd.DataFrame({
        "h": hashes.to_numpy(),
        "label": np.asarray(y),
        "split": np.asarray(split_map),
    })
    candidate_hashes = frame.groupby("h")["label"].nunique()
    candidate_hashes = candidate_hashes[candidate_hashes > 1].index
    positions = np.flatnonzero(hashes.isin(candidate_hashes).to_numpy())

    if len(positions) == 0:
        return {
            "hash_candidate_rows": 0,
            "exact_conflicting_feature_groups": 0,
            "conflicting_groups_crossing_splits": 0,
            "conflicting_rows_crossing_splits": 0,
        }

    candidate_X = X.iloc[positions].copy()
    candidate_X["_label"] = np.asarray(y)[positions]
    candidate_X["_split"] = np.asarray(split_map)[positions]

    grouped = candidate_X.groupby(list(X.columns), dropna=False, sort=False)
    conflict_groups = 0
    cross_split_groups = 0
    cross_split_rows = 0
    for _, group in grouped:
        if group["_label"].nunique() > 1:
            conflict_groups += 1
            if group["_split"].nunique() > 1:
                cross_split_groups += 1
                cross_split_rows += len(group)

    return {
        "hash_candidate_rows": int(len(positions)),
        "exact_conflicting_feature_groups": int(conflict_groups),
        "conflicting_groups_crossing_splits": int(cross_split_groups),
        "conflicting_rows_crossing_splits": int(cross_split_rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/cyberlens_binary.csv")
    parser.add_argument("--target", default="binary_label")
    parser.add_argument("--drop-columns", nargs="*", default=["attack_cat"])
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--output", default="artifacts/robustness_validation_v2")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Optional cap for quick diagnostics; 0 means full test set.")
    parser.add_argument("--epsilons", nargs="+", type=float,
                        default=[0.025, 0.05, 0.10])
    parser.add_argument("--pgd-steps", type=int, default=40)
    parser.add_argument("--pgd-restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = Path(args.artifacts)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Recreate the exact post-deduplication X/y table used by the training code.
    X, y, audit = load_data(
        Path(args.data), args.target, args.drop_columns,
        ["benign", "normal"],
        ["attack", "dos", "ddos", "reconnaissance", "exploits",
         "fuzzers", "analysis", "backdoor", "shellcode", "worms", "generic"]
    )

    split_dir = artifacts / "splits"
    split_indices = {}
    for name in ("train", "validation", "test"):
        p = split_dir / f"{name}_indices.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing saved split index: {p}")
        split_indices[name] = pd.read_csv(p)["original_row_index"].to_numpy(dtype=np.int64)

    # Verify the saved partitions are valid and disjoint.
    split_integrity = {}
    sets = {k: set(v.tolist()) for k, v in split_indices.items()}
    for name, idx in split_indices.items():
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"Duplicate row indices found in {name} split.")
        if len(idx) and (idx.min() < 0 or idx.max() >= len(X)):
            raise IndexError(f"{name} split contains indices outside the deduplicated dataset.")
        split_integrity[name] = int(len(idx))
    split_integrity["train_validation_overlap"] = len(sets["train"] & sets["validation"])
    split_integrity["train_test_overlap"] = len(sets["train"] & sets["test"])
    split_integrity["validation_test_overlap"] = len(sets["validation"] & sets["test"])
    if any(split_integrity[k] for k in (
        "train_validation_overlap", "train_test_overlap", "validation_test_overlap"
    )):
        raise ValueError("Saved split indices overlap. Stop and inspect split files.")

    split_map = np.full(len(X), "unassigned", dtype=object)
    for name, idx in split_indices.items():
        split_map[idx] = name
    conflict_audit = split_conflict_audit(X, y.to_numpy(), split_map)

    # Load preprocessing bundles and checkpoints.
    models = {}
    bundles = {}
    for model_name in ("baseline", "adv_nn"):
        model_dir = artifacts / model_name
        bundle_path = model_dir / "preprocessing_bundle.joblib"
        checkpoint_path = model_dir / "best_model.pt"
        if not bundle_path.exists() or not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing bundle/checkpoint for {model_name}")
        bundle = joblib.load(bundle_path)
        preprocessor = bundle["preprocessor"]

        if list(bundle["input_columns"]) != list(X.columns):
            raise ValueError(
                f"{model_name}: saved input columns do not match reconstructed dataset columns."
            )
        feature_names = list(bundle["feature_names"])
        test_idx = split_indices["test"]
        X_test_raw = X.iloc[test_idx]
        y_test = y.iloc[test_idx].to_numpy(dtype=np.int64)
        X_test_np = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float32)

        if X_test_np.shape[1] != len(feature_names):
            raise ValueError(f"{model_name}: transformed feature count mismatch.")

        model = CyberLensFFNN(X_test_np.shape[1], 128, 64).to(device)
        state = load_state_dict_compat(checkpoint_path, device)
        model.load_state_dict(state)
        model.eval()

        mask = make_numeric_mask(feature_names, device)
        models[model_name] = (model, mask, X_test_np, y_test)
        bundles[model_name] = bundle

    # Ensure both saved bundles transform the same test data identically.
    if not np.array_equal(
        models["baseline"][2], models["adv_nn"][2]
    ):
        raise ValueError("Baseline and ADV_NN preprocessing outputs differ.")

    # Optional cap for quick first pass, deterministic and class-order preserving.
    test_n = len(models["baseline"][2])
    if args.max_samples > 0 and args.max_samples < test_n:
        rng = np.random.default_rng(args.seed)
        chosen = np.sort(rng.choice(test_n, size=args.max_samples, replace=False))
        for name in models:
            model, mask, x_np, y_np = models[name]
            models[name] = (model, mask, x_np[chosen], y_np[chosen])

    report = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dataset_rows_after_dedup": int(len(X)),
        "test_rows_evaluated": int(len(models["baseline"][2])),
        "split_integrity": split_integrity,
        "conflicting_feature_split_audit": conflict_audit,
        "models": {},
        "configuration": {
            "epsilons": args.epsilons,
            "pgd_steps": args.pgd_steps,
            "pgd_restarts": args.pgd_restarts,
            "pgd_step_size": "epsilon/4",
            "perturbation_space": "standardized numeric transformed features only",
        },
    }

    detailed_rows = []
    for model_name, (model, mask, x_np, y_np) in models.items():
        print(f"\nValidating {model_name} ...", flush=True)
        x_all = torch.tensor(x_np, dtype=torch.float32, device=device)
        y_all = torch.tensor(y_np, dtype=torch.long, device=device)
        model_result = {}

        # Full clean evaluation.
        clean_probs = []
        with torch.no_grad():
            for start in range(0, len(x_all), args.batch_size):
                clean_probs.extend(logits_and_probs(
                    model, x_all[start:start + args.batch_size]
                ))
        model_result["clean"] = metrics(y_np, clean_probs)

        # Gradient diagnostics on a deterministic sample.
        sample_n = min(512, len(x_all))
        sample_x, sample_y = x_all[:sample_n], y_all[:sample_n]
        model_result["gradient_diagnostics_eps_0.10"] = gradient_diagnostics(
            model, sample_x, sample_y, mask, 0.10
        )

        for eps in args.epsilons:
            print(f"  epsilon={eps:.3f}", flush=True)
            aggregate_probs = {"fgsm": [], "pgd": [], "pgd_multi": []}
            pgd_traces = []
            multi_restart_losses = []
            perturbation_stats = []

            for start in range(0, len(x_all), args.batch_size):
                xb = x_all[start:start + args.batch_size]
                yb = y_all[start:start + args.batch_size]

                # FGSM
                x_req = xb.detach().requires_grad_(True)
                loss = F.cross_entropy(model(x_req), yb)
                grad = torch.autograd.grad(loss, x_req)[0]
                with torch.no_grad():
                    x_fgsm = xb + eps * grad.sign() * mask
                    x_fgsm = torch.maximum(torch.minimum(x_fgsm, xb + eps * mask),
                                            xb - eps * mask)

                # PGD with a longer trajectory than the original 10-step evaluation.
                x_pgd, trace = attack_pgd(
                    model, xb, yb, mask, eps,
                    args.pgd_steps, eps / 4.0, random_start=True
                )
                # Multi-restart PGD retains highest CE candidate per row.
                x_multi, restart_losses = attack_multi(
                    model, xb, yb, mask, eps,
                    args.pgd_steps, eps / 4.0, args.pgd_restarts
                )

                aggregate_probs["fgsm"].extend(logits_and_probs(model, x_fgsm))
                aggregate_probs["pgd"].extend(logits_and_probs(model, x_pgd))
                aggregate_probs["pgd_multi"].extend(logits_and_probs(model, x_multi))

                pgd_traces.append(trace)
                multi_restart_losses.extend(restart_losses)
                delta = (x_multi - xb).abs()
                perturbation_stats.append({
                    "max_abs_delta": float(delta.max().item()),
                    "mean_abs_delta": float(delta.mean().item()),
                    "numeric_mask_fraction": float(mask.mean().item()),
                    "masked_feature_change_max": float(
                        (delta * (1.0 - mask)).max().item()
                    ),
                })

            eps_key = str(eps)
            model_result[f"fgsm_eps_{eps_key}"] = metrics(y_np, aggregate_probs["fgsm"])
            model_result[f"pgd_eps_{eps_key}"] = metrics(y_np, aggregate_probs["pgd"])
            model_result[f"pgd_multi_eps_{eps_key}"] = metrics(y_np, aggregate_probs["pgd_multi"])
            model_result[f"pgd_diagnostics_eps_{eps_key}"] = {
                "batch_loss_traces": pgd_traces,
                "multi_restart_mean_ce_by_restart": multi_restart_losses,
                "perturbation_stats_by_batch": perturbation_stats,
            }

            for attack_name in ("fgsm", "pgd", "pgd_multi"):
                row = {
                    "model": model_name,
                    "epsilon": eps,
                    "attack": attack_name,
                    **model_result[f"{attack_name}_eps_{eps_key}"],
                }
                detailed_rows.append(row)

        report["models"][model_name] = model_result

    report_path = output_dir / "robustness_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(detailed_rows).to_csv(
        output_dir / "robustness_metrics.csv", index=False
    )
    print("\nValidation complete.")
    print(f"JSON report: {report_path}")
    print(f"CSV metrics: {output_dir / 'robustness_metrics.csv'}")
    print("Original checkpoints and artifacts were not modified.")


if __name__ == "__main__":
    main()
