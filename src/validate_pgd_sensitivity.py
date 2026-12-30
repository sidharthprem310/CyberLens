#!/usr/bin/env python3
"""PGD iteration and step-size sensitivity validation for CyberLens checkpoints.

This script loads existing models and preprocessing bundles. It does not train,
save, or modify model parameters or any pre-existing project artifact.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from train_adv_nn import CyberLensFFNN, load_data, make_numeric_mask  # noqa: E402


MODEL_NAMES = ("baseline", "adv_nn")
EPSILONS = (0.025, 0.05, 0.10)
ITERATION_COUNTS = (20, 40, 100)
STEP_FACTORS = (0.1, 0.25, 0.5)
RESTARTS = 10


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_state_dict_compat(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def build_configurations():
    """Return unique configurations and the experiment(s) each represents."""
    configs = {}
    for epsilon in EPSILONS:
        for steps in ITERATION_COUNTS:
            factor = 0.25
            key = (epsilon, steps, factor)
            configs[key] = {
                "epsilon": epsilon,
                "steps": steps,
                "step_factor": factor,
                "experiments": ["iteration_sensitivity"],
            }
        for factor in STEP_FACTORS:
            key = (epsilon, 40, factor)
            if key in configs:
                configs[key]["experiments"].append("step_size_sensitivity")
            else:
                configs[key] = {
                    "epsilon": epsilon,
                    "steps": 40,
                    "step_factor": factor,
                    "experiments": ["step_size_sensitivity"],
                }
    return list(configs.values())


def seed_for_config(base_seed, config):
    """Stable config-specific seed shared across models and all batches."""
    eps_code = int(round(config["epsilon"] * 1_000_000))
    factor_code = int(round(config["step_factor"] * 1_000_000))
    return int((base_seed + eps_code * 17 + config["steps"] * 101 + factor_code * 13) % (2**31 - 1))


def make_generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def logits_probabilities(model, x):
    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)[:, 1]
    if not torch.isfinite(logits).all() or not torch.isfinite(probabilities).all():
        raise FloatingPointError("Model produced non-finite logits or probabilities.")
    return logits, probabilities


def perturbation_tolerance(original, epsilon):
    """Allow only the scalar epsilon's rounding when represented in input dtype."""
    represented_epsilon = torch.tensor(
        epsilon, dtype=original.dtype, device=original.device
    ).item()
    return abs(float(represented_epsilon) - float(epsilon))


def project_linf(candidate, original, epsilon, mask):
    """Project in delta space and correct any representable boundary overshoot."""
    if not torch.isfinite(candidate).all() or not torch.isfinite(original).all():
        raise FloatingPointError("Non-finite value encountered during projection.")

    delta = candidate - original
    delta = torch.clamp(delta, min=-epsilon, max=epsilon) * mask
    projected = original + delta

    # Addition can round an endpoint away from the original by one ULP, making
    # (projected - original) slightly larger than epsilon. Move only those
    # entries one representable value toward the original input.
    tolerance = perturbation_tolerance(original, epsilon)
    actual_delta = projected.to(torch.float64) - original.to(torch.float64)
    outside_budget = actual_delta.abs() > float(epsilon) + tolerance
    if outside_budget.any():
        inward = torch.nextafter(projected, original)
        projected = torch.where(outside_budget, inward, projected)
        actual_delta = projected.to(torch.float64) - original.to(torch.float64)

    measured_max = float(actual_delta.abs().max().item())
    if measured_max > float(epsilon) + tolerance:
        raise RuntimeError(
            "L-infinity projection exceeded epsilon beyond dtype tolerance: "
            f"measured={measured_max:.12g}, epsilon={epsilon:.12g}, "
            f"tolerance={tolerance:.12g}."
        )
    excluded_delta = (
        actual_delta.abs() * (1.0 - mask.to(torch.float64))
    ).max().item()
    if excluded_delta != 0.0:
        raise RuntimeError(
            f"Projection changed an excluded feature by {excluded_delta:.12g}."
        )
    return projected, measured_max, tolerance


def pgd_restart(model, x, y, mask, epsilon, steps, step_size, generator):
    """Run one random-start CE PGD trajectory and verify each operation."""
    original = x.detach()
    random_delta = torch.empty_like(original).uniform_(
        -epsilon, epsilon, generator=generator
    ) * mask
    adv, _, _ = project_linf(
        original + random_delta, original, epsilon, mask
    )

    for iteration in range(steps):
        adv = adv.detach().requires_grad_(True)
        logits = model(adv)
        loss = F.cross_entropy(logits, y, reduction="mean")
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite PGD loss at iteration {iteration + 1}/{steps}."
            )
        grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        if grad is None or grad.shape != adv.shape:
            raise RuntimeError(f"Invalid input gradient at iteration {iteration + 1}.")
        if not torch.isfinite(grad).all():
            raise FloatingPointError(
                f"Non-finite input gradient at iteration {iteration + 1}/{steps}."
            )

        with torch.no_grad():
            update = adv + step_size * grad.sign() * mask
            adv, max_delta, tolerance = project_linf(
                update, original, epsilon, mask
            )
            if not torch.isfinite(adv).all():
                raise FloatingPointError(
                    f"Non-finite adversarial input at iteration {iteration + 1}."
                )
            if max_delta > epsilon + tolerance:
                raise RuntimeError(
                    "L-infinity bound violated after projection: "
                    f"measured={max_delta}, epsilon={epsilon}, "
                    f"tolerance={tolerance}."
                )

    return adv.detach()


def worst_of_restarts(model, x, y, mask, config, config_seed):
    """Keep per-sample highest-CE candidate across clean input and 10 restarts."""
    epsilon = config["epsilon"]
    step_size = epsilon * config["step_factor"]
    with torch.no_grad():
        clean_losses = F.cross_entropy(model(x), y, reduction="none")
        if not torch.isfinite(clean_losses).all():
            raise FloatingPointError("Non-finite clean CE before PGD.")
        best_loss = clean_losses.clone()
        best_adv = x.detach().clone()

    for restart in range(RESTARTS):
        # Reset the same generator seed for each model. Models see identical
        # random starts for a given sample/configuration/restart.
        generator = make_generator(x.device, config_seed + restart * 10_007)
        candidate = pgd_restart(
            model, x, y, mask, epsilon, config["steps"], step_size, generator
        )
        with torch.no_grad():
            candidate_loss = F.cross_entropy(
                model(candidate), y, reduction="none"
            )
            if not torch.isfinite(candidate_loss).all():
                raise FloatingPointError(
                    f"Non-finite final CE in restart {restart + 1}/{RESTARTS}."
                )
            improve = candidate_loss > best_loss
            best_loss = torch.where(improve, candidate_loss, best_loss)
            best_adv = torch.where(improve[:, None], candidate, best_adv)

    return best_adv, best_loss


def evaluate_adversarial(model, x, y, mask, config, config_seed):
    model.eval()
    clean_logits, clean_probs = logits_probabilities(model, x)
    clean_pred = (clean_probs >= 0.5).long()
    adv_x, _ = worst_of_restarts(model, x, y, mask, config, config_seed)
    adv_logits, adv_probs = logits_probabilities(model, adv_x)
    adv_losses = F.cross_entropy(adv_logits, y, reduction="none")
    if not torch.isfinite(adv_losses).all():
        raise FloatingPointError("Non-finite adversarial CE at evaluation.")

    delta = adv_x.to(torch.float64) - x.to(torch.float64)
    max_delta = float(delta.abs().max().item())
    tolerance = perturbation_tolerance(x, config["epsilon"])
    if max_delta > config["epsilon"] + tolerance:
        raise RuntimeError(
            "Final perturbation bound exceeded beyond dtype tolerance: "
            f"measured={max_delta}, epsilon={config['epsilon']}, "
            f"tolerance={tolerance}."
        )
    if float((delta.abs() * (1.0 - mask.to(torch.float64))).max().item()) != 0.0:
        raise RuntimeError("Final perturbation changed a masked feature.")

    adv_pred = (adv_probs >= 0.5).long()
    clean_correct = clean_pred.eq(y)
    return {
        "adversarial_cross_entropy": float(adv_losses.mean().item()),
        "max_abs_perturbation": max_delta,
        "mean_abs_perturbation": float(delta.abs().mean().item()),
        "permitted_epsilon": float(config["epsilon"]),
        "perturbation_bound_tolerance": float(tolerance),
        "finite_final_losses": bool(torch.isfinite(adv_losses).all().item()),
        "gradient_steps_completed": int(config["steps"] * RESTARTS),
        "_probabilities": adv_probs.detach().cpu().numpy().astype(np.float64),
        "_predictions": adv_pred.detach().cpu().numpy().astype(np.int64),
        "_losses": adv_losses.detach().cpu().numpy().astype(np.float64),
        "_clean_correct": clean_correct.detach().cpu().numpy().astype(bool),
        "_successes": (clean_correct & adv_pred.ne(y)).detach().cpu().numpy().astype(bool),
        "_delta_sum": float(delta.abs().sum().item()),
        "_delta_numel": int(delta.numel()),
    }


def write_outputs(output_dir, result_rows, report, log_lines):
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(
        output_dir / "pgd_sensitivity_metrics.csv", index=False
    )
    (output_dir / "pgd_sensitivity_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "pgd_sensitivity_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default=str(PROJECT_ROOT / "data/processed/cyberlens_binary.csv"),
        help="Processed input CSV used by the saved training run.",
    )
    parser.add_argument(
        "--artifacts", default=str(PROJECT_ROOT / "artifacts"),
        help="Directory containing saved checkpoints, bundles, and split indices.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "artifacts/stage2_validation/pgd_sensitivity_and_diversity"),
        help="New output directory for this experiment.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="Deterministic cap from the saved test partition; 0 uses all test rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace this run's three output files if they already exist.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.max_samples < 0:
        parser.error("--max-samples cannot be negative.")

    data_path = resolve_path(args.data)
    artifacts = resolve_path(args.artifacts)
    output_dir = resolve_path(args.output)
    if output_dir.resolve() == artifacts.resolve():
        parser.error("--output must be a new subdirectory, not the artifacts root.")
    output_names = (
        "pgd_sensitivity_metrics.csv",
        "pgd_sensitivity_report.json",
        "pgd_sensitivity_log.txt",
    )
    existing_outputs = [name for name in output_names if (output_dir / name).exists()]
    if existing_outputs and not args.overwrite:
        parser.error(
            "Refusing to overwrite existing output file(s): "
            + ", ".join(existing_outputs)
            + ". Choose a new --output directory or pass --overwrite."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_lines = [
        "CyberLens PGD sensitivity validation",
        f"seed={args.seed}", f"device={device}",
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}",
        f"data={data_path}", f"artifacts={artifacts}",
        f"batch_size={args.batch_size}", f"max_samples={args.max_samples}",
        "attack=untargeted white-box cross-entropy PGD; random start; L-infinity projection after every update",
        f"restarts={RESTARTS}; epsilon_values={list(EPSILONS)}",
        f"iteration_experiment_steps={list(ITERATION_COUNTS)}; iteration_step_size=epsilon/4",
        f"step_size_experiment_steps=40; step_factors={list(STEP_FACTORS)}",
        "restart selection=per-sample highest CE over clean input and all random restarts",
    ]
    report = {
        "status": "running",
        "seed": args.seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "data_path": str(data_path),
        "artifacts_path": str(artifacts),
        "batch_size": args.batch_size,
        "max_samples_requested": args.max_samples,
        "restarts": RESTARTS,
        "attack_method": "untargeted white-box cross-entropy PGD",
        "random_start": True,
        "perturbation_norm": "L-infinity",
        "projection": "elementwise clamp to original +/- epsilon on eligible transformed numeric features",
        "model_decision_threshold": 0.5,
        "configuration_count_unique": len(build_configurations()),
        "configs": build_configurations(),
        "checks": {
            "finite_losses_required": True,
            "finite_gradients_required": True,
            "gradient_shape_required": True,
            "projection_checked_each_iteration": True,
            "projection_method": "clamp candidate-original in delta space, reconstruct, then move one ULP toward original if represented delta exceeds epsilon",
            "bound_tolerance": "only the scalar epsilon rounding error in the input tensor dtype; larger represented excesses are corrected or fail",
            "masked_feature_changes_forbidden": True,
            "failure_policy": "record failure and stop; do not skip configurations",
        },
        "results": [],
        "failures": [],
    }
    results = []

    try:
        if not data_path.is_file():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        X, y, _ = load_data(
            data_path, "binary_label", ["attack_cat"],
            ["benign", "normal"],
            ["attack", "dos", "ddos", "reconnaissance", "exploits",
             "fuzzers", "analysis", "backdoor", "shellcode", "worms", "generic"],
        )

        split_file = artifacts / "splits" / "test_indices.csv"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing saved test split: {split_file}")
        test_indices = pd.read_csv(split_file)["original_row_index"].to_numpy(dtype=np.int64)
        if len(np.unique(test_indices)) != len(test_indices):
            raise ValueError("Saved test partition contains duplicate row indices.")
        if len(test_indices) == 0 or test_indices.min() < 0 or test_indices.max() >= len(X):
            raise IndexError("Saved test partition is empty or outside reconstructed data.")
        if args.max_samples:
            if args.max_samples > len(test_indices):
                raise ValueError(
                    f"--max-samples={args.max_samples} exceeds test partition size {len(test_indices)}."
                )
            rng = np.random.default_rng(args.seed)
            selected_positions = np.sort(
                rng.choice(len(test_indices), size=args.max_samples, replace=False)
            )
            test_indices = test_indices[selected_positions]

        X_test_raw = X.iloc[test_indices]
        y_test = y.iloc[test_indices].to_numpy(dtype=np.int64)
        models = {}
        transformed = {}
        for model_name in MODEL_NAMES:
            model_dir = artifacts / model_name
            bundle_path = model_dir / "preprocessing_bundle.joblib"
            checkpoint_path = model_dir / "best_model.pt"
            if not bundle_path.is_file() or not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Missing preprocessing bundle or checkpoint for {model_name}: {model_dir}"
                )
            bundle = joblib.load(bundle_path)
            if list(bundle["input_columns"]) != list(X.columns):
                raise ValueError(f"{model_name}: bundle input columns do not match reconstructed data.")
            x_np = np.asarray(bundle["preprocessor"].transform(X_test_raw), dtype=np.float32)
            if x_np.shape[1] != len(bundle["feature_names"]):
                raise ValueError(f"{model_name}: transformed feature count mismatch.")
            model = CyberLensFFNN(x_np.shape[1], 128, 64).to(device)
            model.load_state_dict(load_state_dict_compat(checkpoint_path, device))
            model.eval()
            mask = make_numeric_mask(bundle["feature_names"], device)
            models[model_name] = (model, mask)
            transformed[model_name] = x_np

        if not np.array_equal(transformed["baseline"], transformed["adv_nn"]):
            raise ValueError("Saved preprocessing bundles produce different test samples.")
        if not torch.equal(models["baseline"][1], models["adv_nn"][1]):
            raise ValueError("Baseline and ADV_NN feature perturbation masks differ.")
        report["test_partition_rows_available"] = int(len(test_indices))
        report["test_rows_evaluated"] = int(len(test_indices))
        report["test_class_counts"] = {
            str(k): int(v) for k, v in pd.Series(y_test).value_counts().sort_index().items()
        }
        report["preprocessing_outputs_identical"] = True
        report["model_input_features"] = int(transformed["baseline"].shape[1])
        log_lines.append(f"test_rows_evaluated={len(test_indices)}")
        log_lines.append("preprocessing_outputs_identical=true")

        configurations = build_configurations()
        for cfg_index, config in enumerate(configurations, start=1):
            config_seed = seed_for_config(args.seed, config)
            step_size = config["epsilon"] * config["step_factor"]
            config_label = (
                f"epsilon={config['epsilon']};steps={config['steps']};"
                f"step_size={step_size};experiments={','.join(config['experiments'])}"
            )
            log_lines.append(f"START config {cfg_index}/{len(configurations)} {config_label}")
            write_outputs(output_dir, results, report, log_lines)
            try:
                for model_name in MODEL_NAMES:
                    model, mask = models[model_name]
                    x_np = transformed[model_name]
                    batch_results = []
                    for start in range(0, len(x_np), args.batch_size):
                        stop = min(start + args.batch_size, len(x_np))
                        xb = torch.as_tensor(x_np[start:stop], dtype=torch.float32, device=device)
                        yb = torch.as_tensor(y_test[start:stop], dtype=torch.long, device=device)
                        batch_seed = config_seed + (start // args.batch_size) * 1_000_003
                        values = evaluate_adversarial(
                            model, xb, yb, mask, config, batch_seed
                        )
                        batch_results.append(values)

                    y_np = y_test.astype(np.int64)
                    pred_np = np.concatenate([v["_predictions"] for v in batch_results])
                    probs_np = np.concatenate([v["_probabilities"] for v in batch_results])
                    all_losses = np.concatenate([v["_losses"] for v in batch_results])
                    all_clean_correct = np.concatenate([v["_clean_correct"] for v in batch_results])
                    all_adv_success = np.concatenate([v["_successes"] for v in batch_results])
                    tn, fp, fn, tp = confusion_matrix(y_np, pred_np, labels=[0, 1]).ravel()
                    initially_correct = int(np.count_nonzero(all_clean_correct))
                    successes = int(np.count_nonzero(all_adv_success))
                    row = {
                        "model": model_name,
                        "experiments": ";".join(config["experiments"]),
                        "epsilon": config["epsilon"],
                        "pgd_iterations": config["steps"],
                        "step_size": step_size,
                        "step_size_over_epsilon": config["step_factor"],
                        "random_restarts": RESTARTS,
                        "config_seed": config_seed,
                        "samples": int(len(y_np)),
                        "accuracy": float(accuracy_score(y_np, pred_np)),
                        "precision_attack": float(precision_score(y_np, pred_np, zero_division=0)),
                        "attack_recall": float(recall_score(y_np, pred_np, zero_division=0)),
                        "macro_f1": float(f1_score(y_np, pred_np, average="macro", zero_division=0)),
                        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
                        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
                        "roc_auc": float(roc_auc_score(y_np, probs_np)),
                        "adversarial_cross_entropy": float(np.mean(all_losses)),
                        "attack_success_rate_initially_correct": (
                            successes / initially_correct if initially_correct else 0.0
                        ),
                        "initially_correct_count": initially_correct,
                        "successful_attacks_from_initially_correct": successes,
                        "permitted_epsilon": float(config["epsilon"]),
                        "max_abs_perturbation": max(v["max_abs_perturbation"] for v in batch_results),
                        "perturbation_bound_tolerance": max(
                            v["perturbation_bound_tolerance"] for v in batch_results
                        ),
                        "mean_abs_perturbation": (
                            sum(v["_delta_sum"] for v in batch_results)
                            / sum(v["_delta_numel"] for v in batch_results)
                        ),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                        "finite_losses_and_gradients": True,
                        "gradient_steps_checked": int(
                            config["steps"] * RESTARTS * len(batch_results)
                        ),
                    }
                    if any(not v["finite_final_losses"] for v in batch_results):
                        raise FloatingPointError("A batch reported non-finite final losses.")
                    results.append(row)

                report["results"] = results.copy()
                report["completed_unique_configurations"] = cfg_index
                log_lines.append(f"PASS config {cfg_index}/{len(configurations)} {config_label}")
                write_outputs(output_dir, results, report, log_lines)
            except Exception as exc:
                failure = {
                    "configuration_index": cfg_index,
                    "configuration": config,
                    "config_seed": config_seed,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                report["status"] = "failed"
                report["results"] = results.copy()
                report["failures"].append(failure)
                log_lines.append(f"FAIL config {cfg_index}/{len(configurations)} {config_label}")
                log_lines.append(f"{type(exc).__name__}: {exc}")
                write_outputs(output_dir, results, report, log_lines)
                raise

        report["status"] = "completed"
        report["completed_unique_configurations"] = len(configurations)
        report["result_rows"] = len(results)
        log_lines.append("STATUS completed")
        write_outputs(output_dir, results, report, log_lines)
        print(f"PGD sensitivity validation complete: {output_dir}")
    except Exception:
        if report.get("status") != "failed":
            report["status"] = "failed_before_or_during_configuration"
            report["failures"].append({
                "error_type": "setup_or_runtime_error",
                "traceback": traceback.format_exc(),
            })
            log_lines.append("STATUS failed_before_or_during_configuration")
            log_lines.append(traceback.format_exc())
            write_outputs(output_dir, results, report, log_lines)
        raise


if __name__ == "__main__":
    main()
