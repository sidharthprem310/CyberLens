# Robustness analysis log

## Files inspected
- User-provided task text at the attached pasted-text path.
- `artifacts/robustness_validation_v2/robustness_report.json`
- `artifacts/robustness_validation_v2/robustness_metrics.csv`
- `artifacts/evaluation_results.json`
- `artifacts/adv_nn/model_metadata.json`
- `artifacts/adv_nn/history.json`
- `artifacts/dataset_audit.json`
- `artifacts/conflicting_feature_records.csv`
- `src/train_adv_nn.py`
- `src/validate_robustness.py`
- Checkpoint and preprocessing artifact names under `artifacts/baseline/` and `artifacts/adv_nn/` (weights were not modified).

## Commands and analysis performed
- Read the attached request and the listed project artifacts.
- Parsed report/CSV and checked each model/epsilon/attack metric pair, confusion totals, and FPR/FNR formulas.
- Summarized per-batch PGD loss trace start/end values, restart mean CE summaries, perturbation maxima and ADV_NN gradient diagnostics.
- Read training data split, preprocessing, model, PGD/FGSM, restart, ADV_NN objective and checkpoint selection code.
- Compared audit counts, split sizes, conflict group counts and history values.
- Wrote only the four requested outputs in `artifacts/robustness_analysis/`.

## Code locations examined
- `src/validate_robustness.py`: attack_pgd, attack_multi, gradient_diagnostics, split_conflict_audit, evaluation/report assembly.
- `src/train_adv_nn.py`: `make_numeric_mask`, `project_perturbation`, `pgd_attack`, `pgd_attack_restarts`, `fgsm_attack`, `train_adv_nn`, preprocessing and model definitions.

## Limitations
- No additional model evaluation was executed; conclusions use existing report evidence and static code inspection as requested.
- Per-example logits, gradients, restart diversity, and raw-flow realizability are not present in the reports.
- `conflicting_feature_records.csv` has no split column; cross-split counts come from the validation report?s recomputation using saved split indices.
- The baseline history file was present but not needed to assess the requested robustness claims; ADV_NN history and metadata were read directly.
