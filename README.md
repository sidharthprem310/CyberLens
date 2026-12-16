# CyberLens HPC Training Package

This package contains a starter training pipeline for CyberLens binary intrusion
detection using a Feedforward Neural Network baseline and an adversarially
trained ADV_NN model.

## Contents

- `src/train_adv_nn.py`: data audit, preprocessing, FFNN and ADV_NN training,
  plus clean/FGSM/PGD evaluation.
- `configs/train_config.json`: example experiment settings.
- `scripts/submit_training.sh`: example SLURM submission script.
- `requirements.txt`: Python dependencies.
- `data/raw/`: place your labelled CSV dataset here.

## Important dataset checks

1. Do not automatically concatenate the augmented dataset and `CICFlowMeter.csv`.
2. Verify that every training record has a trustworthy label.
3. Confirm the target column and exact benign/attack label values.
4. Review identifier, timestamp, duplicate, and potential leakage columns.
5. Confirm feature compatibility before combining data sources.
6. The script rejects labels not included in the explicit label lists.

The default label lists are examples. Update them to match the dataset
documentation exactly.

## Environment setup

```bash
python3 -m venv cyberlens_env
source cyberlens_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch build compatible with your HPC CUDA environment if needed.
Check your institution's module and software instructions.

## Inspect CSV headers first

```bash
python - <<'PY'
import pandas as pd
for path in [
    "data/raw/CIC_UNSW_NB15.csv",
    "data/raw/CICFlowMeter.csv"
]:
    try:
        df = pd.read_csv(path, nrows=5)
        print("\\n", path)
        print(df.columns.tolist())
        print(df.head())
    except FileNotFoundError:
        print("Not found:", path)
PY
```

## Run interactively

Adjust the dataset path, target column and labels:

```bash
python src/train_adv_nn.py \
  --data data/raw/CIC_UNSW_NB15.csv \
  --target label \
  --benign-labels benign normal \
  --attack-labels attack dos ddos reconnaissance exploits fuzzers analysis backdoor shellcode worms generic \
  --epochs 50 \
  --batch-size 1024 \
  --seed 42 \
  --eval-epsilons 0.025 0.05 0.10
```

If your dataset uses numeric labels 0 and 1, the script accepts them directly.

## SLURM

Edit `scripts/submit_training.sh` to match your HPC partition, GPU request,
memory, time limit, and environment module requirements.

```bash
sbatch scripts/submit_training.sh
squeue -u "$USER"
tail -f logs/cyberlens_JOBID.out
```

## Outputs

The script writes:

- `artifacts/dataset_audit.json`
- `artifacts/splits/`
- `artifacts/baseline/`
- `artifacts/adv_nn/`
- `artifacts/evaluation_results.json`

The saved preprocessing bundle and model checkpoint are intended for later
inference integration. Keep them together and version them as one model release.

## Research and implementation caveats

- The default split is stratified random splitting. If records share capture,
  session, host, or time context, use an appropriate grouped or time-based split
  to avoid leakage.
- PGD perturbs transformed numeric features and freezes one-hot categorical
  features. This is a baseline constraint, not a full network-flow semantic
  constraint system. Validate feature bounds, integer fields and dependencies.
- Epsilon is measured in standardized feature space. Report that convention.
- Gradient alignment uses higher-order gradients and can be GPU-memory intensive.
  Reduce batch size if necessary; do not silently remove loss terms.
- Evaluate several attack budgets and repeat final experiments across multiple
  seeds before reporting research conclusions.
- This starter implements the FFNN/ADV_NN path. RFE, tree ensembles, SHAP and
  LIME should be added as separately evaluated modules if required by the final
  experimental design.
- Do not treat CICFlowMeter.csv as labelled training data unless its labels are
  independently verified and aligned with the feature rows.

## Reproducibility

Record the dataset checksum, package versions, split strategy, random seed,
feature schema and all training hyperparameters with each experiment.
