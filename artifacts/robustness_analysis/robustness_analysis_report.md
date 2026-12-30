# CyberLens adversarial robustness analysis

## Executive finding

ADV_NN is substantially stronger than the baseline under the tested standardized-feature attacks, with the clearest advantage at epsilon = 0.05 and epsilon = 0.10. At epsilon = 0.10, its 40-step/10-restart PGD accuracy is 97.03% versus 52.80% for baseline (+44.22 percentage points); attack recall is 99.69% versus 27.04% (+72.65 pp). This is meaningful empirical evidence for this threat model, but not enough for an unqualified adversarial-robustness claim. The attack is white-box CE PGD, perturbs all 76 numeric standardized features independently, and the exceptionally small ADV_NN degradation plus nearly invariant predicted labels calls for independent attack validation.

## Scope and data provenance

The existing validation report states CUDA on an NVIDIA GeForce RTX 3090; ADV_NN metadata records PyTorch 2.11.0+cu128 and CUDA 12.8. The validation ran on the full 45,926-row test partition from 306,173 deduplicated rows. The saved partition sizes are train 214,321, validation 45,926, test 45,926, with zero recorded pairwise index overlap. Both models use a 76 -> 128 -> 64 -> 2 FFNN and saved preprocessing bundles. ADV_NN metadata records seed 42, batch size 1,024, requested 50 epochs, epsilon_max=0.10, 10-epoch linear curriculum, 10-step training PGD, and best checkpoint selection by clean validation CE.

Perturbations are bounded in L-infinity in standardized numeric transformed-feature space. All 76 model inputs are numeric, so the report's numeric mask fraction is 1.0. One-hot exclusion is therefore irrelevant for this saved model. Step size is epsilon/4; validation uses FGSM, 40-step random-start PGD, and 10 random restarts retaining each sample's largest CE candidate. The report only names the perturbation space; there is no clipping to feasible raw flow values or protocol constraints.

## Clean and attacked metrics

The complete consolidated metrics, confusion counts, and ADV_NN-minus-baseline percentage-point deltas are in `model_comparison.csv`. Values below are accuracy / attack recall / macro-F1 / ROC-AUC; FPR and FNR are noted where useful.

| epsilon | Attack | Baseline Acc / Recall / Macro-F1 / AUC | ADV_NN Acc / Recall / Macro-F1 / AUC | Delta accuracy / recall |
|---:|---|---|---|---|
| 0 | clean | 97.38% / 98.68% / 96.71% / 99.25% | 97.11% / 99.83% / 96.41% / 99.02% | -0.26 pp / +1.15 pp |
| 0.025 | fgsm | 87.87% / 67.45% / 83.35% / 95.83% | 97.11% / 99.82% / 96.41% / 98.51% | +9.24 pp / +32.37 pp |
| 0.025 | pgd | 87.57% / 66.42% / 82.88% / 95.64% | 97.11% / 99.82% / 96.41% / 98.51% | +9.54 pp / +33.40 pp |
| 0.025 | pgd_multi | 87.56% / 66.37% / 82.86% / 95.63% | 97.11% / 99.82% / 96.41% / 98.51% | +9.55 pp / +33.45 pp |
| 0.05 | fgsm | 82.13% / 58.55% / 75.82% / 85.72% | 97.10% / 99.81% / 96.39% / 98.46% | +14.97 pp / +41.26 pp |
| 0.05 | pgd | 79.34% / 49.46% / 71.22% / 83.28% | 97.10% / 99.81% / 96.39% / 98.45% | +17.76 pp / +50.35 pp |
| 0.05 | pgd_multi | 79.12% / 48.71% / 70.84% / 83.14% | 97.10% / 99.81% / 96.39% / 98.45% | +17.97 pp / +51.10 pp |
| 0.1 | fgsm | 55.85% / 35.76% / 48.90% / 50.01% | 97.04% / 99.74% / 96.33% / 98.39% | +41.19 pp / +63.98 pp |
| 0.1 | pgd | 52.80% / 27.04% / 44.60% / 37.63% | 97.03% / 99.69% / 96.30% / 98.31% | +44.23 pp / +72.65 pp |
| 0.1 | pgd_multi | 52.67% / 26.62% / 44.41% / 37.04% | 97.02% / 99.68% / 96.30% / 98.28% | +44.35 pp / +73.06 pp |

At epsilon = 0.025, ADV_NN PGD accuracy is 97.11% versus 87.57% (+9.54 pp); attack recall is 99.82% versus 66.42% (+33.40 pp). At epsilon = 0.05, PGD accuracy is 97.10% versus 79.34% (+17.76 pp), attack recall 99.81% versus 49.46% (+50.35 pp). At epsilon = 0.10, the differences widen as above. The baseline degrades sharply with epsilon; ADV_NN changes little. Under PGD, from clean to epsilon = 0.10, baseline accuracy falls 44.58 pp and recall falls 71.64 pp; ADV_NN accuracy falls 0.09 pp and recall falls 0.14 pp.

Clean comparison: baseline accuracy 97.38%, attack recall 98.68%, macro-F1 96.71%, AUC 99.25%, FPR 3.09%, FNR 1.32%. ADV_NN has accuracy 97.11%, attack recall 99.83%, macro-F1 96.41%, AUC 99.02%, FPR 3.87%, FNR 0.17%. Thus ADV_NN trades about 0.26 pp accuracy, 0.30 pp macro-F1 and 0.24 pp AUC for +1.15 pp attack recall and 1.16 pp lower FNR, with FPR +0.77 pp.

## Report and CSV consistency

The robustness CSV has nine rows per model (three attacks at three epsilon values). Its attacked metric values agree with the corresponding report entries at the displayed precision. Confusion counts sum to 45,926 each; report clean counts also sum to 45,926. FPR=FP/(TN+FP) and FNR=FN/(FN+TP) are consistent with the counts. The separate `evaluation_results.json` clean entries agree with the validation report clean values. Its earlier PGD metrics differ slightly from the later 40-step run as expected; that file does not establish a contradiction. Clean rows are absent from the robustness CSV, so they are sourced from the JSON report in the new consolidated file.

Important reporting limitation: report diagnostics contain per-batch loss traces and restart mean CE, not per-example gradients, per-example restart diversity, or independent attack results. Near-equality in the CSV is at the class-decision level for ADV_NN at epsilon <= 0.05 and almost so at epsilon = 0.10; AUC differs, indicating the probability rankings are not literally identical.

## Gradient and attack implementation assessment

**Evidence against a dead or disconnected gradient:** the validation implementation differentiates cross-entropy with respect to inputs using `torch.autograd.grad`, uses true labels for an untargeted CE objective, calls `model.eval()`, and updates in the positive loss-gradient sign direction. Both model gradient diagnostics are nonzero. At epsilon = 0.10, ADV_NN masked clean gradient L2 is 0.00165 and adversarial gradient L2 is 0.01216; clean-to-adversarial cosine is 0.954. Baseline values are 0.395 and 1.141, cosine 0.249. ADV_NN PGD CE rises across all 45 batches: mean first recorded CE about 0.0859 and last about 0.0904 at epsilon = 0.10. Across epsilon = 0.025/0.05/0.10, average first-to-last batch-trace CE rises from about 0.0858/0.0858/0.0859 to about 0.0867/0.0877/0.0904.

**Perturbation and projection:** random starts are sampled uniformly in [-epsilon, epsilon] and masked; each step applies sign-gradient then projects elementwise into [x - epsilon*mask,x + epsilon*mask]. The diagnostics show max absolute changes at epsilon within about 6e-6 (float rounding), and zero changes outside the mask. Mean absolute changes are substantial (e.g. about 0.089 at epsilon = 0.10), so the budget is being used. Projection is mathematically correct for an L-infinity box around the original transformed sample. It does not enforce physical or semantic feasibility.

**Restarts and loss progression:** ten restarts are generated and per-sample maximum-CE candidates are retained. Reported mean restart losses vary by restart, which supports stochastic sample variation in aggregate, but means alone cannot prove per-example diversity. ADV_NN CE rises modestly while decisions stay exceptionally stable. This can be genuine margin/robustness, an attack-objective/model interaction, or a weakness in the evaluated attack; present evidence does not distinguish these fully.

**Gradient masking assessment:** no confirmed masking. Nonzero gradients, finite CE response, and PGD loss increase argue against a simple zero-gradient or broken-autograd failure. However, the small response and highly stable predictions remain a warning signal. Missing checks include an independent implementation (e.g. AutoAttack adapted carefully to the threat model), transfer attacks, per-example restart/prediction diversity, stronger step-size/iteration sweeps, and targeted/alternative losses. AUC at epsilon = 0.10 drops from clean 0.9902 to 0.9831 for PGD, so probability scores shift even when labels barely do.

## Training objective and alignment term

ADV_NN uses clean CE + adversarial CE + lambda_align * mean((grad_clean - grad_adv)^2) + lambda_smooth * mean((feature_clean - feature_adv)^2), with both lambda values 0.01. The 28 recorded epochs show gradient_alignment from roughly 2.6e-11 to 2.6e-10, while feature_smoothing rises to roughly 0.016 to 0.017. Since the gradient-alignment term is multiplied by 0.01, its direct scalar contribution is around 1e-13 to 1e-12, negligible beside total loss about 0.17. Based on logged values, gradient alignment did not materially affect the objective; feature smoothing and clean/adversarial CE dominate. This is not evidence that the term has no gradient effect on parameters, but its recorded loss contribution is tiny.

## Split, duplicates, and label conflicts

The audit reports 447,915 source rows and 141,742 full-row duplicates removed before splitting, leaving 306,173 rows. This prevents identical full rows from being placed across partitions by the saved split process. Saved indices are disjoint. The robustness split audit reports 156 exact feature-vector groups with conflicting binary labels; 73 groups cross partition boundaries, involving 177 rows. The separate conflict CSV contains 354 candidate records and feature columns plus binary label, but no partition annotation; it is a diagnostic extract, not proof by itself of split membership.

This is a confirmed data-quality concern: the same predictor vector can have different binary labels, and some such groups span train/validation/test. Cross-split conflicts can make some test examples irreducibly ambiguous and distort performance in either direction. The split is index-disjoint but not fully conflict-group-disjoint; consequently the current results are valid for this existing benchmark split, with a qualification, but not clean evidence of generalization to independent flows. In future work, group exact predictor vectors (and, if available, capture/source/session identifiers) before splitting; report conflict groups and label policy; do not silently delete or relabel them.

## Method limits and next experiments

These are model-space attacks in standardized feature space. Independent perturbation of every feature may create impossible combinations (e.g. packet counts, rates, durations, flags, and derived statistics cease to agree). Conversely, the L-infinity radius may not reflect a realizable attacker's control over flow measurements. Results should be called robustness to the specified feature-space stress test, not physical network-flow robustness.

Minimum additional evidence before a strong claim: (1) rerun a fresh independent white-box attack implementation with carefully matched normalization, labels, masks, and norm; (2) sweep PGD step sizes and longer iteration counts, retain per-example worst loss across restarts, and report loss and prediction diversity; (3) test transfer attacks from independently trained/surrogate models and at least one alternative loss/targeted objective; (4) check raw-space feasibility and domain constraints or clearly bound the claim to model-space; (5) resolve/report conflict-group-aware split sensitivity. Preserve current checkpoints. These are validation experiments, not retraining.

## Explicit answers

1. **Is ADV_NN demonstrably better under tested attacks?** Yes, by large margins in accuracy, attack recall, macro-F1 and AUC at all tested budgets, especially epsilon <= 0.05. This statement is limited to the current attack implementation and feature-space threat model.
2. **Enough to claim adversarial robustness?** Enough to claim substantially better performance under the reported tests; insufficient for a strong/general robustness claim.
3. **Evidence of gradient masking?** No confirmed evidence. Stable class decisions are suspicious enough to require independent checks; current gradients and loss traces show attack activity.
4. **Are results trustworthy?** Internally coherent and reproducible from report/CSV metrics; confidence is qualified by cross-split conflicting labels, lack of independent attacks, and model-space feasibility limits.
5. **Is retraining necessary?** Not now. Complete static/independent validation first. If the objective truly includes gradient alignment, revisit it in a future controlled training study because the logged scalar term is negligible.
6. **Retain checkpoints?** Yes. They are useful for controlled follow-up and the current evidence favors ADV_NN; do not replace them based on this analysis alone.
7. **Before SHAP stability?** First perform attack-independent checks and resolve how conflict groups are handled for evaluation. Then freeze model/preprocessing versions and evaluate SHAP stability on a documented clean/adversarial cohort; do not describe explanation stability as robustness proof.
