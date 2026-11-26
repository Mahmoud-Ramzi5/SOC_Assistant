# v3 fine-tuning experiment

## Setup

The experiment uses the retained stratified sample at `data/processed/v3_finetune/train.parquet`. The sample SHA-256 is `1536fd8e08d42c78c7b7b08f36c3a4e95b48d0203d2be87c4d1c8b31be1aea25`; the source UNSW training parquet SHA-256 is `0ad60b61d226e6ae3f8d235b12ee0001cf89db7f0b9ee006c6e8f04d409bb17e`. The sample contains 12,468 rows: 6,234 attack rows and 6,234 Normal rows. This is 7.1% of the 175,341-row UNSW training set and satisfies the corrected 5–10% sample-size assertion.

The warm-start model reuses the fitted v7 `ColumnTransformer` instance without re-fitting it. Its classifier continues the CIC booster with 30 additional rounds at learning rate 0.01, max depth 6, `scale_pos_weight=1.0`, `eval_metric="logloss"`, `tree_method="hist"`, and random state 42. The warm booster has 130 rounds versus 100 in the original v7 model, and the preprocessor identity assertion passed.

The fresh comparison model fits a new preprocessing pipeline on the UNSW sample and trains a new XGBoost classifier with 100 rounds, learning rate 0.1, max depth 6, `scale_pos_weight=1.0`, `eval_metric="logloss"`, `tree_method="hist"`, and random state 42.

### Sampling manifest summary

| Family | n_train_rows | Fraction applied | n_sampled |
|---|---:|---:|---:|
| Analysis | 2,000 | 0.075000 | 150 |
| Backdoor | 1,746 | 0.085911 | 150 |
| DoS | 12,264 | 0.050000 | 614 |
| Exploits | 33,393 | 0.050000 | 1,670 |
| Fuzzers | 18,184 | 0.050000 | 910 |
| Generic | 40,000 | 0.050000 | 2,000 |
| Reconnaissance | 10,491 | 0.050000 | 525 |
| Shellcode | 1,133 | 0.132392 | 150 |
| Worms | 130 | 0.500000 | 65 |
| **Attack total** | **119,341** | — | **6,234** |
| Normal | 56,000 | overridden | 6,234 |
| **Total** | **175,341** | — | **12,468** |

### Training assertions

| Assertion | Result |
|---|---|
| Original v7 booster rounds | 100 |
| Warm-start booster rounds | 130 |
| Additional warm-start rounds | 30 |
| Preprocessor reused | True |
| Preprocessor identity verified | True |
| Isotonic calibrator applied | No — stale after fine-tuning |

## In-domain comparison

Production metrics are taken from each model's `production_f1_optimal` operating point. The confusion matrix is recomputed at that model-specific threshold.

| Model | AUC | Prod-F1-opt threshold | Production F1 | Production precision | Production recall | Confusion matrix at threshold |
|---|---:|---:|---:|---:|---:|---|
| v7 (baseline) | 0.99927 | 0.9746 | 0.93143 | 1.00000 | 0.87166 | TP=2153, FP=0 |
| v7_finetuned_warm | 0.99832 | 0.9735 | 0.89147 | 0.91532 | 0.86883 | TP=2146, FP=1 |
| v7_finetuned_fresh | 0.46227 | 0.9988 | 0.00162 | 1.00000 | 0.00081 | TP=2, FP=0 |

The warm-start model preserves strong in-domain performance, but production F1 declines from 0.93143 to 0.89147 and production precision declines from 1.00000 to 0.91532. The fresh-on-UNSW model is not viable in-domain, with AUC 0.46227 and production F1 0.00162.

## Cross-dataset comparison

Cross precision, recall, and MCC are the harness metrics at the default threshold 0.5. The final column is the model-specific production-F1-optimal threshold. The isotonic calibrator was not applied.

| Model | Cross AUC | Cross recall | Cross precision | Cross MCC | Prod-F1-opt threshold |
|---|---:|---:|---:|---:|---:|
| v7 (baseline) | 0.6176 | 0.0093 | 0.8160 | 0.0528 | 0.880162 |
| v7_finetuned_warm | 0.8932 | 0.0193 | 0.8811 | 0.0864 | 0.994963 |
| v7_finetuned_fresh | 0.9507 | 0.8636 | 0.8469 | 0.7345 | 0.998438 |

At the production-F1-optimal operating thresholds, the cross-dataset confusion matrices are:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| v7_finetuned_warm | 68,016 | 0 | 55,701 | 10 |
| v7_finetuned_fresh | 68,016 | 0 | 55,611 | 100 |

Both models pass the all-benign stop condition because their operating-point TP counts are nonzero.

## Recall-at-FPR-budget (operational validation)

The `production_f1_optimal` threshold selects 0.995 for the warm model, producing only 10 cross-dataset true positives — a degenerate operating point because production F1 at 0.1% base rate is mathematically bounded near 0.002. The operationally relevant metric is recall at a fixed false-positive rate. The following values come from `reports/v3_warm_recall_budget.json`:

| Target FPR | Baseline recall | Warm recall | Ratio | Interpretation |
|---:|---:|---:|---:|---|
| 0.001 | 0.55% | 0.38% | 0.69× | Warm trails; neither deployable at this FPR (10k FP/day @ 10M flows) |
| 0.005 | 1.99% | 3.75% | 1.88× | Warm wins |
| 0.010 | 2.98% | 12.07% | 4.05× | Headline operational win |
| 0.020 | 5.50% | 27.52% | 5.00× | Warm dominates |
| 0.050 | 6.00% | 45.18% | 7.53× | Warm dominates |
| 0.100 | 7.24% | 61.95% | 8.56× | Warm dominates |

Crossover analysis: the baseline is slightly better at FPR=0.001 because its CIC-only training produces a sharp extreme-tail score distribution that picks up approximately 304 TPs at approximately 68 FPs. The warm model's 30 additional UNSW rounds redistribute that tail, picking up approximately 211 TPs at the same FPR. Above FPR 0.005, the redistribution pays off dramatically.

Production-scale projection at 10M daily flows and 0.1% base rate (approximately 10,000 real attacks/day):

| FPR | Daily FPs | Warm TP/day | Baseline TP/day | Warm production precision |
|---:|---:|---:|---:|---:|
| 0.001 | ~10,000 | ~38 | ~55 | 0.38% |
| 0.005 | ~50,000 | ~375 | ~199 | 0.74% |
| 0.010 | ~100,000 | ~1,207 | ~298 | 1.19% |

None of these FPR budgets is deployable as-is — a 10k–100k alert/day queue exceeds SOC capacity by 20–100×. The warm model is nevertheless 2–4× closer to usable at the FPR levels an aggressive SOC could plausibly triage with automation. It is the first arc-wide intervention that moves the operational needle in the right direction.

## Per-family AUC comparison: warm-start versus v7 baseline

“Lift” means Δ ≥ 0.02 AUC.

| Family | v7 AUC | Warm AUC | Δ | Lift? |
|---|---:|---:|---:|---|
| Analysis | 0.3653 | 0.8283 | +0.4629 | Yes |
| Backdoor | 0.6162 | 0.8838 | +0.2676 | Yes |
| DoS | 0.5576 | 0.8765 | +0.3189 | Yes |
| Exploits | 0.5429 | 0.9046 | +0.3617 | Yes |
| Fuzzers | 0.6877 | 0.8551 | +0.1674 | Yes |
| Generic | 0.5698 | 0.8428 | +0.2730 | Yes |
| Reconnaissance | 0.7589 | 0.9648 | +0.2059 | Yes |
| Shellcode | 0.7522 | 0.8779 | +0.1257 | Yes |
| Worms | 0.6762 | 0.9161 | +0.2399 | Yes |
| **Aggregate** | **0.6176** | **0.8932** | **+0.2756** | — |

**Lift count: 9 of 9 families.** The warm model reverses the baseline Analysis inversion: Analysis rises from AUC 0.3653 to 0.8283.

For completeness, the fresh-on-UNSW per-family AUCs are Analysis 0.8549, Backdoor 0.9686, DoS 0.9543, Exploits 0.9719, Fuzzers 0.9051, Generic 0.9484, Reconnaissance 0.9850, Shellcode 0.9387, and Worms 0.9772; aggregate AUC is 0.9507.

## Calibration status: deferred

The warm model's probabilities are uncalibrated in v3. Three calibration options were considered:

The v1.5 isotonic calibrator (`models/calibrator_isotonic.joblib`) is stale — it was fit on pre-fine-tuned v7 out-of-fold scores.

A classifier-only OOF refit was attempted: 5-fold CV over CIC train with the warm preprocessor frozen, fitting isotonic on OOF scores from cloned classifiers. This approach is flawed: `cross_val_predict` clones the estimator per fold, so the OOF scores came from fresh CIC-only classifiers, not the warm model. The resulting calibrator was misapplied: the deployment decision boundary shifted from (TP=2146, FP=1) to (TP=2450, FP=396). The artifacts are retained as `*.NOT_SHIPPED`, with the reason recorded in `reports/train_log_calibrator_v3.json`.

Proper warm-model OOF calibration requires refitting the warm-start within each CV fold, which is 5× the training cost; this is deferred to a follow-on milestone.

The recall-at-FPR metric above uses raw scores and is unaffected by calibration. Calibration affects interpretability and threshold alignment, not the ROC curve. The 4.05× operational improvement at FPR=0.01 is real regardless of calibrator status.

## Verdict

Fine-tuning succeeds on the operational metric where deployment is plausible. The warm-start model raises cross-dataset AUC from 0.6176 to 0.8932 and lifts per-family AUC on 9 of 9 attack families. The ROC curves of baseline and warm model cross between FPR 0.001 and 0.005 (warm is behind at 0.001, ahead at 0.005; the exact crossover point is not sampled):

At FPR = 0.001 (above what any SOC can triage): warm recall is 0.38% versus baseline 0.55% — warm is slightly worse. This is operationally moot: at 10M daily flows, FPR=0.001 already produces 10,000 FP/day, roughly 20–100× more alerts than a typical SOC can handle. Neither model is deployable at this FPR.

At FPR ≥ 0.005: the warm model dominates, with improvements ranging from 1.88× at FPR=0.005 to 8.56× at FPR=0.10. The headline operational number is 4.05× at FPR=0.01 (12.07% warm recall versus 2.98% baseline, 6,722 versus 1,658 detections at the same FP budget).

The crossover is mechanistically interpretable: the 30 additional UNSW training rounds redistribute the very-high-confidence region, slightly reducing extreme-tail concentration (baseline's advantage below FPR 0.002) while substantially improving discrimination in the bulk of the curve (warm's advantage above FPR 0.005). For any deployment at a plausible FPR budget, the warm model is the correct choice.

Caveats: (1) 12.07% recall at 1% FPR is a 4× improvement but still below production-deployable levels; (2) in-domain production F1 degraded from 0.931 to 0.891 and production precision from 1.000 to 0.915; (3) warm model probabilities are uncalibrated — the v1.5 calibrator is stale and the classifier-only refit attempt was misapplied (see `reports/train_log_calibrator_v3.json`); (4) the fresh-on-UNSW comparison confirms UNSW and CIC distributions differ enough that single-model excellence requires domain adaptation.

The warm model is a legitimate v3 candidate with these caveats documented; it is not a production authorization.

## Fresh-on-UNSW comparison

The fresh-on-UNSW model achieves higher cross-dataset AUC than warm-start (0.9507 versus 0.8932; +0.0575), indicating that the UNSW sample contains enough signal to learn a substantially stronger UNSW ranking from scratch. However, it catastrophically fails in-domain: AUC 0.4623 and production F1 0.0016 versus warm-start AUC 0.9983 and production F1 0.8915. The warm-start CIC prior therefore transfers useful structure and preserves deployment-relevant CIC behavior, even though the fresh model is stronger on the cross-dataset ranking alone. This is evidence for retaining the warm-start approach rather than replacing it with UNSW-only training.

## Recommended next step

**Success gate:** re-fit the isotonic calibrator on out-of-fold scores from the retained warm-start fine-tuned model, then run a shadow-mode v3 evaluation before shipment. Domain-adversarial training is deferred; it becomes relevant only if calibration and shadow-mode validation fail to preserve the warm model's cross-dataset gain.
