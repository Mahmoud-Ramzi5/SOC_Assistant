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

## Calibrator staleness

The isotonic calibrator at `models/calibrator_isotonic.joblib` was not applied. It was fit on the pre-fine-tuned v7 model's out-of-fold CIC scores. Fine-tuning changes the warm-start model's probability scale, so the old calibrator would map stale raw scores to stale calibrated values and produce misleading ECE and Brier metrics. Calibrator re-fitting is deferred to a follow-on if the warm-start model is retained.

## Verdict

**Fine-tuning succeeds.** The warm-start model achieves cross-dataset AUC 0.8932, exceeding the 0.65 success threshold from the baseline 0.6176. It lifts all 9 of 9 attack families by at least 0.02 AUC and retains in-domain production F1 0.8915, above the 0.88 gate. The existing seven-feature representation is adaptable via warm-start fine-tuning. Domain-adversarial training is deferred pending further improvement or calibration of the adapted model.

## Fresh-on-UNSW comparison

The fresh-on-UNSW model achieves higher cross-dataset AUC than warm-start (0.9507 versus 0.8932; +0.0575), indicating that the UNSW sample contains enough signal to learn a substantially stronger UNSW ranking from scratch. However, it catastrophically fails in-domain: AUC 0.4623 and production F1 0.0016 versus warm-start AUC 0.9983 and production F1 0.8915. The warm-start CIC prior therefore transfers useful structure and preserves deployment-relevant CIC behavior, even though the fresh model is stronger on the cross-dataset ranking alone. This is evidence for retaining the warm-start approach rather than replacing it with UNSW-only training.

## Recommended next step

**Success gate:** re-fit the isotonic calibrator on out-of-fold scores from the retained warm-start fine-tuned model, then run a shadow-mode v3 evaluation before shipment. Domain-adversarial training is deferred; it becomes relevant only if calibration and shadow-mode validation fail to preserve the warm model's cross-dataset gain.
