> **Status note (post-stop):** This document describes the state at the moment the post-calibration preservation assertion fired. After that stop, the calibration artifacts were renamed to `*.NOT_SHIPPED` and the v3 report (`reports/fine_tuning_v3.md`), baseline summary (`reports/baseline_summary.md`), and phase-transition document (`reports/path_c_phase_transition.md`) were updated with the corrected operational findings (4.05× recall at FPR=0.01; crossover between FPR 0.001 and 0.005). See those three files for the committed final state.

# v3 operational artifacts — contents overview

This document summarizes the purpose, internal contents, provenance, and important interpretation notes for the v3 operational-validation artifacts. The linked files remain the detailed or authoritative artifacts.

## Outcome at a glance

The warm-model recall-at-FPR diagnostic passed. Reconstruction of the cross-dataset evaluation set passed for all 123,727 rows, and the reconstructed threshold-0.5 confusion matched the existing warm cross-evaluation JSON.

At an achieved FPR of approximately 1%, the warm model detected 12.06584% of positives versus 2.97607% for the v7 baseline, a 4.05× recall improvement.

The calibrator refit completed successfully, but the required post-calibration operating-point preservation check failed. The isotonic mapping created high-confidence score ties and changed the in-domain operating confusion, so the workflow stopped before updating the v3 report, baseline findings, running the final pytest gate, or committing these changes.

## Artifact index

| Artifact | Format | Role |
|---|---|---|
| [Recall-at-FPR diagnostic source](../src/warm_recall_budget.py) | Python | Reconstructs cross data, verifies warm predictions, computes aggregate and per-family recall at FPR budgets. |
| [Recall-at-FPR results](v3_warm_recall_budget.json) | JSON | Authoritative numeric output for the recall-at-FPR diagnostic. |
| [Calibrator refit script](../src/refit_calibrator_v3.py) | Python | Fits isotonic and Platt calibrators from classifier-only OOF scores with the warm preprocessor frozen. |
| [Calibrator training log](train_log_calibrator_v3.json) | JSON | Records data/model hashes, CV settings, row counts, calibrator paths, and library versions. |
| [Isotonic calibrator](../models/calibrator_isotonic_v3.joblib.NOT_SHIPPED) | Joblib binary | Authoritative fitted `sklearn.isotonic.IsotonicRegression` object. |
| [Platt calibrator](../models/calibrator_platt_v3.joblib.NOT_SHIPPED) | Joblib binary | Authoritative fitted one-feature `sklearn.linear_model.LogisticRegression` object. |
| [Isotonic calibrator readable export](calibrator_isotonic_v3_readable.md) | Markdown | Full 42-knot isotonic mapping and estimator attributes for analysis. |
| [Platt calibrator readable export](calibrator_platt_v3_readable.md) | Markdown | Full logistic parameters and exact calibration equation for analysis. |
| [Isotonic in-domain evaluation](v3_warm_isotonic_v3_indomain.json) | JSON | Warm-model in-domain evaluation after isotonic calibration. |
| [Isotonic cross-dataset evaluation](v3_warm_isotonic_v3_cross.json) | JSON | Warm-model cross-dataset evaluation after isotonic calibration. |

## Recall-at-FPR diagnostic

### Source: `src/warm_recall_budget.py`

The script reconstructs the v3 cross-dataset rows using the same feature and preprocessing path as the v3 evaluation scripts. It verifies row-by-row reconstruction and checks that the warm model’s threshold-0.5 confusion agrees with the existing committed cross-evaluation result.

It then computes:

- Warm and v7 baseline aggregate recall at target FPR budgets `0.001`, `0.005`, `0.01`, `0.02`, `0.05`, and `0.10`.
- Achieved FPR, recall, TP, FP, and production-base-rate precision for each budget.
- Warm per-attack-family recall at the approximately 1% FPR operating point.
- Apples-to-apples v7 baseline family results using the same cross-dataset rows and FPR-selection method.

### Results: `reports/v3_warm_recall_budget.json`

The results file contains the reconstruction checks, threshold-0.5 confusion, aggregate warm table, aggregate baseline table, and per-family comparison. The principal operational result is:

| Model | Achieved FPR near 1% | Recall | TP | FP |
|---|---:|---:|---:|---:|
| Warm v3 | 0.00999765 | 0.12065840 | 6,722 | 680 |
| v7 baseline | 0.01080628 | 0.02976073 | 1,658 | 735 |

The warm model’s recall is approximately 4.05× the baseline at this operating budget.

## Calibrator refit

### Source: `src/refit_calibrator_v3.py`

The script uses the frozen warm preprocessor to transform the training data, then performs classifier-only `cross_val_predict` using 5-fold `StratifiedKFold` with `shuffle=True` and `random_state=42`. It fits two calibrators to the resulting OOF warm-classifier scores:

1. Isotonic regression, saved as `models/calibrator_isotonic_v3.joblib.NOT_SHIPPED`.
2. Platt scaling using one-feature logistic regression, saved as `models/calibrator_platt_v3.joblib.NOT_SHIPPED`.

The warm classifier itself was not retrained or modified.

### Training log: `reports/train_log_calibrator_v3.json`

Important provenance recorded in the log:

- Warm model: `soc_model_xgb_v7_finetuned_warm.joblib`.
- Warm model SHA-256: `baa831a0fc821fcb97ad2151546cb58206d36eee45e40f4f4fc39bf9088aa403`.
- OOF rows: `59,589`.
- Positive / negative counts: `9,880` / `49,709`.
- OOF SHA-256: `3729eb9a06e23af18d7d5bf95d7ac08961eec9154fdd3aeea71412252a90e404`.
- Preprocessor: frozen.
- Cross-validation: 5-fold stratified, shuffled, seed 42.
- Recorded versions: Python 3.12.3, scikit-learn 1.6.1, NumPy 2.5.5, pandas 3.1.1, joblib 1.6.0, and XGBoost 3.4.1.

## Isotonic calibrator

### Binary artifact: `models/calibrator_isotonic_v3.joblib.NOT_SHIPPED`

The authoritative object is an `sklearn.isotonic.IsotonicRegression` estimator. Its key learned state is:

- Increasing mapping: `True`.
- Out-of-bounds behavior: `clip`.
- Number of learned knots: `42`.
- Input score range: approximately `0.1230191067` to `0.3845143020`.
- Output probability range: approximately `0.0003571173` to `1.0`.
- SHA-256: `8bbfdf411af1c71828c08b91ce0bdd705fb8d1978b7537aa12aaa00510219e3c`.

The complete `X_thresholds_` and `y_thresholds_` arrays are listed in the [readable isotonic export](calibrator_isotonic_v3_readable.md). The mapping is piecewise linear between adjacent knots and clips scores outside the fitted input range. Several consecutive knots have equal output probabilities, creating flat regions.

## Platt calibrator

### Binary artifact: `models/calibrator_platt_v3.joblib.NOT_SHIPPED`

The authoritative object is a one-feature scikit-learn logistic regression model. Its key parameters are:

- Class labels: `[0, 1]`.
- Coefficient: `41.33889506525099`.
- Intercept: `-9.588612420217354`.
- Solver: `lbfgs`.
- Penalty: `l2`.
- `C`: `1e10`.
- Iterations: `14`.
- SHA-256: `71c1f3113a67aa227dce663eb6a23ac835d487f277e5f78b52b28ecd081b1bd5`.

For raw warm-model score `x`, the learned function is:

```text
z = 41.33889506525099 * x - 9.588612420217354
p = 1 / (1 + exp(-z))
```

The full estimator attribute set and formula are in the [readable Platt export](calibrator_platt_v3_readable.md).

## Calibrated evaluation outputs

### In-domain: `reports/v3_warm_isotonic_v3_indomain.json`

Recorded metrics include:

- AUC: `0.9825919564`.
- Brier score: `0.0611294953`.
- ECE: `0.0891658192`.
- Threshold-0.5 confusion: TN=`11,505`, FP=`923`, FN=`8,636`, TP=`2,462`.

The regular test-set F1-optimal calibrated threshold is `1.0`. The production-F1-optimal entry is `null` because no evaluated threshold met the configured production precision floor.

### Cross-dataset: `reports/v3_warm_isotonic_v3_cross.json`

Recorded metrics include:

- AUC: `0.8459190271`.
- Brier score: `0.2608752458`.
- ECE: `0.2918300972`.
- Threshold-0.5 confusion: TN=`67,206`, FP=`810`, FN=`47,963`, TP=`7,748`.

The regular cross-set F1-optimal calibrated threshold is approximately `0.000360653`. The production-F1-optimal entry is `null` because no evaluated threshold met the configured production precision floor.

## Stop-condition result and caveat

Before calibration, the warm in-domain production operating point had the following confusion:

```text
TN=12427, FP=1, FN=324, TP=2146
```

After isotonic calibration, the selected calibrated F1 operating boundary produced:

```text
TN=12032, FP=396, FN=20, TP=2450
```

Because these confusion matrices differ, the required preservation check failed. The operational implication is that this isotonic refit cannot be treated as a drop-in score transformation for the prior warm deployment boundary without a new operating-point analysis and explicit review.

## Artifact integrity note

The binary calibrators and evaluation outputs are separate from the prior warm model and prior evaluation JSONs. The prior v3 commit remains unchanged, and the v3 report and baseline findings were not updated after the stop condition fired.
