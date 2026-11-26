# Platt calibrator v3 — readable export

> Generated from `models/calibrator_platt_v3.joblib.NOT_SHIPPED`. This Markdown file is an analysis export; the `.joblib` artifact remains the authoritative serialized model.

## Artifact and provenance

- Artifact: `models/calibrator_platt_v3.joblib.NOT_SHIPPED`
- SHA-256: `71c1f3113a67aa227dce663eb6a23ac835d487f277e5f78b52b28ecd081b1bd5`
- Class: `sklearn.linear_model._logistic.LogisticRegression`
- Generated from warm model: `soc_model_xgb_v7_finetuned_warm.joblib`
- Warm model SHA-256: `baa831a0fc821fcb97ad2151546cb58206d36eee45e40f4f4fc39bf9088aa403`
- Training rows / positives / negatives: `59589` / `9880` / `49709`
- OOF rows: `59589`
- OOF SHA-256: `3729eb9a06e23af18d7d5bf95d7ac08961eec9154fdd3aeea71412252a90e404`
- OOF procedure: classifier-only cross_val_predict on frozen warm preprocessor transform; `5` folds, shuffle=`True`, random_state=`42`, frozen preprocessor=`True`

## LogisticRegression attributes

| Attribute | Value |
|---|---|
| `penalty` | `l2` |
| `dual` | `False` |
| `tol` | `0.0001` |
| `C` | `10000000000.0` |
| `fit_intercept` | `True` |
| `intercept_scaling` | `1` |
| `class_weight` | `None` |
| `random_state` | `None` |
| `solver` | `lbfgs` |
| `max_iter` | `100` |
| `multi_class` | `deprecated` |
| `verbose` | `0` |
| `warm_start` | `False` |
| `n_jobs` | `None` |
| `l1_ratio` | `None` |
| `n_features_in_` | `1` |
| `classes_` | `[0, 1]` |
| `coef_` | `[[41.33889506525099]]` |
| `intercept_` | `[-9.588612420217354]` |
| `n_iter_` | `[14]` |

## Exact learned function

For an input raw warm-model score `x`, the one-feature logistic model computes:

- Linear logit: `z = (41.338895065250988 * x) + (-9.5886124202173537)`
- Calibrated probability: `p = 1 / (1 + exp(-z))`
- Equivalent odds: `odds = exp((41.338895065250988 * x) + (-9.5886124202173537))`

The model was fit with `solver="lbfgs"`, `penalty="l2"`, `C=1e10`, and one input feature. The input is the warm XGBoost score/probability, not the original feature vector.
