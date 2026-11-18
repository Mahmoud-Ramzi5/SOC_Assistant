# Baseline v1 Evaluation Summary

## Headline metrics

| Dataset | AUC | Recall | Precision | MCC | ECE |
|---|---:|---:|---:|---:|---:|
| In-domain CIC-IDS2017 test | 0.997471 | 0.966802 | 0.971917 | 0.963286 | 0.004790 |
| Cross-dataset UNSW-NB15 test | 0.549586 | 0.000000 | 0.000000 | 0.000000 | 0.436593 |

## Confusion matrices

At threshold `0.5`, with rows as true labels and columns as predicted labels (`[[TN, FP], [FN, TP]]`):

| Dataset | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| In-domain CIC-IDS2017 test | 12359 | 69 | 82 | 2388 |
| Cross-dataset UNSW-NB15 test | 68016 | 0 | 55711 | 0 |

Normalized confusion matrices:

```text
In-domain: [[0.9944480205986482, 0.005551979401351786], [0.03319838056680162, 0.9668016194331984]]
Cross-dataset: [[1.0, 0.0], [1.0, 0.0]]
```

## Thresholds and projection

Threshold sweep values were produced with `precision_floor=0.85`, `recall_floor=0.85`, `daily_flows=10000000`, and `base_rate=0.001`.

### In-domain

| Selection | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| f1_optimal | 0.860000 | 0.992809 | 0.950202 | 0.971038 |
| precision_floor_optimal | 0.014167 | 0.875000 | 0.994737 | 0.931034 |
| recall_floor_optimal | 0.992500 | 0.998198 | 0.897166 | 0.944989 |

Projection: `daily_flows=10000000; base_rate=0.001; true_positives_per_day=9668.016194; false_positives_per_day=55464.274220; total_alerts_per_day=65132.290414`

### Cross-dataset

| Selection | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| f1_optimal | 0.000000 | 0.450274 | 1.000000 | 0.620950 |
| precision_floor_optimal | 0.210000 | 0.860155 | 0.013911 | 0.027379 |
| recall_floor_optimal | 0.000000 | 0.450274 | 1.000000 | 0.620950 |

Projection: `daily_flows=10000000; base_rate=0.001; true_positives_per_day=0.000000; false_positives_per_day=0.000000; total_alerts_per_day=0.000000`

## Legacy artifact (not comparable)

The legacy artifact did not produce evaluation numbers with the unchanged harness under scikit-learn 1.6.1 and is recorded as skipped in `legacy_artifact.json`.

The model was trained on a combined CIC+UNSW dataset with an unreproducible split and these numbers are a sanity reference only.

The verbatim failure is recorded in `reports/train_log.json`.

## Scope and deviations

- Baseline trained on CIC-only.
- Deduplication removed 44.6% of rows, with disproportionate attack-row removal; flood classes are under-represented.
- UNSW cross-dataset is deduplicated and is not comparable to published benchmarks.
- Split is stratified, not temporal, per the notebook audit.
- No hyperparameter tuning or added features were used.
