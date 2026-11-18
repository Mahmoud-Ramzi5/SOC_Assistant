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

Precision at production base rate: 14.82% (9668 / 65132) — the test-set precision of 97.19% reflects the 16.6% attack rate of the test set and does not transfer to production base rates.

### Production base-rate operating points (base_rate=0.001)

| Selection | Threshold | Test precision | Test recall | Implied FPR | Production precision |
|---|---:|---:|---:|---:|---:|
| f1_optimal | 0.860000 | 0.992809 | 0.950202 | 0.001368 | 0.410151 |
| precision_floor_optimal | 0.014167 | 0.875000 | 0.994737 | 0.028243 | 0.034056 |
| recall_floor_optimal | 0.992500 | 0.998198 | 0.897166 | 0.000322 | 0.736168 |

### Cross-dataset

| Selection | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| f1_optimal | 0.000000 | 0.450274 | 1.000000 | 0.620950 |
| precision_floor_optimal | 0.210000 | 0.860155 | 0.013911 | 0.027379 |
| recall_floor_optimal | 0.000000 | 0.450274 | 1.000000 | 0.620950 |

Projection: `daily_flows=10000000; base_rate=0.001; true_positives_per_day=0.000000; false_positives_per_day=0.000000; total_alerts_per_day=0.000000`

Note: f1_optimal and recall_floor_optimal both degenerate to threshold 0.0 (predict-all-attack), where precision equals the base rate. These are not usable operating points; the model produces no genuine cross-dataset separability.

## Legacy artifact (not comparable)

The committed models/soc_model.joblib failed to load as a sklearn Pipeline under the unchanged harness. The traceback shows joblib.load() returned a dict rather than a Pipeline, indicating a serialization-shape difference from the pipeline produced by the notebook, not a scikit-learn version incompatibility. No legacy metrics were produced. The failure is recorded verbatim in reports/train_log.json and reports/legacy_artifact.json.

## Scope and deviations

- Baseline trained on CIC-only.
- Deduplication removed 44.6% of rows, with disproportionate attack-row removal; flood classes are under-represented.
- UNSW cross-dataset is deduplicated and is not comparable to published benchmarks.
- Split is stratified, not temporal, per the notebook audit.
- No hyperparameter tuning or added features were used.

## Findings

- Cross-dataset generalization: the CIC-trained model detects 0 of 55,711 UNSW attack flows (recall 0.0, MCC 0.0). Cross-dataset transfer is not established by this baseline.
- Production base-rate precision: at 0.1% base rate, the model's expected precision is 14.82%, yielding ~55k false positives per day against ~9.7k true positives at 10M daily flows.
