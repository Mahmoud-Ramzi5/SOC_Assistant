# Model discrepancy investigation

## A. Model hash chain

| File | sha256 (first 16 chars) | Recorded in | Recorded sha256 (first 16) | Match? |
|---|---|---|---|---|
| models/soc_model_xgb_v7.joblib | `c89f8a698c19b685` | train_log_path_c.json variants.v7.model_sha256 | `c89f8a698c19b685` | yes |
| models/soc_model_xgb_v7.joblib | `c89f8a698c19b685` | path_c_v7_cross.json provenance.model_sha256 | `c89f8a698c19b685` | yes |
| models/soc_model_xgb.joblib | `c89f8a698c19b685` | baseline_xgb.json provenance.model_sha256 | `c89f8a698c19b685` | yes |
| models/soc_model_xgb.joblib | `c89f8a698c19b685` | baseline_xgb_cross.json provenance.model_sha256 | `c89f8a698c19b685` | yes |

`soc_model_xgb_v7.joblib` identical to `soc_model_xgb.joblib` by SHA-256: **Yes**.

## B. CLI re-evaluation

The CLI produced confusion matrix `{'tn': 67899, 'fp': 117, 'fn': 55192, 'tp': 519}` and `threshold_sweep.production_f1_optimal.threshold = 0.880162060261`. The CLI confusion matrix matches `path_c_v7_cross.json` exactly: **True**. The confusion matrix in the JSON is the default CLI-threshold matrix (threshold 0.5), not the production operating-threshold matrix.

## C. Two-model comparison on reconstructed rows

The operating threshold read from `path_c_v7_cross.json` is `0.880162060261`.

| Model | n above | n below | min | max | mean | p50 | p90 | p95 | p99 | p99.9 | Confusion at 0.880162 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| soc_model_xgb_v7.joblib | 15 | 123,712 | 0.00013175 | 0.91194892 | 0.00768201 | 0.00108402 | 0.00537810 | 0.01837208 | 0.11002764 | 0.73928517 | `{'tn': 68016, 'fp': 0, 'fn': 55696, 'tp': 15}` |
| soc_model_xgb.joblib | 15 | 123,712 | 0.00013175 | 0.91194892 | 0.00768201 | 0.00108402 | 0.00537810 | 0.01837208 | 0.11002764 | 0.73928517 | `{'tn': 68016, 'fp': 0, 'fn': 55696, 'tp': 15}` |

The two model SHA-256 values are identical: **True**. Predictions are elementwise identical: **True**.

## D. Dtype, NaN, and allclose comparison

| Feature | Recon dtype | Test dtype | Recon NaN | Test NaN | Recon p50 | Test p50 | np.allclose |
|---|---|---|---:|---:|---:|---:|---|
| flow_duration_seconds | float64 | float64 | 0 | 0 | 0.601835 | 0.601835 | True |
| src_packets | int64 | int64 | 0 | 0 | 12 | 12 | True |
| dst_packets | int64 | int64 | 0 | 0 | 10 | 10 | True |
| src_bytes | int64 | int64 | 0 | 0 | 1190 | 1190 | True |
| dst_bytes | int64 | int64 | 0 | 0 | 838 | 838 | True |
| src_mean_packet_bytes | float64 | float64 | 0 | 0 | 83 | 83 | True |
| dst_mean_packet_bytes | float64 | float64 | 0 | 0 | 80 | 80 | True |

All seven feature columns have matching dtypes, matching NaN counts, and `np.allclose=True`.

## E. Feature schema comparison

- **soc_model_xgb_v7.joblib** `feature_names_in_`: `['flow_duration_seconds', 'src_packets', 'dst_packets', 'src_bytes', 'dst_bytes', 'src_mean_packet_bytes', 'dst_mean_packet_bytes']`
  - classifier booster feature names: `[]`
  - matches the exact FEATURES list: **True**
- **soc_model_xgb.joblib** `feature_names_in_`: `['flow_duration_seconds', 'src_packets', 'dst_packets', 'src_bytes', 'dst_bytes', 'src_mean_packet_bytes', 'dst_mean_packet_bytes']`
  - classifier booster feature names: `[]`
  - matches the exact FEATURES list: **True**

## F. Git history

```text
models/soc_model_xgb_v7.joblib:
f22b2d0 v2-path-c: feature ablation (v4/v5a/v5b/v7) — feature engineering exhausted.

models/soc_model_xgb.joblib:
a255d9f v2-path-a: complete model-class comparison with linear-baseline finding
```

## Diagnosis

**Reconstruction bug (threshold misuse):** the model hashes match all recorded provenance and the two model files are identical. The CLI reproduces the stored confusion matrix exactly because that matrix is evaluated at the CLI default threshold of 0.5. The earlier diagnostic applied the production operating threshold (0.880162) and compared its resulting 15-TP/0-FP matrix against the JSON's default-threshold 519-TP/117-FP matrix. The reconstruction, feature values, dtypes, NaN patterns, feature order, and model predictions are not discrepant.

## Recommended remediation

Correct the family-analysis verification to compare like with like: verify the stored JSON confusion matrix at threshold 0.5, and separately report the confusion matrix at the production operating threshold read from the JSON (0.880162). Then rerun the attack-family subgroup analysis on the current v7 model and reconstructed rows. No model retraining or JSON overwrite is required.
