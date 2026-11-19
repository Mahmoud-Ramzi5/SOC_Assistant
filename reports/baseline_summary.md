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

The precision_floor_optimal row is worse in production (3.4%) than the default threshold (14.8%). This is a base-rate artifact: the sweep's precision_floor constraint applies to test-set precision, and the test set's 16.6% attack rate lets a threshold as low as 0.014 satisfy it while flagging nearly all traffic as attack. Test-set precision is not a valid proxy for production precision; the constraint should be applied to the production-base-rate precision directly.

### Deployment recommendation

| Selection | Threshold | Production precision | Production recall | Production F1 | TP/day | FP/day |
|---|---:|---:|---:|---:|---:|---:|
| production_f1_optimal | 0.992500 | 0.736168 | 0.897166 | 0.808732 | 8971.659919 | 3215.320245 |
| production_precision_floor_optimal | 1.000000 | 0.736080 | 0.896761 | 0.808515 | 8967.611336 | 3215.320245 |
| recall_floor_optimal | 0.992500 | 0.736168 | 0.897166 | 0.808732 | 8971.659919 | 3215.320245 |

Recommended operating point: threshold 0.9925 (max production F1 subject to production precision >= 0.70). Do not deploy this model for cross-dataset traffic — see Finding 1.

Production precision of 73.6% is below the enterprise-grade target of ≥85% stated in this summary's original gate. This is not a production authorization. It is the best operating point supported by this baseline on in-domain data, and it is the reference against which any v2 effort must improve.

The three criteria production_f1_optimal, production_recall_optimal, and recall_floor_optimal converge on the same threshold (0.9925) because the model's probability landscape is flat in the high-confidence region — the difference between 0.9925 and 1.0 is a single disputed test sample (2216 vs 2215 TP, 0.02% F1). For this baseline, the choice among those criteria does not materially affect the recommended operating point. For a model with a smoother probability distribution, the criteria would diverge and the choice would matter.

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
- Test-set precision does not transfer across base rates: precision_floor_optimal at threshold 0.014 has 87.5% test precision but 3.4% production precision because it flags nearly all flows as attack. Production-base-rate precision must be computed and applied directly; test-set precision alone is not a valid selection criterion.
- production_precision_floor_optimal (largest threshold subject to floor) is not the correct selection criterion. On this baseline it returns threshold 1.0 with F1 0.944764, while production_f1_optimal returns threshold 0.9925 with F1 0.944989 — a 0.02% difference driven by a single disputed test sample. The F1-optimal selection is preferred because it maximizes the operationally relevant metric rather than the threshold, and because threshold 1.0 requires unanimous 100-tree agreement, which is brittle.
- production_f1_optimal, production_recall_optimal, and recall_floor_optimal all return the same threshold (0.9925) on this baseline. Only production_precision_floor_optimal differs (returns 1.0). The distinction is operationally negligible here but worth preserving in the harness for future models with smoother probability distributions.
- Improvement: Class weighting ("balanced" or "balanced_subsample") improves the production operating point to balanced threshold 1.0 (production precision 0.7367, recall 0.8996, F1 0.8100) and balanced_subsample threshold 1.0 (production precision 0.7873, recall 0.8927, F1 0.8367). The fix is a one-line model change; no feature engineering was required.
- Class weighting is asymmetric in effect: balanced_subsample improves the production operating point (F1 0.837, precision 0.787, 25% FPR reduction), while balanced alone is within noise (Δ < 0.15%). Cross-dataset behavior is unchanged by class weighting, confirming that the cross-dataset failure documented in Finding 1 is a feature-set limitation, not a training-balance artifact.

## Class-weight variants (v1.5)

Comparison at each model's own `production_f1_optimal` operating point:

| Model | class_weight | Threshold | Test F1 | Production precision | Production recall | Production F1 | TP/day | FP/day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | None | 0.992500 | 0.944989 | 0.736168 | 0.897166 | 0.808732 | 8971.659919 | 3215.320245 |
| balanced | balanced | 1.000000 | 0.946337 | 0.736692 | 0.899595 | 0.810035 | 8995.951417 | 3215.320245 |
| balanced_subsample | balanced_subsample | 1.000000 | 0.942711 | 0.787321 | 0.892713 | 0.836711 | 8927.125506 | 2411.490183 |

Note: "balanced_subsample" is the meaningful variant (production F1 0.8087 → 0.8367, production precision 0.7362 → 0.7873, a 25% reduction in false-positive rate at the operating point). "balanced" alone moves the metrics by less than 0.15% in either direction and is not a distinct operating point in practice. The Verdict sentence above reflects the balanced_subsample result.

Threshold behavior: all three models (baseline, balanced, balanced_subsample) select thresholds in the 0.99–1.0 range for their F1-optimal points. For baseline and balanced, the F1-optimal is at 0.9925 and 1.0 respectively; for balanced_subsample, the F1-optimal at threshold 1.0 corresponds to unanimous 100-tree agreement. Cross-model consistency indicates the probability landscape is genuinely flat in the high-confidence region for this feature set and RF — it is not a reconciliation artifact. The tradeoff is deployability: threshold 1.0 is brittle because any single dissenting tree reduces confidence below the operating point. If calibration (Step 10) smooths the high-confidence region, a lower threshold may become optimal.

Cross-dataset comparison:

| Model | AUC | Recall | Precision | MCC |
|---|---:|---:|---:|---:|
| baseline | 0.549586 | 0.000000 | 0.000000 | 0.000000 |
| balanced | 0.549586 | 0.000000 | 0.000000 | 0.000000 |
| balanced_subsample | 0.515564 | 0.000000 | 0.000000 | 0.000000 |

Class weighting did not materially change cross-dataset behavior — the low cross-dataset performance is a feature-set limitation, not a training-imbalance artifact.

Verdict: Class weighting improves production F1 to 0.84 with production precision 0.79 at the new operating point (baseline was 0.81 / 0.74).
