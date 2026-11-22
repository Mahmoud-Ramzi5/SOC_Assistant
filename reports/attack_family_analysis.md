# Attack-family subgroup analysis

## Reconstruction and confusion verification

Row-by-row reconstruction match: **passed** (123,727 rows). Confusion at threshold 0.5 matches `path_c_v7_cross.json` exactly: **passed** (`{'tn': 67899, 'fp': 117, 'fn': 55192, 'tp': 519}`). Confusion at the operating threshold 0.880162: `{'tn': 68016, 'fp': 0, 'fn': 55696, 'tp': 15}`.

Operating-threshold reality: the production-F1-opt threshold for v7 on cross-dataset data is 0.880162, and it produces only 15 true positives across 55,711 cross-dataset attacks (0.027% recall). The model's cross-dataset ranking signal is essentially inert at the operating point. The 519 detections at threshold 0.5 (0.93% recall) represent what the underlying ranking actually carries. Both thresholds are reported below; the family-level AUC-vs-Normal is the threshold-independent diagnostic that informs Path C design.

## Per-family table

| Family | n_rows | AUC vs Normal | Det @ 0.88 | Recall @ 0.88 | Det @ 0.5 | Recall @ 0.5 | Mean proba | p90 proba | p99 proba |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Analysis | 459 | 0.3653 | 0 | 0.0000 | 3 | 0.0065 | 0.009624 | 0.000593 | 0.205159 |
| Backdoor | 389 | 0.6162 | 0 | 0.0000 | 1 | 0.0026 | 0.011597 | 0.005073 | 0.208241 |
| DoS | 3,655 | 0.5576 | 0 | 0.0000 | 33 | 0.0090 | 0.013921 | 0.004597 | 0.458155 |
| Exploits | 25,413 | 0.5429 | 5 | 0.0002 | 391 | 0.0154 | 0.015165 | 0.003648 | 0.637952 |
| Fuzzers | 16,311 | 0.6877 | 10 | 0.0006 | 87 | 0.0053 | 0.010336 | 0.018372 | 0.196409 |
| Generic | 1,209 | 0.5698 | 0 | 0.0000 | 3 | 0.0025 | 0.007046 | 0.020972 | 0.032546 |
| Reconnaissance | 6,972 | 0.7589 | 0 | 0.0000 | 1 | 0.0001 | 0.002927 | 0.002791 | 0.004597 |
| Shellcode | 1,148 | 0.7522 | 0 | 0.0000 | 0 | 0.0000 | 0.008357 | 0.029111 | 0.080011 |
| Worms | 155 | 0.6762 | 0 | 0.0000 | 0 | 0.0000 | 0.003099 | 0.004597 | 0.020972 |
| Normal (benign) | 68,016 | — | 0 FP | 0.0000 FPR | 117 FP | 0.0017 FPR | 0.004377 | — | — |

## Concentration summary

At the operating threshold: **2 of 9** attack families have detections; top family **Fuzzers** accounts for **0.6667** of detections; total detections **15**.
At threshold 0.5: **7 of 9** attack families have detections; top family **Exploits** accounts for **0.7534** of detections; total detections **519**.

## AUC-vs-Normal ranking

Best = **Reconnaissance** with AUC 0.7589; worst = **Analysis** with AUC 0.3653; range = **0.3936**. The family-level AUCs assess whether the model's ranking partially separates each attack family from benign traffic.

## Verdict

**Failure is inverted:** at least one family has AUC-vs-Normal <0.40, with the worst family being Analysis. The ranking is anti-correlated for that family, so domain-adversarial training is a prerequisite and family-level analysis should be repeated after correction.

## Recommended next Path C step

Domain-adversarial training is prerequisite; per-family analysis is deferred until the cross-dataset ranking is corrected.
