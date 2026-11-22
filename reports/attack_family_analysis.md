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

**Failure is mixed:** the per-family AUC distribution is not uniform. Six of nine attack families show meaningful cross-dataset ranking signal (AUC 0.55–0.76): Reconnaissance 0.7589, Shellcode 0.7522, Fuzzers 0.6877, Worms 0.6762, Backdoor 0.6162, Generic 0.5698. Two families are near-random (DoS 0.5576, Exploits 0.5429). One family is inverted (Analysis 0.3653).

**The model's ranking carries real cross-dataset signal for most families. The operating-point failure is not a signal problem — it is a calibration and threshold problem.** Even the strongest family (Reconnaissance, AUC 0.7589) has a p99 probability of 0.0046: the model ranks Reconnaissance attacks higher than benign flows, but the absolute probabilities are compressed to near-zero because the CIC training distribution places "suspicious" at 0.9+. The 0.88 operating threshold (chosen to optimize in-domain F1) is therefore unreachable from the cross-dataset probability distribution for any family except Fuzzers and Exploits, where the compressed tail occasionally exceeds it.

**Implications for Path C:**

- **Calibration is a prerequisite, not an alternative.** The current ranking's cross-dataset AUC per family is not being translated into detections because of calibration, not because the signal is absent. Isotonic regression on UNSW OOF scores would shift the probability scale without changing the ranking, and the per-family AUC is preserved.
- **The Analysis family inversion (AUC 0.3653) is a separate problem** — anti-correlated ranking is not a calibration issue. This family needs its own diagnosis: is UNSW Analysis distributionally far from any CIC attack family, or is the model learning CIC-specific features that fail to generalize to Analysis?
- **Few-shot fine-tuning is a more promising first intervention than domain-adversarial training.** The features already carry signal for 6 families; fine-tuning on a stratified UNSW sample would shift the calibration boundary while preserving the ranking. Domain-adversarial training is the right fallback if fine-tuning cannot lift the per-family AUC beyond 0.60 for the weak families.

## Recommended next Path C step

Three sub-problems, in order of cost:

1. **Calibration** (1 Manus round): fit an isotonic calibrator on the v7 XGB's UNSW OOF predictions (requires cross-validation on the UNSW train partition — available in `data/raw/unsw_nb15_temporal_train.parquet`). Apply the calibrator to `test_cross`, re-evaluate. **Expected outcome:** the AUC is unchanged (monotonic transformation) but the probability scale becomes usable, so operating-point detections rise from 15 to a value determined by the ranking quality. This tests whether the calibration hypothesis is correct.
2. **Few-shot fine-tuning** (1-2 Manus rounds): take the CIC-trained v7 model and fine-tune on a stratified sample of UNSW train (e.g., 5% of each family) with a small learning rate. This tests whether the existing feature representation can be adapted to the UNSW distribution without learning UNSW-specific features.
3. **Analysis family diagnosis** (1 Manus round, diagnostic): compare the feature distributions of UNSW Analysis rows against CIC attack families (PortScan, Bot, etc.) to determine whether the inversion is a feature mismatch or a fundamental distributional issue.

Domain-adversarial training is the fallback if 1 and 2 both fail to reach cross-dataset AUC ≥0.75 with reasonable per-family recall.
