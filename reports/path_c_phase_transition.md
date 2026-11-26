# Path C phase transition: diagnostics complete, intervention phase begins

## What this arc established

Three milestones (v1 baseline → v1.5 class weighting + calibration → v2 Path A/B/C) tested every cheap intervention for cross-dataset generalization. All failed, and the evidence is now specific enough to plan the training-time intervention:

| Lever | Result | Quantified evidence |
|---|---|---|
| Feature addition (v2b) | Degraded | Cross AUC 0.618 → 0.562 |
| Feature removal (v4/v5a/v5b) | Collapsed to random | Cross AUC 0.474–0.514 |
| Class weighting (v1.5) | No cross-dataset effect | AUC unchanged to 3 decimal places |
| Calibration | Cannot improve detection | Monotonic → ROC invariant; ECE 0.0051 → 0.0016 with zero detection change |
| Threshold tuning (per-family, per-FPR budget) | SOC-infeasible | At FPR=0.001, best family achieves 0.82% recall (Exploits); aggregate production precision at 10M flows ≈ 0.55% |
| Model class change (RF → LR/HGB/XGB) | Marginal in-domain | XGB +0.2 AUC points, fragile 1-FP enterprise margin |

## The key finding that distinguishes AUC from detection

The per-family AUC table (Reconnaissance 0.7589, Shellcode 0.7522, etc.) is a measure of ranking quality across the *full* ROC curve. The SOC-relevant measure is the *left edge* of that curve at FPR 0.001–0.01. Those are different questions, and the per-family ROC analysis shows the answer diverges: the ranking quality exists, but it is concentrated at FPRs too high for deployment. This is the operational form of the calibration finding — the model's signal is real but situated where it cannot be used.

## What the diagnostics ruled out (with specific evidence)

- **Feature engineering around the 7-feature schema:** any direction away from v7 harms cross-dataset AUC. The schema is at a local maximum (Path C feature ablation).
- **Post-hoc probability adjustment:** calibration is monotonic; it cannot change the ROC curve or the F1-optimal point (v1.5 calibration; the 3e-6 AUC delta is a tie-creation artifact, not signal).
- **Threshold selection:** per-family thresholds at SOC-relevant FPR budgets recover detections in the tens, not the thousands (Path C per-family ROC).
- **Simple model-class substitution:** XGB marginally outperforms RF in-domain but the enterprise margin hinges on 4 test samples and cross-dataset AUC is 0.618 vs RF's 0.516 — an improvement in ranking but not enough to be deployable (Path A model-class comparison).

## What remains

Only training-time interventions that **change the ROC curve**. Three candidates, in increasing cost order:

1. **Few-shot fine-tuning:** take `soc_model_xgb_v7.joblib`, fine-tune on a stratified sample of `unsw_nb15_temporal_train.parquet` (e.g., 5–10% of each family), re-evaluate on `test_cross`. This tests whether the existing feature representation can be adapted to UNSW without new features. **Expected outcome:** per-family AUC may rise for families whose features transfer well, but the Analysis family inversion is unlikely to be fixed by fine-tuning alone.

   **Result (v3):** Fine-tuning succeeded operationally. The warm model achieves cross-dataset AUC 0.8932 and improves recall at FPR 0.005–0.10 (1.88×–8.56×, headline 4.05× at FPR=0.01). The curves cross at FPR ≈ 0.002–0.003: below that, baseline wins slightly (both models non-deployable); above it, warm dominates. Calibration is deferred. Further fine-tuning (larger UNSW sample, more rounds) is a plausible next lever; domain-adversarial training is not required on this evidence.

2. **Analysis family diagnosis (diagnostic first):** if fine-tuning does not lift Analysis above AUC 0.40, run a feature-distribution comparison between UNSW Analysis rows and each CIC attack family. The inversion suggests these two datasets use "Analysis" and CIC attack labels to describe fundamentally different traffic patterns.

3. **Domain-adversarial training:** add a gradient-reversal layer penalizing a domain classifier. Highest effort; only justified if fine-tuning demonstrates the features *can* transfer with adaptation.

   **Result (v3b):** DANN tested with an MLP encoder. Unsupervised DANN underperforms v3 warm (2.76% vs 12.22% recall at FPR=0.01). Supervised DANN matches v3 warm at FPR=0.01 and exceeds it at extreme low FPR. DANN structurally prevents v3-A's catastrophic forgetting. The 7-feature cross-dataset ceiling is ~15% recall at FPR=0.01 across all tested methods. Further improvement requires new features or datasets, not new training approaches. See `reports/v3b_dann_report.md`.

## Recommended next milestone

**Fine-tuning as the opening experiment.** It is the cheapest training intervention that can change the ROC curve. The design decisions are:

- **Sample size:** 5% of each UNSW attack family from `unsw_nb15_temporal_train.parquet`, plus a stratified 5% of Normal, is the starting point. This gives ~2,800 attack rows and ~2,800 benign rows for fine-tuning.
- **Method:** re-train only the classifier head (frozen preprocessor) with a low learning rate (0.01) and a small number of boosting rounds (20–30), using `xgb.XGBClassifier(xgb_model=prev_booster)` warm-start or a fresh XGBClassifier on the UNSW-only stratified sample (both are valid baselines; the second is simpler to interpret).
- **Evaluation:** held-out `test_cross.parquet` (unchanged). Success criterion: per-family AUC lift for ≥4 of 9 families without degrading aggregate in-domain AUC below 0.99.
- **Failure criterion:** aggregate cross-dataset AUC still below 0.65 after fine-tuning → domain-adversarial training becomes the answer.

## What the summary is expected to say after fine-tuning

Either:
- "Fine-tuning lifts cross-dataset AUC from 0.618 to X.XX, with per-family improvements concentrated in families whose features transfer cleanly. Analysis remains inverted and requires its own diagnosis."
- Or: "Fine-tuning does not lift cross-dataset AUC beyond 0.65. The features' transfer signal is exhausted; domain-adversarial training is required."

Both are useful outcomes; the arc currently has no answer to "can these features transfer with adaptation?" and fine-tuning is the cheapest experiment that answers it.
