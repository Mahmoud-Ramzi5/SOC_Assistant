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

### Deployment recommendation (baseline model — superseded)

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

## Deployment recommendation

Best in-domain model: XGBoost with isotonic calibration (or a matched calibrator trained on XGB OOF scores — not yet built; currently uncalibrated XGB at threshold 0.9746).

| Field | Value |
|---|---|
| Model | XGBoost (soc_model_xgb.joblib) |
| Operating threshold | 0.9746 |
| Production precision | 1.000 (0 FP on test) |
| Production recall | 0.872 |
| Production F1 | 0.931 |
| TP/day @ 10M flows, 0.1% base rate | 8,717 |
| FP/day @ 10M flows, 0.1% base rate | 0 |
| Fragility | max_allowable_fp_for_85pct = 1 on the 12,428-row benign test set. At 1 additional FP, production precision drops to ~0.915 (still passes); at 2 FPs, to ~0.844 (fails the 85% gate). The enterprise margin is 1 FP — tighter than the pre-formula-fix estimate of 2. |

Enterprise caveat: Production precision of 100% is fragile — it reflects zero false positives on the specific 14,898-row test sample, not a guarantee. This is not a production authorization. The prudent operating margin requires an additional 5–10% false-positive budget above what the test set shows. Real deployment must include shadow-mode monitoring to estimate true FP rates before the model influences analyst decisions.

Cross-dataset: Do not deploy for cross-dataset traffic. XGB achieves AUC 0.618 cross-dataset (best of the model classes tested, but still near-random), recall 0.93%. The model works only on CIC-IDS2017-like flow distributions.

Calibration: XGB uncalibrated ECE is 0.01496 — roughly 3x worse than the RF baseline's 0.00507 and 9x worse than the calibrated RF's 0.00165. An isotonic calibrator trained on XGB OOF scores is required before deployment. Not built in this step.


## Findings

- Cross-dataset generalization: the CIC-trained model detects 0 of 55,711 UNSW attack flows (recall 0.0, MCC 0.0). Cross-dataset transfer is not established by this baseline.
- Production base-rate precision: at 0.1% base rate, the model's expected precision is 14.82%, yielding ~55k false positives per day against ~9.7k true positives at 10M daily flows.
- Test-set precision does not transfer across base rates: precision_floor_optimal at threshold 0.014 has 87.5% test precision but 3.4% production precision because it flags nearly all flows as attack. Production-base-rate precision must be computed and applied directly; test-set precision alone is not a valid selection criterion.
- production_precision_floor_optimal (largest threshold subject to floor) is not the correct selection criterion. On this baseline it returns threshold 1.0 with F1 0.944764, while production_f1_optimal returns threshold 0.9925 with F1 0.944989 — a 0.02% difference driven by a single disputed test sample. The F1-optimal selection is preferred because it maximizes the operationally relevant metric rather than the threshold, and because threshold 1.0 requires unanimous 100-tree agreement, which is brittle.
- production_f1_optimal, production_recall_optimal, and recall_floor_optimal all return the same threshold (0.9925) on this baseline. Only production_precision_floor_optimal differs (returns 1.0). The distinction is operationally negligible here but worth preserving in the harness for future models with smoother probability distributions.
- Improvement: Class weighting ("balanced" or "balanced_subsample") improves the production operating point to balanced threshold 1.0 (production precision 0.7367, recall 0.8996, F1 0.8100) and balanced_subsample threshold 1.0 (production precision 0.7873, recall 0.8927, F1 0.8367). The fix is a one-line model change; no feature engineering was required.
- Class weighting is asymmetric in effect: balanced_subsample improves the production operating point (F1 0.837, precision 0.787, 25% FPR reduction), while balanced alone is within noise (Δ < 0.15%). Cross-dataset behavior is unchanged by class weighting, confirming that the cross-dataset failure documented in Finding 1 is a feature-set limitation, not a training-balance artifact.
- Calibration improves probability interpretability: isotonic reduces in-domain ECE from 0.0051 to 0.0016 and Brier from 0.00745 to 0.00686; Platt reduces ECE to 0.0031 but increases Brier to 0.00861. Isotonic is recommended for the analyst-facing UI. The 3e-6 AUC delta introduced by isotonic is a tie-creation artifact (piecewise-constant transformation), not a detection-metric change; the F1-optimal operating point is preserved at the calibrated threshold. Cross-dataset behavior is unchanged by either calibrator. The threshold-1.0 brittleness remains unresolved and requires a model class change, not a calibration adjustment.
- GBM models outperform RF on in-domain production F1 (XGBoost, production F1 0.931, production precision 1.000 vs 0.837, 0.787). The classifier class was the in-domain bottleneck.
- Production precision of 1.000 for HGB/XGB is fragile: it depends on zero false positives on the 14,898-row test set, and tolerates exactly 1 additional FP before falling below the 85% enterprise gate (~0.844 at 2 FPs). The RF baseline is already 2 FPs over that allowance at its own operating point (balanced_subsample produces 3 FPs against a 1-FP budget; passes_85pct_gate: false in fragility_analysis.json). The GBMs' genuine advantage is the ~0.2-AUC-point improvement and smoother cross-dataset performance (XGB AUC 0.618 vs RF 0.516), both sample-independent; the "0.93 vs 0.84 production F1" framing requires the caveat that a single additional real-world FP would put the model at the enterprise boundary, and two would put it below.
- LogisticRegression at matched recall (0.8927) achieves production precision 0.0034 — 230x worse than RF and ~290 false positives per true positive at production base rate. The 8.5-AUC-point gap plus this 230x production-precision gap conclusively demonstrate non-linearity is essential for this feature set. LR is not deployment-viable at any threshold.
- Numeric feature expansion (adding flow_bytes_per_second, flow_packets_per_second, packet_length_mean) degrades cross-dataset performance — AUC drops from 0.618 to 0.562 (−0.056), recall from 0.93% to 0.26% (−67%) — while improving in-domain production F1 by only +0.008 (within the 3–4 sample margin established in Path A). The degradation is consistent with domain shift amplification: features derived differently by CICFlowMeter vs Argus/IXIA give the model more opportunities to memorize domain-specific patterns that don't transfer. Naive combined-data training (Path C option 0) is predicted to fail for the same reason; domain-adversarial training or feature-invariant engineering are the viable Path C designs.
- Feature ablation (v4/v5a/v5b/v7) confirms that feature selection cannot break the cross-dataset gap. Removing duration and mean-packet-size features collapses cross-dataset AUC from 0.618 to 0.501 (random). Adding rate-based features in v2b degraded it to 0.562. The v7 schema is the cross-dataset feature optimum, and both directions away from it degrade transfer. The mechanism is degree of derivation asymmetry between CICFlowMeter vs Argus/IXIA: packet-size averages are roughly flow-boundary-invariant, rate-based features are not. Path C must pursue training-time domain adaptation.
- Attack-family subgroup analysis (v7 XGB) shows the cross-dataset failure is mixed, not uniform: 6 of 9 families have meaningful ranking signal (AUC 0.55–0.76; Reconnaissance 0.7589, Shellcode 0.7522, Fuzzers 0.6877, Worms 0.6762, Backdoor 0.6162, Generic 0.5698), 2 are near-random (DoS 0.5576, Exploits 0.5429), and 1 is inverted (Analysis 0.3653). The model's ranking carries real cross-dataset signal, but per-family thresholding at FPR=0.001 produces less than 10% recall for every family. Path C should use ROC-budget diagnostics to guide training interventions; defer calibration to deployment interpretability because a monotonic calibration transformation preserves ROC/AUC and does not improve detection.
- Fine-tuning on UNSW (warm-start, 12,468 stratified rows, 30 additional rounds @ lr=0.01) produces cross-dataset AUC 0.8932 (baseline 0.6176), lifts per-family AUC on 9 of 9 families, and improves recall at every FPR budget ≥ 0.005 — reaching 4.05× at FPR=0.01 (12.07% vs 2.98% recall; 6,722 vs 1,658 detections at the same false-positive rate). The baseline is slightly better at FPR=0.001 (0.55% vs 0.38%), but neither model is deployable at that FPR; the operationally relevant comparison band is FPR 0.005–0.02 where warm dominates 1.88×–5.00×. In-domain production F1 degrades modestly (0.931 → 0.891); warm probabilities are uncalibrated (v1.5 calibrator stale; classifier-only refit misapplied and marked NOT_SHIPPED). This is the first operating-point-level improvement across the arc. Domain-adversarial training is deferred; further fine-tuning (larger sample, more rounds) is the natural next lever if improvement is pursued.
- DANN (Ganin et al. 2016) was tested with an MLP encoder on the 7-feature schema. Unsupervised DANN underperforms v3 warm fine-tuning (2.76% vs 12.22% recall at FPR=0.01) — domain-invariance via gradient reversal removes as much attack-discrimination signal as domain-specific signal on these features. DANN does structurally solve v3-A's catastrophic failure mode: every DANN variant preserved in-domain F1 (0.875–0.928) where v3-A collapsed to 0.0215. Supervised DANN (uses UNSW labels) matches v3 warm at FPR=0.01 (12.58% vs 12.22%) and exceeds it at FPR=0.001 (4.15% vs 0.38%), revealing a different ROC shape that favors SOAR-automated triage. v3 warm remains the recommended deployment model for human-review triage. The 7-feature schema's cross-dataset ceiling is bounded at ~15% recall at FPR=0.01 across all methods tested.

- The CSE-CIC-IDS2018 direct-transfer experiment is dataset-pair-specific: zero-shot v7 reaches AUC 0.6051 and 0.23% recall at FPR=0.01, below the published 19.4% XGBoost transfer recall, while CSE-2018 in-domain XGBoost reaches AUC 0.9540; the seven-feature schema is therefore not a universal cross-dataset guarantee, and Path 3 should treat it as the current ceiling until a broader same-extractor evaluation is completed.
- Path 3.1 feature expansion fails: adding IAT statistics, TCP flag/proxy features, or both raises cross-dataset recall at FPR=0.01 by less than 2 percentage points on both UNSW-NB15 and CSE-2018; the best observed gain is only 0.07 points on CSE, so Path 1.1 should proceed with the current seven-feature capability envelope.

## Path B: closed (v2 cross-dataset feature expansion)

Two hypotheses tested, both failed:

Categorical harmonization: protocol has 0% coverage both sides; service and state have asymmetric coverage (81%/40% and 51%/99%). Asymmetric categoricals would teach dataset identity rather than security semantics.

Numeric expansion: adding 3 rate/size features improves in-domain marginally but degrades cross-dataset AUC by 0.056 and cross-dataset recall by 67%. Domain shift amplification. This is classified as a failure, not a neutral result: the features were expected to help and instead actively hurt the cross-dataset metric.

The 7-feature schema from v1 remains the best cross-dataset signal available from these datasets. Path C (combined-data training) must use domain-adaptation techniques (domain-adversarial training, feature-invariant engineering, or few-shot fine-tuning) rather than naive merging. See reports/path_b_findings.md for the full analysis and the leakage methodology finding.

## Path C: feature ablation complete (v2 cross-dataset, feature engineering exhausted)

Four XGBoost variants trained on the same deduplicated split: v4 (4 raw-count features), v5a (v4 + src mean), v5b (v4 + dst mean), v7 (full baseline). Results:

| Variant | n_features | Cross-dataset AUC | Delta vs v7 | Cross prod-F1-opt |
|---|---:|---:|---:|---|
| v4 | 4 | 0.5006 | -0.1170 | **null** (no threshold ≥70% prod precision) |
| v5a | 5 | 0.5142 | -0.1034 | **null** (no threshold ≥70% prod precision) |
| v5b | 5 | 0.4742 | -0.1434 | 0.986457 |
| v7 (baseline) | 7 | 0.6176 | 0.0000 | 0.880162 |

**Feature engineering is exhausted.** Removing duration or mean-packet-size features collapses cross-dataset AUC to random (0.5006, with no reachable 70% production-precision operating point). Adding rate-based features (v2b) degraded AUC to 0.5618. The v7 schema is the cross-dataset optimum, and both directions away from it harm transfer.

**Implication for Path C:** breaking past 0.618 requires a training-time intervention. Recommended sequence: (1) attack-family subgroup analysis to determine whether the failure is diffuse or concentrated, then (2) domain-adversarial training or few-shot fine-tuning depending on the diagnostic. See `reports/path_c_feature_ablation.md`.

## Path C phase transition: diagnostics complete

Three milestones tested every cheap cross-dataset intervention. All failed, with quantified evidence:

| Lever | Result |
|---|---|
| Feature addition (v2b) | Degraded cross AUC to 0.562 |
| Feature removal (v4/v5a/v5b) | Collapsed to random (0.474–0.514) |
| Class weighting | No cross-dataset effect |
| Calibration | Cannot help detection (monotonic; ROC invariant) |
| Threshold tuning (per-family FPR budgets) | <1% recall for every family at FPR=0.001 |
| Model class change | Marginal in-domain (0.2 AUC points), fragile 1-FP margin |

**The ROC curve is the answer.** AUC values of 0.62–0.76 per family describe ranking quality across the full ROC; the SOC-relevant left edge (FPR 0.001–0.01) is uniformly poor. The model's cross-dataset signal is real but situated at FPRs too high for deployment. Only training-time interventions that change the ROC curve — fine-tuning, domain-adversarial training, or a new feature representation — can improve detection at SOC-relevant operating points.

**Next milestone: fine-tuning.** See `reports/path_c_phase_transition.md` for the design.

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

## Calibration (v1.5)

| Model | ECE | Brier | AUC | Threshold (calibrated) | Test F1 @ prod-F1-opt | Production precision | Production recall | Production F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced_subsample (uncalibrated) | 0.005069 | 0.007446 | 0.997524 | 1.000000 | 0.942710 | 0.787321 | 0.892713 | 0.836711 |
| + isotonic | 0.001649 | 0.006859 | 0.997527 | 0.997382 | 0.942710 | 0.787321 | 0.892713 | 0.836711 |
| + Platt | 0.003052 | 0.008611 | 0.997524 | 0.985093 | 0.942710 | 0.787321 | 0.892713 | 0.836711 |

Calibration quality: Isotonic reduces in-domain ECE 3x (0.00507 → 0.00165) and Brier 8% (0.00745 → 0.00686). Platt reduces ECE to 0.00305 but increases Brier (0.00745 → 0.00861) — a known Platt failure mode when the base classifier's probability distribution is not logistic-shaped. On calibration metrics alone, isotonic is the recommended method.

Operating point preservation: at the production-F1-optimal operating point, all three variants produce identical detection metrics (production precision 0.7873, recall 0.8927, F1 0.8367) because calibration is a monotonic transformation. The calibrated thresholds differ (isotonic 0.99738, Platt 0.98509, uncalibrated 1.0) but all correspond to the same raw decision boundary. Platt is strictly monotonic, so AUC is byte-identical (delta 0.0). Isotonic is piecewise-constant, so it creates ties when distinct raw values collapse to the same calibrated value; that produces a 3.0e-6 AUC delta — an arithmetic artifact of tie-handling in AUC computation, not a detection change.

Isotonic tie-creation in the high-confidence region: isotonic maps 13 of the 15 observed raw probability values in [0.95, 1.0] to a single calibrated value (0.9456), retaining distinct mappings only for raw 0.99 (→ 0.9771) and raw 1.0 (→ 0.9974). This means that, for analyst-facing displays, raw probabilities 0.95 through 0.987 will all render as "94.6%" — losing distinction in the region where analysts most need to trust it. Platt preserves distinctions throughout (0.976 to 0.985). If the UI displays the calibrated probability directly, isotonic's tie-creation may be more confusing to analysts than uncalibrated raw probability was. The trade-off is that the raw probabilities were themselves misleading (0.99 means "99% of trees voted" not "99% empirical attack rate"). The recommended path is: use isotonic for the ECE benefit, but display the raw probability alongside the calibrated one so the analyst sees both the "model confidence" and the "empirical likelihood" — neither alone is sufficient.

Test-F1-optimal operating point (not for deployment):

| Model | Threshold | Test F1 | Production precision | Production F1 |
|---|---|---:|---:|---:|
| uncalibrated | 0.68 raw | 0.9709 | 0.2213 | 0.3597 |
| isotonic | 0.4366 calibrated / 0.68 raw | 0.9707 | 0.2173 | 0.3543 |
| Platt | 0.7647 calibrated / 0.69 raw | 0.9709 | 0.2213 | 0.3597 |

This operating point maximizes test-set F1 but sacrifices 21 points of production precision for 2 points of test F1 gain. It is not the operating point to deploy. The deployment-appropriate threshold is the production-F1-optimal shown in the table above.

Not fixed by calibration: the threshold-1.0 brittleness (unanimous 100-tree agreement) is a property of the RF leaf-fraction granularity, not the probability scale. Fixing it requires a model class change, deferred to v2.

Cross-dataset with calibration:

| Model | Cross-dataset AUC | Cross-dataset recall |
|---|---:|---:|
| balanced_subsample (uncalibrated) | 0.515564 | 0.000000 |
| + isotonic | 0.515562 | 0.000000 |
| + Platt | 0.515564 | 0.000000 |

Calibration does not improve cross-dataset transfer, as expected from a monotonic transformation.

Recommended calibrator: isotonic — lower ECE and Brier than Platt, and cross-dataset AUC is essentially identical. The AUC delta of 3e-6 is a tie-creation artifact, not a detection change.

## Model-class comparison (v2 Path A)

All models trained on the same `train.parquet`, same preprocessor, same class-balancing intent. Only the classifier class differs.

| Model | Class | ECE | Brier | AUC | Prod-F1-opt threshold | Test F1 | Production precision | Production recall | Production F1 | TP/day | FP/day |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced_subsample (reference) | RF | 0.005069 | 0.007446 | 0.997524 | 1.000000 | 0.942711 | 0.787321 | 0.892713 | 0.836711 | 8927.126 | 2411.490 |
| lr | LogReg | 0.155300 | 0.098652 | 0.912542 | 0.988310 | 0.122387 | 1.000000 | 0.065182 | 0.122387 | 651.822 | 0.000 |
| hgb | HistGB | 0.011480 | 0.008501 | 0.999376 | 0.990083 | 0.925620 | 1.000000 | 0.861538 | 0.925620 | 8615.385 | 0.000 |
| xgb | XGBoost | 0.014963 | 0.009208 | 0.999273 | 0.974600 | 0.931430 | 1.000000 | 0.871660 | 0.931430 | 8716.599 | 0.000 |

### Why the "GBMs outperform RF" claim requires a caveat

At the raw production-F1-opt operating point (threshold 1.0 for RF, threshold 0.99738 for the calibrated RF), balanced_subsample achieves TP=2216, FP=4, TN=12424, FN=254 (raw threshold) / TP=2205, FP=3, TN=12425, FN=265 (calibrated threshold; indices 955, 2112, 8560). HGB and XGB both achieve TP=2153, FP=0. The entire production-precision difference (0.787 → 1.000) hinges on three to four test samples depending on which RF variant is measured. This is genuine — the GBMs are confident on the exact samples the RF is not — but it is also fragile.

Quantified fragility: at the 0.1% production base rate, 85% production precision tolerates exactly 1 additional false positive for HGB and XGB on the 12,428-row benign test set. At 1 additional FP, XGB's production precision falls to approximately 0.915 (still above threshold); at 2 additional FPs, it falls to approximately 0.844 — below the 85% enterprise gate. The RF baseline (balanced_subsample) at its own operating point already produces 3 FPs, which is 2 FPs over the 1-FP enterprise allowance — i.e., the RF does not pass the 85% gate at its operating point. The GBMs are the only models currently passing the gate, and they pass it with a 1-FP margin. The "0.93 vs 0.84 production F1" difference is therefore real but hinges on a 1-FP margin, i.e., roughly two additional false positives on the test set would erase the GBM's production precision advantage entirely. The genuine, sample-independent GBM advantage is AUC: 0.99938 (HGB) and 0.99927 (XGB) vs 0.99752 (RF), a ~0.2-AUC-point improvement that does not depend on any single sample.

Gate summary (from reports/fragility_analysis.json): at their production-F1-opt operating points, XGB and HGB both have 0 FPs and passes_85pct_gate: true with a 1-FP margin. The balanced_subsample RF baseline has 3 FPs and passes_85pct_gate: false — it is 2 FPs over the enterprise allowance at its operating point. This is a stronger statement than "below 85%": the RF's 78.7% production precision reflects a structural FP gap, not a near-miss. The GBMs are the only models that currently clear the enterprise threshold at their operating points, and they clear it with a fragile 1-FP margin.

### LogisticRegression at matched recall (fair comparison)

The prod-F1-opt criterion selects a degenerate threshold for LogisticRegression (recall 6.5%, production F1 0.122), so the fair comparison is at matched recall. At threshold 0.2978, LR achieves recall 0.8927 (matching RF's 0.893), test precision 0.4073, and production precision 0.0034 — 0.34%. This is 230x worse than RF's production precision at the same recall, and roughly 290 false positives for every true positive at production base rate. The result is unambiguous: the 7-feature problem is not linearly separable, and no amount of linear-model threshold tuning closes the gap. LR is retained as documented evidence that non-linearity is necessary; it is not a candidate for deployment under any threshold.

Cross-dataset:

| Model | Cross-dataset AUC | Cross-dataset recall | Cross-dataset precision | Cross-dataset MCC |
|---|---:|---:|---:|---:|
| balanced_subsample (reference) | 0.515564 | 0.000000 | 0.000000 | 0.000000 |
| lr | 0.596141 | 0.000377 | 0.094170 | -0.030414 |
| hgb | 0.591460 | 0.000862 | 0.657534 | 0.010122 |
| xgb | 0.617595 | 0.009316 | 0.816038 | 0.052845 |

Threshold brittleness (from `reports/threshold_brittleness.json`):

| Model | Unique test probabilities | F1-optimal threshold | F1 range in [opt-0.1, opt] | Flat interval width |
|---|---:|---:|---:|---:|
| baseline | 192 | 0.860000 | 0.001890 | 0.755833 |
| balanced_subsample | 192 | 0.690075 | 0.001896 | 0.754974 |
| lr | 13905 | 0.715827 | 0.045304 | 0.114102 |
| hgb | 1811 | 0.842721 | 0.001764 | 0.424670 |
| xgb | 2395 | 0.622742 | 0.005746 | 0.302199 |

Linear-model baseline: LogisticRegression reaches AUC 0.9125, MCC 0.627, and recall 0.851 but with precision 0.575 — a textbook linear-classifier signature on imbalanced data (high recall, low precision, no ability to exploit feature interactions). The 8.5-point AUC gap between LR and the tree models confirms that non-linearity is doing real work on this feature set; the 7 harmonized features are not linearly separable for attack detection. LR is retained as documented evidence that the problem requires a non-linear classifier; it is not a candidate for deployment.

Verdict: GBM models achieve the same AUC ceiling as RF (HGB 0.99938, XGB 0.99927 vs RF 0.99752 — the difference is ~0.2 AUC points), and substantially lower false-positive counts at their operating points (HGB/XGB FP=0 vs RF FP=4 on test). The "production F1 0.931 vs 0.837" difference is real but hinges on four test samples and should be treated as fragile. XGBoost is the recommended in-domain deployment candidate, contingent on the fragility caveat: the model's advantage over RF requires zero false positives to hold, and any real-world sample that produces 1–2 false positives would shrink the production F1 advantage to <2 points. Cross-dataset behavior is still broken for all model classes (AUC 0.51–0.62, recall <1%).
