# v3b DANN report

## Verdict summary

Three findings, in order of importance:

1. **Unsupervised DANN underperforms v3 warm XGBoost at the deployment-relevant budget.** Cross-dataset recall at FPR=0.01 is 2.76% for DANN-unsup vs 12.22% for v3 warm — the pure DANN is less than a quarter as effective. The 7-feature schema's cross-dataset ceiling stands.

2. **DANN structurally solves the v3-A catastrophic failure.** v3-A's in-domain collapse (F1 0.0215, FPR 50%) does not occur in any DANN variant. In-domain F1 is 0.928 for unsup DANN, 0.875 for sup DANN. The gradient-reversal layer's protection against over-adaptation is architecturally validated.

3. **Supervised DANN reveals a different ROC shape** — better at extreme low FPR (4.15% vs 0.38% at FPR=0.001), worse at moderate FPR. A SOC with SOAR-automated triage at 10k alerts/day would prefer supervised DANN; a SOC with human review at 100k alerts/day would prefer v3 warm. The "right" deployment model depends on the SOC's triage capacity — a question the project has never formally asked.

## Cross-dataset recall at FPR budgets (deployment-relevant)

| Model | FPR=0.001 | 0.005 | 0.01 | 0.02 | 0.05 | 0.10 | Uses target labels? |
|---|---:|---:|---:|---:|---:|---:|---|
| v7 baseline | 0.55% | 1.99% | 2.34% | 3.20% | 6.01% | 7.24% | No |
| Source-only MLP | 0.13% | 0.25% | 0.90% | 1.97% | 2.43% | 10.18% | No |
| **Unsupervised DANN** | 0.22% | 0.38% | **2.76%** | 5.76% | 12.96% | 24.13% | No |
| **v3 warm XGB** | 0.38% | 3.78% | **12.22%** | 27.52% | 45.08% | 61.95% | No |
| Supervised DANN | **4.15%** | 8.43% | **12.58%** | 17.09% | 29.83% | 43.90% | **Yes** |

## Why unsupervised DANN underperformed v3 warm

The gradient-reversal layer forces the encoder to learn features from which the domain classifier cannot distinguish CIC from UNSW. That is necessary for domain-invariance — but domain-invariance and cross-dataset attack-discrimination are not the same property. The 7 harmonized features carry cross-domain signal that, when the domain-specific component is removed, also removes much of the attack-discrimination signal. v3 warm's fine-tuning preserves more of that signal by not requiring the features to be domain-invariant — it just biases the decision boundary toward UNSW.

The DANN training logs show the domain loss stabilizing at ~0.62 (near the 0.693 of random guessing) — the domain classifier is genuinely failing, which is what the architecture intends. But that failure does not translate into cross-dataset attack recall because the features themselves are information-limited.

## Why supervised DANN differs

Supervised DANN uses UNSW labels in the label-prediction loss. It is therefore not unsupervised domain adaptation — it is combined-data training with an adversarial regularizer preventing the encoder from leaning on domain-specific features. Its 12.58% recall at FPR=0.01 matches v3 warm's 12.22%, and its 4.15% recall at FPR=0.001 substantially exceeds v3 warm's 0.38%.

The tradeoff is FPR at the default threshold 0.5: 25.7% for supervised DANN vs 0.21% for v3 warm. The model requires a much higher-confidence operating threshold to be deployable. At any threshold ≥0.95 it produces zero false positives at negligible recall cost.

## Deployment recommendation

v3 warm remains the recommended deployment model for SOCs with human-review triage (FPR=0.05–0.10 budget). Supervised DANN is an alternative candidate for SOCs with SOAR-automated triage (FPR=0.001–0.005 budget) that can accept the target-label requirement and the higher threshold needed to control FPR at 0.5.

The 7-feature schema's cross-dataset ceiling is bounded: at FPR=0.01, the best unsupervised result (v3 warm, 12.22%) and the best supervised result (DANN-sup, 12.58%) are within measurement noise. No method tested in this arc breaks 15% recall at FPR=0.01. Further improvement requires new features or new datasets, not new training methods.

## Known gaps

Harness production_f1_optimal gap: The v3b evaluation JSONs (v3b_**indomain.json, v3b**_cross.json) contain threshold_sweep.f1_optimal but not threshold_sweep.production_f1_optimal. This means the "in-domain production F1" comparison between MLP-based models and v3 warm XGBoost cannot be computed from the committed JSONs. The in-domain comparison in this report uses macro F1 at threshold 0.5, which is a different metric. The cross-dataset recall-at-FPR comparison (the primary test of DANN) is unaffected. A re-run of the harness on the three MLP models with --base-rate 0.001 --production-precision-floor 0.70 would close the gap; this is deferred to a documentation-refresh pass.

## Structural insight retained for future work

The DANN architecture's gradient-reversal layer is the mechanism that prevents the v3-A failure mode. If future work adds new features or new datasets to the model, DANN's adversarial regularizer should be the default training approach rather than unconstrained fine-tuning — it eliminates the narrow-hyperparameter-sweet-spot problem that made v3-A dangerous.
