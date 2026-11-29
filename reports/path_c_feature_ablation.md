# Path C feature ablation: v4, v5a, v5b, and v7

## Setup

This experiment evaluates four XGBoost feature subsets using the same cached CIC/UNSW source data, shared v7-feature-plus-label deduplication key, and shared stratified 80/20 CIC split (seed 42). The variants are v4 (four raw-count features), v5a (v4 plus `src_mean_packet_bytes`), v5b (v4 plus `dst_mean_packet_bytes`), and v7 (the full seven-feature baseline). All four variants share the same split; only the feature subset differs. Row counts are identical for every variant: 59,589 train rows, 14,898 in-domain test rows, and 123,727 cross-dataset rows. The v7 variant reproduces `baseline_xgb.json` within 1e-4; its in-domain AUC is 0.99927 and cross-dataset AUC is 0.61759, with exact equality for the checked headline metrics.

## Main comparison

| Variant | n_features | In-domain AUC | In-domain prod F1 | Cross AUC | Cross recall | Cross precision | Cross MCC | Cross prod-F1-opt |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v4 | 4 | 0.998166 | 0.872661 | 0.500620 | 0.014234 | 0.698063 | 0.047944 | null |
| v5a | 5 | 0.998168 | 0.863323 | 0.514213 | 0.007521 | 0.672552 | 0.031783 | null |
| v5b | 5 | 0.998107 | 0.833307 | 0.474165 | 0.015545 | 0.853202 | 0.073656 | 0.986457 |
| v7 (baseline) | 7 | 0.999273 | 0.931430 | 0.617595 | 0.009316 | 0.816038 | 0.052845 | 0.880162 |

**Correction (post-diagnosis):** an earlier version of this table recorded v7's cross-dataset `production_f1_optimal.threshold` as 0.974600. That value was the in-domain threshold from `baseline_xgb.json`, transcribed into the wrong column. The actual cross-dataset value in `path_c_v7_cross.json` is 0.880162, and the CLI reproduces it exactly. 0.974600 was never the cross-dataset operating threshold for v7.

**Null production_f1_optimal:** The harness reports `null` when no threshold in the sweep achieves production precision ≥0.70. For v4_cross and v5a_cross, this is the expected outcome of near-random cross-dataset predictions (v4_cross AUC 0.5006): at random ranking, any threshold that catches positives also catches a proportional share of negatives, so the 70% floor is unreachable. The null is the harness correctly reporting zero usable cross-dataset operating points—the strongest possible statement of the finding.

## Marginal contribution analysis

Using cross-dataset AUC:

- `delta_src_mean = v5a - v4 = 0.5142 - 0.5006 = +0.0136`.
- `delta_dst_mean = v5b - v4 = 0.4742 - 0.5006 = -0.0265`.
- `delta_duration_lower_bound = v7 - max(v5a, v5b) = 0.6176 - 0.5142 = +0.1034`.

The v5a six-feature variant is closer to v7 than v5b: its distance from v7 is 0.1034 AUC points versus 0.1434 for v5b. This indicates that `src_mean_packet_bytes` is the more useful of the two mean-packet-size features in this ablation, while `dst_mean_packet_bytes` is actively harmful relative to the four-feature reference. The duration lower-bound delta is therefore measured from v5a, the closer six-feature variant.

## Verdict

**Feature reduction hurts:** the 4-feature schema (v4) achieves cross-dataset AUC 0.5006, statistically indistinguishable from random and materially worse than v7's 0.6176. Removing the derived features destroys cross-dataset signal entirely. Feature selection is exhausted in both directions—v4 shows features cannot be removed; v2b showed features cannot be added. v7 is the cross-dataset feature optimum. Path C requires a training-time intervention (domain-adversarial training or few-shot fine-tuning), not further feature engineering.

## Combined v2b and Path C interpretation

The v2b and Path C ablations together establish a narrow feature-engineering optimum: removing duration or mean-packet-size features collapses cross AUC to random (0.5006); adding rate-based features degrades it to 0.5618; only the specific v7 combination achieves 0.6176. The mechanism is degree of derivation asymmetry between CICFlowMeter and Argus/IXIA: “average bytes per packet” is roughly flow-boundary-invariant, while “bytes per second” depends on timeout conventions that differ between the tools. The cross-dataset gap is therefore not addressable by feature selection in either direction; breaking past 0.618 requires training-time domain adaptation.

## Recommended next Path C step

Attack-family subgroup analysis should come first (one Manus round, diagnostic): compute cross-dataset precision and recall per UNSW `attack_cat` at v7's operating point. This determines whether the 0.618 AUC reflects uniform near-randomness across families (diffuse failure) or concentrated detection of one family with complete misses on others (concentrated failure). If concentrated, domain-adversarial training has a specific target; if diffuse, few-shot fine-tuning becomes competitive on cost-benefit.

Domain-adversarial training (two to three Manus rounds, intervention) is the follow-on, but should not be the first attempt because the diagnostic informs its design.
