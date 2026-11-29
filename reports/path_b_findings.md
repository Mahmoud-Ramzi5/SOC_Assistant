# Path B findings: categorical and numeric expansion

## Executive summary

Path B tested two hypotheses — categorical feature harmonization and numeric feature expansion — to determine whether either could bridge the CIC↔UNSW cross-dataset gap. Both failed: categorical features are unusable due to asymmetric coverage (protocol 0%/0%, service 81%/40%, state 51%/99%), and numeric features actively degrade cross-dataset performance (AUC −0.056, recall −67%) while providing negligible in-domain benefit (+0.008 F1, within noise). The 7-feature schema from v1 remains the best cross-dataset signal available from these datasets.

## Categorical audit summary

From `reports/feature_audit.md`:

| Field | CIC coverage | UNSW coverage | Finding |
|---|---:|---:|---|
| Protocol | 0.00% | 0.00% | CIC source has no `Protocol` column. |
| Service | 80.98% | 40.38% | Asymmetric; approximately 60% of UNSW rows would be `UNKNOWN`. |
| State | 50.79% | 98.86% | Asymmetric; approximately 49% of CIC rows would be `UNKNOWN`. |

**Verdict: Low overlap.** Asymmetric coverage would teach the model to discriminate between datasets, not between benign and malicious traffic.

## Numeric expansion test summary

The v2b model uses the original seven features plus `flow_bytes_per_second`, `flow_packets_per_second`, and `packet_length_mean`, with median aggregation across rows sharing the original seven-feature tuple and label.

| Metric | Path A XGB (7 features) | v2b XGB (10 features, median-aggregated) | Delta |
|---|---:|---:|---:|
| In-domain AUC | 0.99927 | 0.99930 | +0.00002 |
| In-domain production F1 | 0.93143 | 0.93969 | +0.00826 |
| In-domain production precision | 1.00000 | 1.00000 | +0.00000 |
| In-domain production recall | 0.87166 | 0.88623 | +0.01457 |
| Cross-dataset AUC | 0.61759 | 0.56182 | -0.05578 |
| Cross-dataset recall | 0.93% | 0.26% | -0.67 pp |
| Cross-dataset precision | 0.81604 | 0.57143 | -0.24461 |
| Cross-dataset MCC | 0.05285 | 0.01101 | -0.04184 |

**Interpretation:** the in-domain improvement is within the 3–4 sample margin established in Path A; cross-dataset degradation is meaningful, with recall dropping by approximately 67%. Adding three features with derivation asymmetry (CICFlowMeter versus Argus/IXIA) gave the model more opportunities to memorize domain-specific quirks at the expense of cross-domain generalization.

## Leakage methodology finding

The leakage diagnostic demonstrates a subtle but important methodology issue: matching row counts after deduplication does not guarantee leakage-free train/test separation. Under 7-feature deduplication, 198,214 rows remain and 0 train/test tuples overlap. Under 10-feature deduplication, 199,676 rows remain (+1,462) but 442 train/test tuples overlap — because near-duplicate rows that differ only in microsecond-level rate values no longer collapse into one row, and the 80/20 split then distributes them across both halves. The row-count delta was only +0.7%, but the leakage was measurable.

The median-aggregation methodology (7-feature deduplication plus aggregation of the three new features by median) recovered zero-leakage training while preserving all source information. The diagnostic found 1,387 seven-feature tuples with more than one distinct new-feature signature; those nontrivial groups were aggregated by median across `flow_bytes_per_second`, `flow_packets_per_second`, and `packet_length_mean`. The full source grouping contained 14,235 seven-tuples with more than one source match, including groups whose new-feature values were identical after normalization; all were handled by the same median aggregation.

This finding generalizes: any future feature expansion on this project should deduplicate on the baseline feature key, aggregate new features per tuple, and validate train/test tuple overlap directly rather than relying on row-count comparison.

## Unit-check and aggregation report

From `data/processed/v2b/split_manifest.json`:

| Check | Result |
|---|---|
| UNSW `dur` unit | Seconds; median `0.004285` seconds, within the required 0.001–10 second range. No conversion applied. |
| CIC `Flow Bytes/s` infinities before handling | 61 |
| CIC `Flow Bytes/s` NaNs before handling | 49 |
| Infinity handling | Infinities replaced with NaN; downstream median aggregation and model imputer handle missing values. |
| Aggregation method | Median across 7-feature-identical source rows. |
| Seven-tuples with multiple source matches | 14,235 total; 1,387 had distinct new-feature signatures. |
| Train rows | 59,589 |
| Test rows | 14,898 |
| Cross-dataset rows | 123,727 |
| Maximum post-aggregation new-feature NaN rate | 0.0185% in train; below the 10% stop threshold. |

## Verdict

Numeric expansion fails (actively degrades cross-dataset performance): cross-dataset AUC decreases by 0.05578 (from 0.61759 to 0.56182), and cross-dataset recall drops by approximately 67% (0.93% to 0.26%). In-domain production F1 improves by only 0.00826, which is within the 3–4 sample margin established in Path A. The original three-option logic classed this as "neutral," but a 5.6-point AUC decrease with a two-thirds recall drop is an active degradation, not a non-finding. The correct interpretation is that the three new features (which have derivation asymmetry between CICFlowMeter and Argus/IXIA) gave the model more domain-specific signal to memorize and less transferable signal to generalize. Rate-based features add useful in-domain information but actively harm cross-dataset performance.

Rate-based features add useful in-domain signal but no transferable cross-dataset signal; their dataset-specific derivations amplify domain shift rather than improving portability.

## Recommendation for Path C

Path C (combined-data training) must not be the naive version. The v2b result demonstrates that adding CIC and UNSW rows to a single training set without explicit domain adaptation would likely produce the same failure mode: the model learns domain-specific quirks and the cross-dataset test reveals it. Viable Path C designs, in order of expected effort:

1. **Domain-adversarial training** — add a gradient-reversal layer that penalizes the model for being able to distinguish CIC from UNSW rows. This forces the feature representation toward domain invariance and is well-established in the domain-adaptation literature.
2. **Feature-invariant engineering** — identify the subset of features that CICFlowMeter and Argus compute identically, likely a subset of the seven existing features. Retrain on that reduced set. This trades in-domain AUC for cross-dataset AUC, which is a legitimate trade if the cross-dataset use case matters more.
3. **Few-shot fine-tuning** — train on CIC, then fine-tune on a small sample of labeled UNSW flows. This tests whether the gap is domain-wide or attack-family-specific.

The naive combined training (option 0) should not be pursued; the v2b evidence predicts it will fail.

## Appendix: feature list and sources

| Feature | CIC source | UNSW source / derivation |
|---|---|---|
| `flow_duration_seconds` | `Flow Duration / 1,000,000` | `dur` in seconds |
| `src_packets` | `Total Fwd Packets` | `Spkts` |
| `dst_packets` | `Total Backward Packets` | `Dpkts` |
| `src_bytes` | `Total Length of Fwd Packets` | `sbytes` |
| `dst_bytes` | `Total Length of Bwd Packets` | `dbytes` |
| `src_mean_packet_bytes` | `Fwd Packet Length Mean` | `smeansz` |
| `dst_mean_packet_bytes` | `Bwd Packet Length Mean` | `dmeansz` |
| `flow_bytes_per_second` | `Flow Bytes/s` | `rate` |
| `flow_packets_per_second` | `Flow Packets/s` | `(Spkts + Dpkts) / dur`; `dur == 0` → NaN |
| `packet_length_mean` | `Packet Length Mean` | `(sbytes + dbytes) / (Spkts + Dpkts)`; zero denominator → NaN |
