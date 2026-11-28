# Path 3.1 behavioral feature expansion

## Scope and source re-extraction

Path 3.1 tests whether behavioral features recover the zero-shot transfer signal lost by the seven-feature schema. The base row sets are unchanged: CIC-2017 train/test, UNSW-NB15 `test_cross`, and the deduplicated CSE-2018 test split. Each row is enriched by joining on the seven harmonized features plus binary label. Remaining duplicate source keys are aggregated by median for numeric expansion columns.

CIC-IDS2017 was re-read from `bvsam/cic-ids-2017`, using the same eight machine-learning parquet files and the same 100,000-row seed-42 sample procedure. UNSW-NB15 uses the cached `lacg030175/UNSW-NB15` temporal train/test partitions. CSE-2018 uses the five cached official processed CSV prefixes from Chunk 2.1.

### New-feature alias map

| Harmonized expansion feature | CIC-IDS2017 | UNSW-NB15 | CSE-CIC-IDS2018 |
|---|---|---|---|
| `flow_iat_mean` | `Flow IAT Mean` | `Sintpkt` | `Flow IAT Mean` |
| `flow_iat_std` | `Flow IAT Std` | `Sjit` | `Flow IAT Std` |
| `fwd_iat_mean` | `Fwd IAT Mean` | `Dintpkt` | `Fwd IAT Mean` |
| `bwd_iat_mean` | `Bwd IAT Mean` | `djit` | `Bwd IAT Mean` |
| `syn_flag_count` | `SYN Flag Count` | `synack` proxy | `SYN Flag Cnt` |
| `fin_flag_count` | `FIN Flag Count` | `tcprtt` proxy | `FIN Flag Cnt` |
| `rst_flag_count` | `RST Flag Count` | `ackdat` proxy | `RST Flag Cnt` |
| `psh_flag_count` | `PSH Flag Count` | constant zero; no direct proxy | `PSH Flag Cnt` |
| `ack_flag_count` | `ACK Flag Count` | constant zero; no direct proxy | `ACK Flag Cnt` |
| `urg_flag_count` | `URG Flag Count` | constant zero; no direct proxy | `URG Flag Cnt` |
| `dst_port` audit column | `Destination Port` | absent; not used | `Dst Port` |

UNSW does not expose direct TCP flag counts. The substitution is explicit: `synack`, `tcprtt`, and `ackdat` are used as proxies for the SYN, FIN, and RST feature slots. PSH, ACK, and URG have no direct UNSW proxy and are set to constant zero. Port is extracted only for audit; it is not part of any model variant because the original seven-feature schema contains no port feature.

All new features had 0.0% missingness after joining on the target row sets. No feature crossed the 20% NaN stop threshold. The CIC source aggregation reduced 100,000 sampled rows to 74,487 unique seven-feature-plus-label keys, aggregating 25,513 remaining duplicates. The UNSW source aggregation produced 123,729 unique keys from 257,673 source rows, aggregating 133,944 duplicates; all 123,727 target rows joined successfully. The CSE source aggregation produced 515,314 unique keys and aggregated 484,674 duplicates; all 103,063 target rows joined successfully.

The complete runtime alias and join audit is in `reports/v4_p31_feature_alias_map.json`; variant row hashes and counts are in `data/processed/v4_p31/split_manifest_p31.json`.

## Variants and training

Each variant uses XGBoost with 100 rounds, learning rate 0.1, max depth 6, `scale_pos_weight=1.0`, random seed 42, and the same nonnegative log-scaled standardized preprocessing. The five variants are:

| Variant | Features | Purpose |
|---|---:|---|
| `v7` | 7 | Controlled seven-feature refit |
| `v7_iat` | 11 | Seven features plus four IAT statistics |
| `v7_flags` | 13 | Seven features plus six flag/proxy slots |
| `v7_iat_flags` | 17 | Seven features plus IAT and flags/proxies |
| `v7_no_port` | 7 | Negative control; port was never in v7 |

The committed v7 transfer reference used in Chunk 2.1 has `scale_pos_weight=5.0313`, whereas the Path 3.1 pre-registration specifies `scale_pos_weight=1.0`. The headline table therefore includes the committed reference row requested by the roadmap and a separately labelled controlled `v7_p31` refit. Marginal feature-group deltas use the controlled `v7_p31` row so that the added-feature comparison does not mix class weighting with feature expansion.

## Headline comparison

Recall values are measured at the actual operating threshold selected by the ROC sweep under each FPR budget. The requested FPR=0.01 column is shown as a percentage.

| Variant | n_features | In-domain CIC AUC | Cross UNSW AUC | Cross UNSW recall @ FPR=0.01 | Cross CSE AUC | Cross CSE recall @ FPR=0.01 |
|---|---:|---:|---:|---:|---:|---:|
| v7 committed reference | 7 | 0.9993 | 0.6176 | 2.34% | 0.6051 | 0.23% |
| v7_p31 controlled refit | 7 | 0.999242 | 0.515916 | 2.486% | 0.650520 | 0.234% |
| v7_iat | 11 | 0.999311 | 0.552095 | 2.368% | 0.519836 | 0.036% |
| v7_flags | 13 | 0.999360 | 0.503217 | 2.412% | 0.650119 | 0.301% |
| v7_iat_flags | 17 | 0.999337 | 0.434865 | 1.571% | 0.522146 | 0.099% |
| v7_no_port | 7 | 0.999242 | 0.515916 | 2.486% | 0.650520 | 0.234% |

The controlled `v7_no_port` result is exactly identical to controlled `v7_p31` on all three targets. This passes the no-port integrity condition: the AUC difference is 0.0 on CIC, UNSW, and CSE.

## Recall at all required FPR budgets

| Variant | Target | Recall @ FPR=0.001 | Recall @ FPR=0.01 | Recall @ FPR=0.05 |
|---|---|---:|---:|---:|
| v7_p31 | CIC | 93.320% | 98.624% | 99.676% |
| v7_iat | CIC | 95.142% | 98.785% | 99.717% |
| v7_flags | CIC | 94.656% | 98.907% | 99.676% |
| v7_iat_flags | CIC | 95.425% | 98.826% | 99.757% |
| v7_no_port | CIC | 93.320% | 98.624% | 99.676% |
| v7_p31 | UNSW | 0.138% | 2.486% | 6.864% |
| v7_iat | UNSW | 1.203% | 2.368% | 8.943% |
| v7_flags | UNSW | 0.851% | 2.412% | 6.652% |
| v7_iat_flags | UNSW | 1.126% | 1.571% | 8.846% |
| v7_no_port | UNSW | 0.138% | 2.486% | 6.864% |
| v7_p31 | CSE | 0.075% | 0.234% | 0.280% |
| v7_iat | CSE | 0.029% | 0.036% | 0.036% |
| v7_flags | CSE | 0.280% | 0.301% | 0.327% |
| v7_iat_flags | CSE | 0.086% | 0.099% | 0.132% |
| v7_no_port | CSE | 0.075% | 0.234% | 0.280% |

## Per-feature-group marginal contribution

Deltas are relative to the controlled `v7_p31` refit. Positive recall deltas are improvements in percentage points.

| Added group | Target | Δ AUC | Δ recall @ FPR=0.01 | In-domain production F1 |
|---|---|---:|---:|---:|
| IAT | CIC | +0.000069 | +0.16 pp | 0.9324 |
| IAT | UNSW | +0.036179 | −0.12 pp | — |
| IAT | CSE | −0.130684 | −0.20 pp | — |
| TCP flags/proxies | CIC | +0.000118 | +0.28 pp | 0.9310 |
| TCP flags/proxies | UNSW | −0.012699 | −0.07 pp | — |
| TCP flags/proxies | CSE | −0.000401 | +0.07 pp | — |
| IAT + TCP flags/proxies | CIC | +0.000095 | +0.20 pp | 0.9263 |
| IAT + TCP flags/proxies | UNSW | −0.081051 | −0.92 pp | — |
| IAT + TCP flags/proxies | CSE | −0.128374 | −0.13 pp | — |
| Port removal control | CIC/UNSW/CSE | 0.000000 | 0.00 pp | 0.9233 |

The best cross-target change is only +0.07 percentage points on CSE for the flags variant. No expansion variant improves cross-dataset recall at FPR=0.01 by the required 2 percentage points on either target. In-domain production F1 remains above 0.90 for all expanded variants, so the failure is due to lack of transfer gain rather than an in-domain quality collapse.

## Verdict

**Feature expansion fails**

No variant raises cross-dataset recall at FPR=0.01 by at least 2 percentage points on either UNSW-NB15 or CSE-2018. IAT features improve UNSW AUC but slightly reduce recall at the SOC-relevant FPR budget and substantially reduce CSE transfer. Flag/proxy features provide only a 0.07-point CSE recall increase and reduce UNSW AUC. The combined variant is worse on both transfer targets. The seven-feature schema is information-exhausted for this expansion set; further progress requires new data sources or fundamentally different architectures.

## Roadmap implication

If feature expansion fails, Path 1.1 (UI) proceeds with the current seven-feature capability envelope; Path 3.2 becomes lower priority. The UI should make the measured transfer ceiling and its FPR-budget dependence legible rather than imply that adding the tested IAT or flag groups solves cross-dataset generalization.

## Artifacts

- `src/prepare_data_v4_path3_p31.py`
- `src/train_v4_path3_p31.py`
- `reports/v4_p31_feature_alias_map.json`
- `data/processed/v4_p31/split_manifest_p31.json`
- `reports/train_log_v4_path3_p31.json`
- `reports/v4_p31_*_p31.json`
- `models/soc_model_xgb_*_p31.joblib`
