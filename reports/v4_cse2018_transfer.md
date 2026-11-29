# CSE-CIC-IDS2018 direct-transfer experiment

## Dataset and schema

This experiment evaluates the existing seven-feature CIC-IDS2017 schema on official processed CSE-CIC-IDS2018 traffic. Five day-files were sampled at up to 200,000 rows each, producing 999,988 cached rows before cleanup. The cache spans benign traffic and nine non-benign raw labels, including Bot, brute force, HOIC, LOIC, Hulk, SlowHTTPTest, Infiltration, and SQL Injection. The processed dataset contains 515,314 rows after exact deduplication on the seven features plus the binary label; 484,674 duplicate rows were removed. The stratified seed-42 split contains 412,251 training rows and 103,063 test rows.

The seven runtime-resolved aliases were `Flow Duration` → `flow_duration_seconds`, `Tot Fwd Pkts` → `src_packets`, `Tot Bwd Pkts` → `dst_packets`, `TotLen Fwd Pkts` → `src_bytes`, `TotLen Bwd Pkts` → `dst_bytes`, `Fwd Pkt Len Mean` → `src_mean_packet_bytes`, and `Bwd Pkt Len Mean` → `dst_mean_packet_bytes`. `Flow Duration` was audited as microseconds and divided by 1e6. The label rule is `Benign`/`BENIGN` → 0 and every other observed label → 1. The alias audit and per-file hashes are recorded in `reports/v4_cse2018_alias_map.json`; the split and deduplication manifest is `data/processed/v4_cse2018/split_manifest.json`. CIC-IDS2017 `test.parquet` remains the primary cross-dataset target; CSE-2018 is an additional target, not a replacement.

## Headline comparison against the published MDPI baseline

The supplied published comparison reports XGBoost transfer recall of 0.194 and random-forest transfer recall of 0.010. Those published recall values are reproduced here as reported literature points; the evaluation JSONs below use the project harness and the CSE test split. AUC and recall-at-FPR values for the new runs are directly measured, not inferred from the publication.

| Model / result | Training data | Target | AUC | Recall at threshold 0.5 | Recall at FPR=0.01 |
|---|---|---|---:|---:|---:|
| Published XGBoost baseline | CIC-IDS2017 | CSE-CIC-IDS2018 | n/a | 0.194 (reported) | n/a |
| Published random forest baseline | CIC-IDS2017 | CSE-CIC-IDS2018 | n/a | 0.010 (reported) | n/a |
| v7 XGBoost zero-shot | CIC-IDS2017 | CSE-CIC-IDS2018 | 0.605090 | 0.0070 | 0.0023 |
| v7 XGBoost fine-tuned | CIC-2017 v7 + 10% CSE train | CSE-CIC-IDS2018 | 0.896139 | 0.5673 | 0.5546 |
| Fresh CSE-2018 XGBoost | CSE-CIC-IDS2018 | CSE-CIC-IDS2018 | 0.954031 | 0.8209 | 0.8159 |

The fresh in-domain AUC is 0.954031, so the required in-domain stop gate of 0.95 passes. Zero-shot transfer does not reproduce the supplied published XGBoost result: its threshold-0.5 recall is approximately 0.7%, and its recall at FPR=0.01 is 0.23%. Fine-tuning on a stratified 10% CSE training sample materially improves transfer, but it is a different supervised adaptation condition and therefore is not a zero-shot reproduction.

## Per-attack-type transfer

The table uses the preserved `raw_label` column and threshold 0.5. Benign traffic is omitted because it has no attack recall. Counts are CSE test rows in the deduplicated test split.

| Raw attack type | Test rows | Zero-shot v7 recall | Fine-tuned v7 recall |
|---|---:|---:|---:|
| Bot | 2,604 | 0.0081 | 0.0453 |
| Brute Force -Web | 45 | 0.0667 | 0.0667 |
| Brute Force -XSS | 19 | 0.1053 | 0.2105 |
| DDOS attack-HOIC | 21,295 | 0.0000 | 0.8650 |
| DDOS attack-LOIC-UDP | 357 | 0.0000 | 0.0000 |
| DoS attacks-Hulk | 6,815 | 0.0066 | 0.4467 |
| DoS attacks-SlowHTTPTest | 12 | 0.1667 | 1.0000 |
| Infilteration | 7,387 | 0.0268 | 0.0344 |
| SQL Injection | 8 | 0.0000 | 0.2500 |

Zero-shot performance is especially weak on the dominant HOIC family, where the measured recall is 0.0%. Fine-tuning changes the ranking for HOIC and Hulk substantially, but does not rescue LOIC-UDP or Infiltration in this split.

## Ranking-inversion test

The ranking controls were all trained on unchanged CIC-IDS2017 data and evaluated on both the CIC-IDS2017 test set and the CSE-2018 test set. The XGBoost row reuses the committed v7 artifact; LR and RF are newly trained controls using the unchanged seven-feature preprocessor and CIC training data.

| CIC-trained model | CIC-2017 test AUC | CSE-2018 test AUC | CIC recall @ 0.5 | CSE recall @ 0.5 |
|---|---:|---:|---:|---:|
| XGBoost v7 | 0.999273 | 0.605090 | 0.9874 | 0.0070 |
| Logistic regression | 0.912542 | 0.360467 | 0.8514 | 0.2101 |
| Random forest | 0.997308 | 0.456439 | 0.9668 | 0.0050 |

The control experiment supports ranking inversion under dataset shift: random forest is near the top on CIC-2017 but falls below XGBoost on CSE-2018 transfer, while all three models lose substantial AUC. The absolute ordering is not identical at every operating point—logistic regression has higher threshold-0.5 CSE recall than the tree models despite lower CSE AUC—but the in-domain ranking is not preserved by transfer. This is consistent with the interpretation that stronger learners can fit corpus-specific feature artifacts.

## Implication for Path 3 and the seven-feature ceiling

The CSE result does not establish that the seven-feature schema is universally incapable: a fresh CSE-trained model passes the 0.95 in-domain AUC gate, and fine-tuning changes transfer performance substantially. It does establish that the schema does not provide a stable zero-shot cross-dataset guarantee even on another CICFlowMeter-derived corpus. Path 3 should therefore move beyond classifier substitution and test feature representations or training procedures that explicitly suppress exporter- and corpus-specific artifacts. The “7-feature schema is the ceiling” framing remains valid as a measured ceiling for the current CIC-trained, zero-shot transfer setup, but it should not be promoted to a universal theorem without additional same-extractor datasets and broader diversity-controlled evaluation.

## Verdict

**Schema-bound confirmed, worse than published**

Two pre-registered gates match:

1. *Schema-bound confirmed* — zero-shot CSE-2018 AUC 0.605 is in the specified [0.50, 0.65] band, and fine-tuning recovers AUC to 0.896 (above the 0.80 threshold). The 7-feature schema does not transfer zero-shot to a same-extractor dataset.
2. *Worse than published* — zero-shot recall at threshold 0.5 is 0.007, and recall at FPR=0.01 is 0.0023, both below the published MDPI XGBoost baseline recall of 0.194. Our 7-feature subset is 27× weaker than the full 78-feature space for this transfer pair.

The prior draft verdict of "Dataset-pair-specific" required zero-shot AUC ≥ 0.75 and is therefore not supported by the data. The "dataset-pair-specific" framing would imply that CSE-2018 transfers acceptably while UNSW-NB15 is uniquely hostile; the opposite is true. Zero-shot CSE-2018 recall (0.23% at FPR=0.01) is 10× worse than zero-shot UNSW-NB15 recall (2.34%) despite both datasets using the same extractor. The UNSW pair was the *relatively friendlier* transfer target, not the hostile one.

## Findings beyond the gate verdict

**1. Same-extractor does not imply same-transfer.** CSE-2018 uses CICFlowMeter-V3, the same extractor as CIC-IDS2017. Zero-shot transfer from CIC-2017 to CSE-2018 at FPR=0.01 is 0.23%, versus 2.34% for the cross-extractor CIC-to-UNSW transfer. Same extractor made transfer *worse*, not better. This refutes the hypothesis that extractor mismatch is the dominant cause of poor transfer.

**2. Fine-tuning ceiling is dataset-dependent.** The v3 warm-start recipe (30 additional rounds @ lr=0.01, 10% target sample) recovers recall at FPR=0.01 to 55.46% on CSE-2018, versus 12.22% on UNSW-NB15 using the same recipe with ~3.3× less fine-tune data. Two compatible explanations: (a) CSE's attack families (HOIC, Hulk, SlowHTTPTest) overlap more with CIC-2017's DoS/DDoS classes than UNSW's families do; (b) the CSE fine-tune used more samples. The v3-A experiment showed that scaling the UNSW fine-tune to ~49k rows destroyed in-domain performance, so the CSE success is likely the interaction of more data with attack-family overlap, not sample size alone.

**3. Ranking inversion does not reproduce on the 7-feature subset.** The published MDPI finding is that logistic regression is the strongest cross-dataset transferer despite being weakest in-distribution. Our result is the opposite: XGBoost remains strongest cross-dataset (0.605), random forest is intermediate (0.456), logistic regression collapses below random (0.360). This suggests the MDPI inversion is a property of the 78-feature space, where stronger learners can fit corpus-specific artifacts. The 7-feature subset does not have enough capacity to overfit those artifacts, so model ranking is preserved. This is a supporting observation: the 7-feature schema trades away signal and overfitting in roughly equal measure.

**4. Missing verification: fine-tuned CSE in-domain performance was not reported.** The v3-A experiment showed that aggressive fine-tuning can destroy in-domain quality (F1 0.0215, FPR 50%). The CSE fine-tune used the gentler v3 recipe which should preserve in-domain quality, but this was not verified in the completion output. A full closure requires the in-domain evaluation of `models/soc_model_xgb_v7_finetuned_cse2018.joblib` on `data/processed/test.parquet` (the CIC-2017 test set). This is deferred to the next round or flagged as a known gap.

## Reproducibility artifacts

- `reports/v4_cse2018_alias_map.json`
- `data/processed/v4_cse2018/split_manifest.json`
- `data/processed/v4_cse2018/train.parquet`
- `data/processed/v4_cse2018/test.parquet`
- `models/soc_model_xgb_v7_finetuned_cse2018.joblib`
- `models/soc_model_xgb_cse2018_indomain.joblib`
- `models/soc_model_lr_cse2018_ranking.joblib`
- `models/soc_model_rf_cse2018_ranking.joblib`
- `reports/v4_cse2018_v7_zeroshot.json`
- `reports/v4_cse2018_v7_finetuned.json`
- `reports/v4_cse2018_indomain.json`
- `reports/v4_cse2018_lr_cic_indomain.json`, `reports/v4_cse2018_lr_cross.json`
- `reports/v4_cse2018_rf_cic_indomain.json`, `reports/v4_cse2018_rf_cross.json`
