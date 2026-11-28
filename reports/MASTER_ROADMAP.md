# Master roadmap: three paths to a legible capability envelope

## Framing

The project has produced a measured capability envelope rather than a deployable detector: v3 warm XGBoost achieves 12.22% cross-dataset recall at FPR=0.01, no method tested breaks 15%, and the 7-feature schema is the binding constraint. The next three paths each test a different explanation for that ceiling.

The current evidence is specific. On the existing CIC-to-UNSW transfer task, v3 warm reaches cross-dataset AUC 0.8932 and 12.22% recall at FPR=0.01. Unsupervised DANN reaches 2.76% at that budget, while supervised DANN reaches 12.58% but uses UNSW labels. The DANN experiment also shows that gradient reversal prevents the v3-A catastrophic in-domain collapse, but domain invariance alone does not recover cross-dataset attack discrimination. These are project measurements from `reports/v3b_recall_budget.json` and `reports/v3b_dann_report.md`, not claims about all IDS datasets.

The roadmap therefore separates three questions. Path 2 asks whether the apparent ceiling is caused by dataset choice and can be tested with a same-extractor corpus or controlled dataset diversity. Path 1 makes the measured envelope legible to an analyst without pretending that a visualization improves detector recall. Path 3 asks whether the seven features omit behavioral or provenance signals that are necessary for transfer.

## Sequencing rationale

Path 2 Chunk 1 → Path 1 (3 chunks) → Path 3 (3 chunks) → Path 2 Chunks 2-3 → Path 3 Chunk 3.

This order is based on information-gain-per-round, not logical dependency. The first same-extractor transfer test is the cheapest way to distinguish a schema-bound result from a dataset-bound result. The UI path can then expose the existing capability envelope while the evidence is still changing. Feature expansion follows because it can test whether the observed failure is caused by missing behavior or exporter semantics. Corrected labels and diversity-controlled evaluation come after the first new-dataset result because they are most useful when there is an observed transfer contrast to explain. The final expanded-feature DANN run is reserved for the point at which the feature space has changed enough that domain-adversarial training is testing a new hypothesis rather than repeating the v3b result.

Every chunk must preserve the existing evaluation discipline: held-out data, explicit dataset provenance, recall at fixed FPR budgets `[0.001, 0.005, 0.01, 0.02, 0.05, 0.10]`, ROC AUC, PR AUC, per-family AUC, threshold-0.5 confusion matrices, calibration metrics where probabilities are presented, and SHA-256 references to input and output artifacts. No chunk may replace cross-dataset testing with a random split.

## Path 2 — New datasets

### Strategic question

**Schema-bound vs dataset-bound ceiling.** Testable by cross-dataset transfer to a same-extractor dataset. CSE-CIC-IDS2018 is the first candidate because its official documentation identifies CICFlowMeter-V3 as the feature extractor and provides raw PCAPs, logs, flow CSVs, attack scenarios, and flow-labeling rules [3]. It is not automatically a clean match: its capture design, attack mix, dates, and traffic composition differ from CIC-IDS2017. “Same extractor” reduces one source of semantic mismatch; it does not eliminate dataset shift.

### Chunk 2.1 — CSE-CIC-IDS2018 direct transfer

**Dataset.** Use the official CSE-CIC-IDS2018 release, retaining raw PCAP and flow-CSV provenance rather than relying only on a third-party repackage. Record the official scenario/day, machine role, extractor version, raw-file SHA-256, and whether each row came from CICFlowMeter output. The official documentation describes seven attack scenarios, a 50-machine attacking infrastructure, a 420-machine/30-server victim organization, more than 80 extracted traffic features, and labels assigned using attack schedule plus source/destination IPs, ports, and protocol [3].

**Experiments.**

1. Reproduce the current seven-feature harmonizer on CSE-CIC-IDS2018. Do not silently substitute similarly named columns. Record unit conversions, missingness, clipping, and any field whose semantics differ from CIC-IDS2017.
2. Train the committed v7 XGBoost source-only model on the existing CIC-IDS2017 train split and evaluate directly on CSE-CIC-IDS2018.
3. Train a source-only MLP control, unsupervised DANN, supervised DANN, and v3-style warm XGBoost only when the protocol explicitly permits labels from the new dataset. Keep the supervised result separate from unsupervised adaptation.
4. Run a same-extractor reverse test where feasible: train on CSE-CIC-IDS2018 and evaluate on the held-out CIC-IDS2017 test set. This guards against drawing a one-way conclusion from only CIC-to-CSE transfer.
5. Stratify results by attack family and by capture day/scenario. Report family label crosswalks rather than assuming that equal names imply equal semantics.

**Metrics.** Report ROC AUC, PR AUC, recall at each fixed FPR budget, per-family AUC, recall at FPR=0.001 and 0.01, threshold-0.5 confusion matrices, Brier score, ECE, and operating-point precision at the project base rate of 0.001. Also report row counts, attack prevalence, missingness, duplicate counts, raw-file hashes, and inference latency after preprocessing. The primary success table is recall at FPR=0.01; AUC is supporting evidence, not the deployment metric.

**Prediction.** If the seven-feature source-only model transfers materially better to CSE-CIC-IDS2018 than to UNSW, the current result is more dataset-bound than schema-bound and Path 2 becomes the dominant explanation. If transfer remains near-random despite the same extractor, the evidence shifts toward a schema or semantic limitation. A useful preregistered signal is at least 15% recall at FPR=0.01 or AUC ≥0.75 without an in-domain F1 drop greater than 0.03. These are decision thresholds, not claims of statistical significance.

**Sources.** Official CSE/CIC documentation is the provenance authority [3]. The 2025 Electronics study is a peer-reviewed cross-dataset reference that tests an IDS across ISCX 2012 and CIC-IDS2017, but its reported performance is method- and benchmark-specific and should not be treated as a universal ceiling [1].

### Chunk 2.2 — LycoS-IDS2017 corrected labels

**Strategic question.** Is part of the ceiling caused by noisy or inconsistent labels rather than feature semantics?

**Dataset and label protocol.** Obtain the approved LycoS-IDS2017 corrected-label release and preserve both the original and corrected labels. Before training, publish a label-diff manifest containing row identifiers, original label, corrected label, attack family, correction reason, and source-file hash. Define a deterministic mapping to the project binary label and a family-level mapping. No corrected label may be used in a test set unless the correction rules and the rows changed are frozen before model evaluation.

**Experiments.** Evaluate the existing v7 warm model and source-only v7 model against original and corrected labels on identical row sets. Train a corrected-label source model only after this read-only audit. Compare: original-label training/original-label test; corrected-label training/corrected-label test; original training/corrected test; and corrected training/original test. Keep a row-level overlap check and report whether corrections cluster by attack family, capture day, or exporter.

**Metrics.** Use label agreement, changed-row rate, family confusion, ROC AUC, PR AUC, recall at fixed FPR, and per-family AUC. The important comparison is whether corrections change the low-FPR left edge rather than only threshold-0.5 F1. Report confidence intervals by bootstrap over flows and, where possible, by capture group to avoid overstating precision from correlated rows.

**Prediction.** If corrected labels lift recall at FPR=0.01 by at least 5 percentage points without changing the feature schema, label quality is a material contributor. If the lift is below 2 points and the cross-dataset gap remains, label correction is not the main bottleneck. If corrected labels alter the ranking of families but not aggregate recall, retain the correction as a data-quality requirement but do not treat it as a detector breakthrough.

### Chunk 2.3 — Diversity-controlled evaluation (Vendi Score + JS divergence)

**Strategic question.** Are the current datasets too redundant or too narrow to reveal the true capability envelope?

**Design.** Compute a diversity profile for each candidate training and evaluation corpus. Use Vendi Score on standardized, capped feature representations to estimate sample diversity, and Jensen–Shannon divergence between source and target feature distributions to quantify distributional separation. Report the representation and binning/kernel choices because both metrics are definition-dependent. Compute the metrics globally and by attack family, capture day, exporter, and scenario.

**Experiments.** Construct evaluation cohorts matched on attack prevalence but varied on diversity. Compare low-diversity and high-diversity source subsets at fixed row counts. Train the same v7 and DANN controls across cohorts. Do not select a favorable cohort after inspecting performance; pre-register the cohort rules and retain all cohort results.

**Metrics and prediction.** Measure Spearman correlation between diversity/distance statistics and transfer recall at FPR=0.01 across cohorts. A useful explanatory result is a stable relationship with absolute correlation at least 0.4 across leave-one-cohort-out checks, not a single post-hoc correlation. If diversity changes without changing transfer, the project should stop treating corpus size as a proxy for coverage. If diversity predicts transfer only within one exporter or family, use it as a stratification variable rather than a global quality score.

## Path 1 — UI/UX

Path 1 is an observability and decision-support path, not a claim that interface work improves detector ROC. It should expose uncertainty, base-rate effects, and operating-point tradeoffs so that analysts can see what the detector can and cannot do.

### Chunk 1.1 — Operating-point explorer

Build an interactive explorer around the committed recall-at-FPR artifacts. The primary control is a target FPR budget, with threshold, recall, precision at the evaluation prevalence, production-base-rate precision, alerts/day, TP/day, and FP/day shown together. Include ROC and precision–recall views, a model-comparison overlay, per-family slices, and an explicit distinction between test precision and production-base-rate precision.

The interaction should follow Shneiderman’s “overview first, zoom and filter, then details on demand” principle [5]. The overview is the full ROC/PR envelope; zooming selects the low-FPR region; filtering selects model, dataset, family, or operating budget; details-on-demand expose threshold provenance, row counts, and SHA-256 references. Preserve history and export for analyst review. The UI must make it difficult to confuse a threshold-0.5 metric with a production operating point.

**Acceptance measures.** A user can reproduce every number in `reports/v3b_recall_budget.json` from the UI, export a selected operating point with model/data hashes, and identify the difference between 2.76% and 12.22% recall at FPR=0.01 without reading source code. The chunk is successful if independent users can complete these tasks with no arithmetic discrepancies; it does not claim a change in detector performance.

### Chunk 1.2 — Confidence visualization with calibrated trust

Show raw model score, calibrated probability when a valid calibrator exists, calibration method, calibration data provenance, and the operating threshold as separate fields. Use reliability diagrams, Brier score, ECE, score histograms, and uncertainty intervals where resampling supports them. Do not render an uncalibrated tree vote or neural sigmoid as a literal probability of attack without a visible qualification.

The CORTEX framework is a useful preprint design reference for role-sensitive explanation depth, provenance, feedback, and trust calibration in SOCs [6]. The ACM alert-fatigue survey supports treating triage load, alert volume, automation, augmentation, and human–AI collaboration as first-class operational concerns rather than afterthoughts [7]. These sources motivate the interface, but neither establishes a universal trust score or an analyst capacity threshold.

**Acceptance measures.** Every displayed probability has a visible provenance chain; calibrated and raw scores cannot be mistaken for the same quantity; and the UI shows when a model lacks the `production_f1_optimal` harness output. Evaluate comprehension, calibration of analyst confidence, time to identify an operating-point limitation, and false escalation rate in a task study.

### Chunk 1.3 — Spatial SOC workspace

Create a spatial workspace that connects the alert queue to flow details, timelines, attack-family context, model evidence, and provenance. The default layout should support a high-level queue view, an incident timeline, and a detail pane. Expert layers may add feature attributions, model version, training domain, exporter provenance, and attack-graph overlays. Role and incident severity should control progressive disclosure rather than forcing every analyst to inspect every explanation.

Use CORTEX as a conceptual guide for adaptive explanation and provenance [6], Shneiderman for overview/zoom/filter/details interaction [5], and the alert-fatigue survey for workload and human–AI framing [7]. The workspace must not imply causal certainty from feature importance alone.

**Acceptance measures.** Measure time-to-triage, false-positive dismissal accuracy, escalation accuracy, number of context switches, cognitive-load proxy, and confidence calibration. Compare the workspace with the existing list-only view. A UI win is a measurable reduction in triage time or error at equal evidence quality; higher engagement alone is not a success criterion.

## Path 3 — New features

### Chunk 3.1 — Behavioral feature expansion (IAT + TCP flags + port-removal test)

Add behavioral features that are closer to flow dynamics than the current seven aggregate fields. The first controlled set is inter-arrival-time statistics, TCP flag counts and transitions, and a port-removal ablation. For each feature, specify units, directionality, flow boundary, missing-value behavior, and whether it depends on exporter-specific heuristics.

Run four preregistered variants: current seven features; seven plus IAT; seven plus TCP flags; and seven plus IAT plus flags. Then remove ports or port-derived information entirely and rerun. Preserve the same train/test rows and evaluate both within-domain and cross-domain. Use feature-group ablation, not one-at-a-time cherry-picking, and report correlations with dataset identity.

**Metrics.** Require ROC AUC, PR AUC, recall at fixed FPR, per-family AUC, production-base-rate precision, missingness, feature extraction cost, and in-domain F1. A feature group is provisionally useful if it raises cross-dataset recall at FPR=0.01 by at least 5 percentage points or raises cross AUC by at least 0.02 while reducing in-domain F1 by no more than 0.03.

**Prediction.** IAT and flags may recover behavior that aggregate packet counts and byte means cannot express. The port-removal test distinguishes security signal from dataset-specific addressing conventions. A result that improves in-domain metrics but worsens cross-domain metrics is evidence of domain memorization, not feature success.

### Chunk 3.2 — Flow-exporter-aware feature engineering

Treat exporter provenance as a modeled variable and a data-quality control. The flow-exporter study reports that exporter-associated transfer behavior can dominate cross-dataset performance, especially for CICFlowMeter-sourced pairs, and cautions that exporter identity is confounded with dataset identity [8]. It also describes directionality problems around CICFlowMeter SYN/ACK heuristics and recommends caution when interpreting feature semantics across exporters.

Create an exporter-aware feature dictionary with source field, target field, units, direction convention, aggregation window, missingness rule, and semantic confidence. Add provenance columns to manifests, not necessarily to the detector. Validate TCP directionality against raw PCAP or exporter documentation where possible. Run canonicalization and exporter-stratified evaluation before allowing a provenance feature into the classifier.

**Experiments.** Compare a pooled model, an exporter-stratified model, and a provenance-aware model. Evaluate leave-one-exporter-out and leave-one-dataset-out transfer. Include a negative control in which exporter identity is shuffled within dataset so that any apparent gain from provenance can be distinguished from leakage.

**Metrics and prediction.** Report transfer recall, AUC, per-family results, exporter-stratified confusion matrices, feature missingness, extraction latency, and domain-classifier accuracy. If provenance-aware evaluation explains most of the current gap, the correct intervention is exporter-aware canonicalization and validation, not simply adding exporter identity as a feature. If the gap survives semantic validation, proceed to expanded behavioral features and only then to DANN.

### Chunk 3.3 — DANN on the expanded feature set

Repeat the v3b architecture after the feature and exporter work, not before. Keep the encoder hidden dimensions `(64, 32)`, BCE label/domain losses, Adam learning rate `1e-3`, mixed source/target batches, GRL lambda schedule `2/(1+exp(-10p))-1`, and the source-only, unsupervised-DANN, and supervised-DANN controls. The expanded-feature experiment must use a new artifact suffix and a new evaluation manifest.

**Experiments.** Train source-only MLP, unsupervised DANN, and supervised DANN on the same expanded feature manifest. Compare against current v3 warm XGBoost and the best exporter-aware non-DANN model. Repeat the GRL gradient sign and non-zero magnitude sanity check. Include a domain-classifier diagnostic and record whether domain loss approaches random-guessing behavior without destroying source validation performance.

**Metrics.** Use the fixed FPR budgets, cross AUC and PR AUC, per-family AUC, production-base-rate precision, in-domain F1, calibration, inference cost, and feature extraction cost. The primary claim must be tied to the low-FPR left edge. A higher AUC without better recall at FPR=0.01 is not sufficient.

**Prediction.** Expanded features create a legitimate new chance for DANN to work because the encoder is no longer asked to make the original seven features simultaneously domain-invariant and attack-discriminative. If DANN still fails to exceed the best non-DANN model at FPR=0.01, the evidence supports closing the training-method path and investing in new data or labels.

## Dependency map

```text
Path 2.1: CSE-CIC-IDS2018 direct transfer
        |
        +--> Path 1.1: operating-point explorer
        |       |
        |       +--> Path 1.2: calibrated trust visualization
        |               |
        |               +--> Path 1.3: spatial SOC workspace
        |
        +--> Path 3.1: IAT + TCP flags + port-removal ablation
                |
                +--> Path 3.2: exporter-aware feature engineering
                        |
                        +--> Path 2.2: LycoS corrected-label audit
                                |
                                +--> Path 2.3: Vendi + JS diversity evaluation
                                        |
                                        +--> Path 3.3: DANN on expanded features
```

The diagram represents the planned information order, not a hard software dependency. Path 1 can prototype against existing v3b artifacts while Path 2.1 is running. Path 2.2 and 2.3 are placed after the first new-dataset result because their interpretation depends on observing whether transfer changes under a controlled dataset or label intervention.

## Kill criteria per path

| Path | Continue when | Kill, defer, or redirect when |
|---|---|---|
| Path 2 — New datasets | A new-dataset or corrected-label intervention produces a reproducible ≥5 percentage-point lift in recall at FPR=0.01, or a clear cross-dataset AUC lift with family-level support. | CSE-CIC-IDS2018 transfer remains below 10% recall at FPR=0.01 and AUC below 0.65; label corrections change fewer than 2 points at the operating budget; or diversity metrics do not predict transfer under leave-one-cohort-out checks. Redirect to new features/data rather than collecting more of the same corpus. |
| Path 1 — UI/UX | Users reproduce operating-point numbers, distinguish test from production precision, and show lower triage time or error at equal evidence quality. | The UI cannot preserve provenance, users systematically misread calibrated trust, or task performance does not improve over the list-only baseline. Do not describe a usability result as a detector result. |
| Path 3 — New features | A feature group raises cross-dataset recall at FPR=0.01 by ≥5 points or AUC by ≥0.02 without an in-domain F1 loss greater than 0.03 and without exporter leakage. | Added features improve only in-domain metrics, worsen cross-domain recall, or rely on unvalidated exporter semantics. Stop feature accumulation and require a new dataset or corrected labels. |
| Path 3.3 — Expanded-feature DANN | Unsupervised or supervised DANN beats the best non-DANN expanded-feature control at the primary FPR budgets while retaining non-zero GRL gradients and acceptable source F1. | DANN again fails to improve recall at FPR=0.01, the domain loss is achieved by source-task collapse, or supervised gains depend on labels unavailable at deployment. Close the training-method branch. |

## Source tiers and credibility

Tier A is peer-reviewed scholarly evidence or a peer-reviewed primary study. Tier B is a preprint that is useful for design hypotheses but not yet equivalent to peer-reviewed evidence. Tier C is authoritative non-peer-reviewed documentation or an illustrative design reference; it can establish provenance or motivate an interface, but it cannot establish general detector performance. The project’s own JSONs and reports are measured internal evidence, not external literature tiers.

| Source | Status | Tier | What it supports | Main limitation |
|---|---|---|---|---|
| Mao et al., “Intrusion Detection System Based on Multi-Level Feature Extraction and Inductive Network,” Electronics 2025 [1] | Peer-reviewed MDPI journal article | A | Published cross-dataset IDS reference using ISCX 2012 and CIC-IDS2017; operational/offline limitations | Closest verified match to the requested Electronics 2025 source; benchmark- and method-specific, not a universal ceiling |
| Kamal and Mashaly, “Combined Dataset System Based on a Hybrid PCA–Transformer Model for Effective Intrusion Detection Systems,” AI 2025 [2] | Peer-reviewed MDPI journal article | A | Practical multi-dataset combination, shared class space, preprocessing and feature engineering | The exact requested “MDPI AI 2025 harmonisation study” was not uniquely identified; this is the closest verified record and does not prove a general harmonisation method |
| CSE-CIC-IDS2018 official CIC/UNB/AWS documentation [3] | Official first-party dataset documentation, not peer-reviewed | C | Dataset provenance, attack scenarios, CICFlowMeter-V3 extraction, raw PCAP/log availability, flow-labeling rules | Documentation is authoritative for the release but is not a comparative scientific evaluation |
| Ganin et al., “Domain-Adversarial Training of Neural Networks,” JMLR 2016 [4] | Peer-reviewed JMLR article | A | DANN objective, gradient-reversal layer, source labels plus unlabeled target-domain adaptation | Foundational method paper; it does not validate this project’s seven-feature schema or SOC operating budgets |
| Shneiderman, “The Eyes Have It: A Task by Data Type Taxonomy for Information Visualizations,” IEEE VL 1996 [5] | Peer-reviewed IEEE proceedings paper | A | Overview, zoom, filter, details-on-demand, relate, history, extract interaction structure | General visualization design framework, not an IDS or SOC evaluation |
| Rastogi et al., “Too Much to Trust? Measuring the Security and Cognitive Impacts of Explainability in AI-Driven SOCs,” CORTEX, arXiv 2025 [6] | Preprint | B | Role-sensitive explanation depth, provenance, feedback, trust calibration, SOC workflow concepts | No independently verified final ACM proceedings record; conceptual and survey/interview evidence rather than a deployed standard |
| Tariq et al., “Alert Fatigue in Security Operations Centres: Research Challenges and Opportunities,” ACM Computing Surveys 2025 [7] | Peer-reviewed ACM survey | A | Alert fatigue, triage workload, automation, augmentation, human–AI collaboration | Literature/industry survey; it does not establish a universal analyst capacity threshold |
| Rassam and Alasaly, “Flow Exporter Provenance as a Major Confounder in Cross-Dataset IoT Intrusion Detection,” Mathematics 2026 [8] | Peer-reviewed MDPI journal article | A | Exporter provenance, directionality semantics, cross-dataset confounding, exporter-aware evaluation | Exporter identity is confounded with dataset identity; the study supports a major confounder claim, not a sole causal explanation |

The AI 2025 citation should be replaced with the exact intended paper if the project owner supplies its title, DOI, or URL. The CSE-CIC-IDS2018 record is retained as Tier C because it is the primary operational source for the proposed dataset, even though it is not peer-reviewed. The CORTEX source is retained as Tier B and should not be used alone to justify production safety or analyst-capacity claims.

## References

[1]: https://www.mdpi.com/2079-9292/14/1/189 "Intrusion Detection System Based on Multi-Level Feature Extraction and Inductive Network"
[2]: https://www.mdpi.com/2673-2688/6/8/168 "Combined Dataset System Based on a Hybrid PCA–Transformer Model for Effective Intrusion Detection Systems"
[3]: https://www.unb.ca/cic/datasets/ids-2018.html "CSE-CIC-IDS2018 official dataset documentation"
[4]: https://www.jmlr.org/papers/v17/15-239.html "Domain-Adversarial Training of Neural Networks"
[5]: https://ieeexplore.ieee.org/document/545307 "The Eyes Have It: A Task by Data Type Taxonomy for Information Visualizations"
[6]: https://arxiv.org/abs/2503.02065 "Too Much to Trust? Measuring the Security and Cognitive Impacts of Explainability in AI-Driven SOCs"
[7]: https://dl.acm.org/doi/10.1145/3723158 "Alert Fatigue in Security Operations Centres: Research Challenges and Opportunities"
[8]: https://www.mdpi.com/2227-7390/14/19/3549 "Flow Exporter Provenance as a Major Confounder in Cross-Dataset IoT Intrusion Detection"


## Sequencing amendment (post-Chunk-2.1)

The original sequencing placed Path 1 (UI) before Path 3 (features). Chunk 2.1's result changes that ordering:

- Zero-shot transfer fails on both CSE-2018 (0.23% recall @ FPR=0.01) and UNSW-NB15 (2.34%). Same-extractor CSE is 10× worse than cross-extractor UNSW.
- Fine-tuning recovers much more on CSE (55.46%) than on UNSW (12.22%), but this is a label-efficiency result, not a zero-shot transfer result.
- The 7-feature schema is confirmed information-limited under zero-shot transfer.

**Revised sequencing:** Path 2.1 → **Path 3.1 (feature expansion)** → Path 1.1 (operating-point explorer) → Path 1.2 → Path 1.3 → Path 3.2 → Path 2.2 → Path 2.3 → Path 3.3.

The rationale: Path 3.1 tests whether the schema-bound ceiling can be relaxed by adding behavioral features (IAT statistics, TCP flags, and port-removal ablation). If it can, the UI should display the expanded-feature model rather than the 7-feature model. If it cannot, the UI's value proposition is unchanged, and the sequencing reverts to Path 1 before Path 3.2.

Path 1's operating-point explorer can still prototype against existing v3b JSONs while Path 3.1 runs. The dependency is informational, not architectural — the UI reads JSON, and the JSON set will be updated after Path 3.1 completes.
