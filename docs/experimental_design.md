# Experimental Design

**Stage 3 deliverable. These are experiments that have not been run.** The statistics follow [statistical_analysis_plan.md](statistical_analysis_plan.md) (SAP). The model families follow [fusion_mechanism_comparison.md](fusion_mechanism_comparison.md). Each experiment is marked **[E]** (essential) or **[O]** (optional).

## 1. Global controls

- **Frozen and shared across all compared methods:**
  - sentence segmenter;
  - claim decomposer (prompt and checkpoint), with outputs cached;
  - evidence chunker;
  - verifiers V1 and V2;
  - per-level normalization fitted on the fit split.
- **Primary backbone:** V1 = `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (3-way). **Replication backbone:** V2 = `lytang/MiniCheck-Flan-T5-Large` (2-way, architecturally different). See [pretrained_model_selection.md](pretrained_model_selection.md).
- **Selection on dev only.** Every choice of best level, best rule, threshold, calibrator, hyperparameters and τ is made on the dev split.
- **Test-set rules:** the official RAGTruth test split is scored once, after the SAP is frozen. The **human-annotated subset** is never used for training or tuning.

## 2. Data splits (leakage-resistant)

| Split | Source | Size (sources / responses) | Use |
|---|---|---|---|
| **fit** | RAGTruth train, 70% of sources | about 1,760 / about 10.6k | Training fusion models; per-level normalization |
| **dev** | RAGTruth train, 15% of sources | about 377 / about 2.26k | Hyperparameters, early stopping, all model/rule/threshold/calibrator selection, power check, τ |
| **cal** | RAGTruth train, 15% of sources | about 377 / about 2.26k | Fitting post-hoc calibrators only |
| **test** | RAGTruth official test | 450 / 2,700 | Final evaluation, once |
| **annot** | Subset of test (see [annotation_protocol.md](annotation_protocol.md)) | about 300 responses; about 550 sentences | Diagnostic evaluation only |

- **Grouping:** splits are formed by `source_id` and stratified by task. The train-split statistics I computed show 0 shared sources and 0 exact context-text duplicates between RAGTruth train and test ([notes/stage3_ragtruth_train_stats.py](notes/stage3_ragtruth_train_stats.py)).
- **Near-duplicate check:** MinHash (5-gram, Jaccard ≥ 0.8) over context texts, applied within train and between train and test. Near-duplicate contexts are merged into one group before splitting.
- **Manifest:** the split assignment is saved as a manifest of (`source_id`, split) with a SHA-256 hash, using split seed 20261216.
- **Label conventions:**
  - **Primary:** all spans (matching the paper's counts).
  - **Sensitivity analysis:** spans flagged `implicit_true` are excluded.
  - RAGTruth's four span types are kept for analysis. Evident or Subtle **Conflict** maps to X (contradiction); Evident or Subtle **Baseless** maps to N (unsupported).
  - "Subtle" types are tracked as an annotation-ambiguity indicator. This meets the requirement to distinguish unsupported, contradicted and ambiguous content.
  - Primary detection is binary (hallucinated or not). A secondary 3-way analysis (none / any-X / N-only) is run at sentence level.

## 3. Experiment catalogue

| ID | Experiment | Hypothesis | Ess. |
|---|---|---|---|
| E0 | Data preparation, split manifest, leakage audit | — | E |
| E1 | Artefact and shortcut baselines | Control | E |
| E2 | Single-level baselines (R, S, C) | H1 | E |
| E3 | Level-subset ablation (7 combinations) | H1 | E |
| E4 | Fixed-aggregation baselines, including competitors' rules | H3 | E |
| E5 | Factorial fusion study (A, A-al, A-rf, B, C-noD, C) × learners | **H2a, H2c** | E |
| E6 | Learning curves | H2a (inductive bias) | E |
| E7 | Calibration comparison and strata | H4 | E |
| E8 | Component ablations within C | H2c, design | E |
| E9 | Cross-dataset generalization | H1, H3, H4 transfer | E (FaithBench and LLM-AggreFact) / O (ANAH, TofuEval, Factcheck-Bench) |
| E10 | Unseen generator (leave one generator out) and unseen task (leave one task out) | Robustness | E |
| E11 | Partial-hallucination analysis | H1 secondary | E |
| E12 | Decomposition-error and disagreement-cause diagnostics; oracle decomposition | **H2b** | E |
| E13 | Backbone replication (V2); decomposer sensitivity | Robustness | E (V2) / O (decomposer) |
| E14 | Computational efficiency | Cost | E |
| E15 | Selective decomposition gate | H5 | O |
| E16 | Label-noise sensitivity (RAGTruth++, `implicit_true`) | Validity | E (implicit_true) / O (RAGTruth++, pending its licence) |
| E17 | Model D (reliability-gated fusion) | Interpretability | O |

## 4. Experiment specifications

**Notation used in this section:**
- **IV**: independent variables.
- **DV**: dependent variables.
- **Ctrl**: controlled variables.
- **Data**: datasets.
- **Stats**: statistical analysis.

Unless stated otherwise, Ctrl means the global controls in §1, and DV means the SAP metrics: AUPRC, AUROC, F1, MCC, Brier score, NLL and ECE.

### E0. Data preparation and leakage audit [E]
- **Purpose:** build the splits, the manifest and the projected sentence labels with the pinned splitter. Deduplicate across all evaluation sets. Document the training data of each frozen model.
- **Output:** a manifest and a leakage report. Passing the audit is a **gate** for every later experiment.

### E1. Artefact and shortcut controls [E]
- **Hypothesis:** surface features alone do not reach the performance of the proposed model.
- **IV:** detector. The options are:
  - LR on response length;
  - LR on TF-IDF cosine similarity between context and response;
  - LR on task one-hot;
  - LR on all three together (G-ART);
  - **generator-identity LR**, a diagnostic only, never used as a feature.
- **Analyses:**
  - (a) Performance of the artefact models themselves.
  - (b) The proposed model evaluated within **length-matched and similarity-matched bins** (quintiles).
  - (c) C + G-ART vs C. If adding the artefact features helps a lot, the model may be under-using them, or the dataset rewards shortcuts. Both possibilities are reported.
- **Flag rule (from PARALLAX):** any method within 0.01 AUROC of the best artefact model is flagged.
- **Data:** RAGTruth dev and test.
- **Stats:** cluster-bootstrap CIs. Descriptive analysis only.

### E2. Single-level baselines [E]
- **IV:** level ∈ {R, S, C} × aggregation ∈ {best fixed rule, LR on that level's pooled features}.
- **DV:** SAP metrics.
- **Data:** RAGTruth.
- **Stats:** this experiment establishes the "best single level", **chosen on dev** by AUPRC, which P1 then uses.

### E3. Level-subset ablation [E]
- **Hypothesis:** H1. Adding levels improves AUPRC, and R+S+C is best.
- **IV:** the subsets {R}, {S}, {C}, {R,S}, {S,C}, {R,C}, {R,S,C}. The learner is fixed to MLP-s with matched capacity, and LR is also reported.
- **Ctrl:** learner, capacity, seeds.
- **Data:** RAGTruth (primary); FaithBench (transfer).
- **Stats:**
  - **P1** (confirmatory, SAP §3): the proposed model vs the best single level.
  - The other subset contrasts are in the secondary family (Holm).
  - Shapley-style marginal contributions are descriptive only.

### E4. Fixed aggregation baselines [E]
- **Hypothesis:** H3.
- **IV:** fixed rules, each with its threshold tuned on dev and Platt-calibrated on cal:
  - mean, min, product, geometric mean;
  - any-contradiction veto;
  - **HallDetect FED**: 1 − geomean of claim scores, forced to 1 if any claim score is 0 or below;
  - **RT4CHART-style precedence**: Con > Nic > Ent over claims, applied to argmax labels;
  - **Enoki-style max-over-chunks with a 0.5 threshold**;
  - sentence-max;
  - claim-min.
- **Ctrl:** identical cached claim and sentence scores. These are **re-implementations of the aggregation rules on our scores**, not the original systems. The paper will say so explicitly.
- **Stats:** **P3**, the proposed model vs the best rule chosen on dev.

### E5. Factorial fusion study [E] (core)
- **Hypotheses:** H2a (B vs A) and H2c (C vs B; the D×Q interaction).
- **IV:**
  - feature set ∈ {A, A-al, A-rf, B, C-noD, C};
  - learner ∈ {LR, MLP-s (capacity-matched), MLP-s×4, SET}.
- **Ctrl:** identical features, splits, hyperparameter budget (30 configurations) and seeds (10).
- **DV:** AUPRC (primary), NLL, Brier, AUROC.
- **Stats:**
  - **P2 = B vs A** (MLP-s, matched capacity): confirmatory.
  - Secondary family (Holm): B vs A-al, B vs A-rf, A×4 vs B, C vs B, C-noD vs A, and the interaction contrast (C − C-noD) − (B − A).
  - Interpretation follows [disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §4.

### E6. Learning curves [E]
- **Hypothesis:** H2a as inductive bias. The advantage of B over A is largest when training data is scarce.
- **IV:** fit-split fraction ∈ {10, 25, 50, 100}%, sampled by source and nested; × feature set ∈ {A, B, C}; learners LR and MLP-s.
- **DV:** dev **and** test AUPRC and NLL. Test is scored only once, after all choices are frozen.
- **Stats:** paired cluster bootstrap at each fraction (secondary family). A descriptive slope analysis.

### E7. Calibration [E]
- **Hypothesis:** H4.
- **IV:** calibrator ∈ {none, temperature, Platt, isotonic} × detector ∈ {proposed, best single level, best fixed rule, A, B}.
- **DV:** Brier score (primary), NLL, ECE (equal-mass, 15 bins), reliability diagrams, AUROC (non-inferiority).
- **Strata:** agreement, $\mathcal D^+$ present, $\mathcal D^-$ present; per task.
- **Stats:** **P4**. Strata are secondary.

### E8. Component ablations within C [E]
- **IV**, each removed or changed one at a time:
  - G-R, G-S, G-C;
  - each G-D subgroup (δ, D±, J, the Δ terms);
  - each G-Q subgroup (φ, κ, ω, μ, structural);
  - per-level normalization on or off;
  - claim-implied verdict by min vs product;
  - chunk size (350 vs 550 tokens).
- **DV:** ΔAUPRC and ΔNLL relative to the full C model.
- **Stats:** secondary family, Holm within the ablation family.

### E9. Cross-dataset generalization [E/O]
- **Hypothesis:** the gains of H1, H3 and H4 transfer without retraining.
- **IV:** dataset × method. Models are trained on RAGTruth, with **no retraining and no recalibration**.
- **Data:**
  - **FaithBench** [E]: 660 summaries; response level plus projected sentence level.
  - **LLM-AggreFact test, non-overlapping subsets only** [E]. The RAGTruth subset is excluded. A further exclusion with V2 is described below.
    - Here the unit is a claim or sentence paired with a document, so R and S coincide. This experiment tests only **S+C fusion transfer**, not three-level fusion, and is reported that way.
    - The LLM-AggreFact licence forbids training on it, which we respect.
    - V2's own training data (MiniCheck synthetic news data) and FactCG's threshold tuning touch LLM-AggreFact. For V2, the overlapping subsets are flagged.
  - TofuEval and ANAH [O]: sentence level.
  - Factcheck-Bench [O]: exploratory, with a pseudo-context built from evidence snippets.
- **Stats:** a paired cluster bootstrap per dataset, with clusters by document; secondary family. Calibration under shift is reported.

### E10. Unseen generator and unseen task [E]
- **IV:**
  - **Leave one generator out:** train the fusion on fit-split responses from 5 generators, test on the held-out generator's test responses (6 folds).
  - **Leave one task out:** 3 folds.
- **DV:** AUPRC and Brier, including with and without recalibration (see [calibration_strategy.md](calibration_strategy.md) §5).
- **Ctrl:** the verifiers are unchanged. Only the fusion head and the calibrator see the held-out condition, or do not.
- **Stats:** per-fold paired bootstrap, and a meta-summary using the mean Δ across folds with a fold-level bootstrap. Secondary.

### E11. Partial-hallucination analysis [E]
- **Hypothesis:** the gain is concentrated among partially hallucinated responses.
- **IV:** the span-coverage proxy $\tilde\rho$, binned as (0, 0.05], (0.05, 0.15], (0.15, 0.4], > 0.4 among positives. RAGTruth span type (conflict vs baseless; evident vs subtle) is also used.
- **DV:**
  - **Stratum AUROC**: positives in the bin vs all negatives.
  - Recall at the dev threshold.
- **Stats:** the proposed model vs the best single level, per bin, with cluster-bootstrap CIs. Exploratory.
- **Caveat:** $\tilde\rho$ is a proxy (see [formal_problem_definition.md](formal_problem_definition.md) §1.4).

### E12. Decomposition-error and disagreement-cause diagnostics [E] (H2b)
- **Data:** the annotated subset ([annotation_protocol.md](annotation_protocol.md)).
- **Analyses:**
  1. Frequency of each decomposition error code (D1–D7) and each disagreement cause (T1–T13). **Population estimates come from the random stratum only.**
  2. Association between disagreement and reliability features and the human-attributed cause: multinomial LR with cluster-robust standard errors, a likelihood-ratio test, and odds ratios.
  3. Intrinsic validity of φ, κ, ω and μ: AUROC for the corresponding human error codes.
  4. **Oracle decomposition:** recompute claim-level scores using human-corrected claims. Measure the change in claim-level accuracy against gold labels, and the change in disagreement rates.
  5. Accuracy of each level against gold sentence and claim labels. This also serves as a label-quality check against RAGTruth's projected sentence labels.
- **Stats:** SAP §7.

### E13. Backbone replication and decomposer sensitivity [E/O]
- **[E]** Repeat P1–P3 with V2 (the replication family; SAP §3). With V2 there is no X channel, so the δˣ, D-x and J features are dropped and this is reported.
- **[O]** Re-run decomposition with a stronger model on Colab ([pretrained_model_selection.md](pretrained_model_selection.md)), on a 2,000-response subset of train plus the full test split. Compare claim statistics and the conclusions of E5.

### E14. Computational efficiency [E]
- **DV, all measured:**
  - wall-clock time per response, by component;
  - peak VRAM (`torch.cuda.max_memory_allocated`);
  - peak RAM;
  - number of verifier and decomposer calls;
  - fusion parameter count;
  - storage.
- **Reporting:** cost–accuracy table and Pareto plot (AUPRC vs seconds per response) for {R}, {S}, {C}, A, B and C.
- **Ctrl:** the same hardware (RTX 2050) and batch sizes. The software versions are logged.

### E15. Selective decomposition gate [O] (H5)
- **IV:**
  - gate ∈ {random, sentence-entropy, response–sentence disagreement $\lvert\Delta^{RS}\rvert$, sentence verifier margin};
  - budget b ∈ {10, 25, 50, 75}% of sentences decomposed.
- **DV:** AUPRC vs **measured** decomposer calls.
- **Baselines:** always decompose; never decompose.
- **Stats:** exploratory; the area under the cost–accuracy curve vs random gating, by cluster bootstrap.

### E16. Label-noise sensitivity [E/O]
- **[E]** Re-evaluate the primary comparisons with `implicit_true` spans excluded.
- **[O]** Evaluate on RAGTruth++ (408 responses), if its licence permits. Compare which detector errors the re-annotation "corrects".

### E17. Model D [O]
D vs C at about 50 vs about 2–3k parameters. Gate values are inspected against human causes on the annotated subset.

## 5. Execution order (Stages 5–6, for planning only)

E0 → feature caching (V1, V2, decomposition) → E1, E2, E4 → E3, E5, E6, E8 on **dev only** → freeze model choices and the SAP → **dev power check** (SAP §4.3) → **single test run** → E7, E9–E11, E13, E14, E16 → annotation (it can run in parallel, since it uses only test features, not labels or results) → E12 → optional E15 and E17.
