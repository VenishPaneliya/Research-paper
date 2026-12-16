# Training Objective and Optimization

**Stage 4 deliverable.** No training has been performed.

## 1. Ground-truth targets

- **Response target:** $Y_R$ (Eq. 34), from RAGTruth human spans.
  - **Primary convention:** all spans count.
  - **Sensitivity convention:** spans flagged `implicit_true` are excluded. Under it the whole pipeline is re-run from the fusion step onward: the features stay the same and only the labels change.
- **Sentence target** (SET auxiliary loss only): $Y_{s_i}$ is projected from the spans with the pinned segmenter, using the any-overlap rule (Eq. 34).
  - Spans that overlap no sentence (whitespace only) are counted and reported.
  - **Consistency check:** $Y_R=\max_i Y_{s_i}$ must hold for at least 99.5% of responses. Otherwise the projection code fails its unit test.
- **Label types are kept for analysis**, not for the main targets:
  - Conflict (X) vs Baseless (N);
  - Evident vs Subtle, used as an *ambiguity indicator*. This distinguishes unsupported content, contradiction and annotation ambiguity, as the Stage 3 approval required.
- **Secondary 3-way sentence target** (analysis only): none / X-containing / N-only.

## 2. Loss

Unweighted binary cross-entropy (Eq. 35), with decoupled weight decay (AdamW).

**Why unweighted?**
- The prevalence in RAGTruth train is 44.5% at the response level, which is not severe.
- Class weighting shifts the minimizer away from the true conditional probability. That would distort calibration, which is a primary outcome.
- Imbalance is handled instead in the **metrics** (AUPRC, MCC) and in the **decision threshold** (Eq. 38), not in the loss.
- **Alternatives considered and rejected:**
  - Focal loss: it changes the probability semantics.
  - Class-weighted BCE: a calibration bias.
  - Ranking or AUC losses: no calibrated output.

  A class-weighted variant is run once, as a **secondary sensitivity check**, for Model C only.

## 3. Optimizer and schedule (MLP-s, SET)

| Setting | Value |
|---|---|
| Optimizer | AdamW (β = 0.9, 0.999; ε = 1e-8) |
| Learning rate | {3e-4, 1e-3, 3e-3}, constant (no schedule) |
| Weight decay | {0, 1e-4, 1e-3, 1e-2} |
| Dropout (MLP-s) | {0, 0.1, 0.2} |
| SET | Dropout fixed at 0.1; λ_s ∈ {0, 0.5, 1} instead of the dropout grid |
| Batch size | 256 responses (MLP-s); 128 responses (SET) |
| Maximum epochs | 300 |
| Early stopping | On **dev NLL**, evaluated every epoch; patience 25; the best checkpoint is restored |
| Gradient clipping | Global norm 5.0 |
| Precision | float32 on CPU. `torch.use_deterministic_algorithms(True)`; one thread for bitwise reproducibility. |

**LR:** scikit-learn `LogisticRegression(penalty="l2", C∈13 values, solver="lbfgs", max_iter=10000, tol=1e-6)`, fitted on standardized features. It is deterministic.

## 4. Hyperparameter search and model selection (dev only)

- **Equal budget: 36 configurations for every learned model.**

  | Learner | Grid | Configurations |
  |---|---|---|
  | MLP-s | lr × weight decay × dropout = 3 × 4 × 3 | 36 |
  | SET | lr × weight decay × λ_s = 3 × 4 × 3 | 36 |
  | LR | 13 values of C | 13 (exhaustive; LR has 1 hyperparameter) |

  This replaces the "30 random configurations" in Stage 3 with a full grid, which is reproducible and equal across models.
- **Selection criterion:** the lowest **mean dev NLL** over seeds {0, 1, 2}. NLL is a proper scoring rule and aligns with calibration. Dev AUPRC is reported but not used for hyperparameter selection.
- **Final models:** the selected configuration is retrained with **seeds 0–9**. The primary predictions are the **seed-averaged probability** (SAP §6), and single-seed results are the sensitivity analysis.
- **The learner choice for the proposed model (rule L\*)** is given in [fusion_model_architecture.md](fusion_model_architecture.md) §7.
- **Never used for any selection:** the test split and the annotated subset.

## 5. Data used at each step

| Step | Data |
|---|---|
| Standardization statistics; random-projection inputs | fit |
| Gradient training | fit |
| Early stopping; hyperparameter, learner and threshold selection | dev |
| Platt or temperature calibration | cal |
| Final evaluation | test (once) |
| Diagnostics | annotated test subset (evaluation only) |
| Annotation pilot; flag-precision checks | **dev** (changed in Stage 4) |

## 6. Learning curves (E6)

- Nested source-level subsets of the fit split at 10%, 25%, 50% and 100%. Each larger subset contains the smaller ones, with sampling seed 11.
- Dev, cal and test stay fixed.
- Hyperparameters are **re-selected at each size** with the same 36-configuration budget.

## 7. Fairness checklist (enforced in code; Stage 5 gate G9)

- [ ] All learned models use the same splits, the same standardization procedure, the same budget and the same seeds.
- [ ] All models consume the same cached score tables, identified by hash.
- [ ] Fixed rules get dev-tuned thresholds and the same calibrators.
- [ ] Capacity matching is within 1.5% for MLP-s and SET (verified by the parameter-count script).
- [ ] No model sees the test labels before `score_test.py` runs.
