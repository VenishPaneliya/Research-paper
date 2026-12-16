# Fusion Mechanism Comparison

**Stage 3 deliverable.** Every fusion model reads the **same cached features**, computed with the same frozen verifier, decomposer, segmenter and evidence selector ([research_risks_and_mitigation.md](research_risks_and_mitigation.md), isolation principle). The trainable part is kept far below 1M parameters. All models train on CPU in seconds to minutes (an estimate, see [computational_budget.md](computational_budget.md)).

## 1. Feature groups

The counts below are approximate. They are frozen in the Stage 5 config.

| Group | Contents | Approx. count | Source |
|---|---|---|---|
| **G-R** (response level) | $\tilde r_e, \tilde r_x$; a truncation flag | 3 | [disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §1 |
| **G-S** (sentence level, pooled) | $\tilde p_{e}$ and $\tilde p_{x}$ pooled by min, mean, max and top-2 mean; number of sentences | 9 | §1 |
| **G-C** (claim level, pooled) | $\tilde q_{e}$ and $\tilde q_{x}$ pooled the same way; number of claims; share of sentences with zero claims | 10 | §1 |
| **G-AL** (aligned raw pairs) | Per-sentence $(\tilde p_{i,e}, \hat p_{i,e})$ and $(\tilde p_{i,x}, \hat p_{i,x})$, pooled by min, mean and max **without taking differences** | 12 | Control for alignment |
| **G-D** (disagreement) | $\delta^e,\delta^x,D^+,D^-,J$, each pooled by max, mean and top-2; counts of $D^\pm$; $\Delta^{RS}_e,\Delta^{RC}_e,\Delta^{RS}_x$ | about 20 | §3 |
| **G-Q** (decomposition quality) | $\phi^{\min}$, $\phi^{x,\max}$, $\kappa$, $\bar\omega$, $\bar\mu$ and the structural statistics, pooled by min, mean and max over sentences | about 18 | [decomposition_quality_strategy.md](decomposition_quality_strategy.md) |
| **G-RF** (random control) | Random Gaussian projections of the G-R, G-S and G-C features, matching G-D in count. The projection seed is fixed. | about 20 | Control for feature count |
| **G-ART** (artefact) | Response length, TF-IDF cosine between context and response, task one-hot. **Generator identity is never included.** | about 6 | Used only for artefact controls |

## 2. Model family

| ID | Name | Inputs | Purpose |
|---|---|---|---|
| **M0** | Fixed rules (no learning beyond a threshold or one parameter tuned on dev) | Level scores | H3 baselines: mean, min, product, geometric mean, any-contradiction veto, HallDetect FED, RT4CHART-style precedence, sentence-max, claim-min |
| **A** | Conventional learned fusion | G-R + G-S + G-C | Reference learned fusion of raw scores |
| **A-al** | A plus aligned raw pairs | A + G-AL | Separates *alignment* from the *difference transform* |
| **A-rf** | A plus random features | A + G-RF | Separates *feature count* from disagreement |
| **B** | Disagreement-aware fusion | A + G-D | Tests H2a |
| **C** | Disagreement plus decomposition reliability | B + G-Q | Tests H2c (new information) |
| **C-noD** | Reliability without disagreement | A + G-Q | Completes the 2×2 design {D off/on} × {Q off/on} |
| **D** (optional) | Reliability-gated fusion | Per-sentence features | Explicit, interpretable gating, at low capacity |

**The 2×2 factorial core** is A, B, C-noD and C. It separates the effects of disagreement (D) and decomposition quality (Q), and their interaction. The controls A-al and A-rf rule out "alignment only" and "more features only".

## 3. Learner classes (each crossed with A, A-al, A-rf, B, C-noD, C)

| Learner | Specification | Approx. parameters | Notes |
|---|---|---|---|
| **LR** | ℓ2 logistic regression on standardized features. C (inverse regularization strength) tuned on dev. | F+1 (at most about 70) | Lowest capacity; the primary *interpretable* learner |
| **MLP-s** | 1 hidden layer, width $H$, ReLU, dropout 0.1, weight decay, early stopping on dev log-loss | $F\cdot H + 2H + 1$ | **Capacity-matched:** $H$ is set separately for each feature set so that every model has $\approx P^\star$ parameters (±5%). $P^\star$ = the parameter count of C with $H=32$, about 2–3k. |
| **MLP-s×4** | Same, at 4× the matched parameter count | about 10k | Checks whether more capacity alone closes the gap (the A×4 vs B question) |
| **SET** (F3) | Shared per-sentence MLP (per-sentence features → 32 → 1 sentence logit) plus attention pooling (32 → 1) plus concatenation with G-R, then a linear response logit. **Multi-task loss:** response BCE + λ·sentence BCE on projected sentence labels; λ tuned on dev. | about 2–5k | Produces sentence-level predictions; uses per-sentence alignment natively |
| **GBT-mono** (secondary) | `HistGradientBoostingClassifier` with monotonic constraints (e.g., non-increasing in support scores) | not parameter-comparable | Robustness check; reported separately from the capacity-matched analysis |

**Optional Model D (reliability-gated), sketch.** For each sentence $i$:

$$
g_i = \sigma(\mathbf w_g^\top [\phi_i^{\min}, \kappa_i, \bar\omega_i, \bar\mu_i, J_i] + b_g)
$$

$$
\bar p_{i} = g_i\,\hat p_{i,e} + (1-g_i)\,\tilde p_{i,e}
$$

The response logit is $\mathbf w^\top \mathrm{pool}(\bar p_i, \tilde p_{i,x}, \hat p_{i,x}) + \mathbf w_R^\top \text{G-R} + b$. It has **under 50 parameters**. The gate $g_i$ is interpretable as "how much to trust the claim level for this sentence". It is compared with the fixed formula in decomposition_quality_strategy.md §2.

## 4. Training protocol (identical for all learners)

- **Data:** the RAGTruth train **fit** split; hyperparameters and early stopping on the **dev** split; calibration on the **cal** split (all split by `source_id`; see [experimental_design.md](experimental_design.md) §2).
- **Loss:** binary cross-entropy (log loss, a proper scoring rule). Class weights are **not** used, so that calibration is preserved. Imbalance is handled in the metrics (AUPRC, MCC).
- **Hyperparameter search:** the same budget for every model (e.g., 30 random configurations), selected by dev log-loss. The budget is reported, following Dodge et al., EMNLP 2019.
- **Seeds:** 10 seeds per configuration. The primary evaluation uses the **seed-averaged probability** for every learned model. Per-seed results are reported as a sensitivity analysis.
- **Fixed rules (M0):** the threshold or single parameter is tuned on dev; Platt calibration is fitted on cal.

## 5. Attribution logic (what each comparison answers)

| Comparison | Answers | Hypothesis |
|---|---|---|
| Best single level vs A (R+S+C) | Does combining levels help? | H1 (P1) |
| Ablations over level subsets {R},{S},{C},{R,S},{S,C},{R,C},{R,S,C} for learner A | Which level contributes? | H1 secondary |
| B vs A, at matched capacity | Does disagreement help, beyond capacity? | **H2a (P2)** |
| B vs A-al | Is the gain from the difference transform or just from alignment? | H2a control |
| B vs A-rf | Is the gain from disagreement or just from more inputs? | H2a control |
| A×4 vs B | Can more capacity replace disagreement features? | H2a control |
| C vs B; C-noD vs A; the interaction | Does decomposition reliability add new information? | H2c |
| Best learned (pre-specified: C with MLP-s) vs best dev-tuned M0 | Learned vs fixed rules | **H3 (P3)** |
| D vs C | Does interpretable gating cost accuracy? | Optional |

**Pre-specification.** The "proposed model" for P1, P3 and P4 is fixed **now** as **C + MLP-s (capacity-matched) + post-hoc calibration selected on dev**. If, on dev, LR performs within the SESOI of MLP-s, the simpler LR variant is designated *before* the test set is evaluated. That decision is logged.
