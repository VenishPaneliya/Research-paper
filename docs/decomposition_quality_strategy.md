# Decomposition Quality Strategy

**Stage 3 deliverable.** Its purpose is to estimate, **at inference time and without gold labels**, how reliable each claim decomposition is. These estimates are the new information that Model C adds ([disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §4, mechanism iii).

**Prior work this builds on:**
- Wanner et al. (*SEM 2024): DecompScore.
- DnDScore (EMNLP 2025): decontextualization-aware verification.
- DecMetrics (arXiv 2509.04483, preprint): completeness and correctness metrics, used there for evaluation or as RL rewards.
- Molecular Facts (Findings EMNLP 2024): decontextuality and minimality.

**What is new here** is only the use of such signals **as inputs to detection fusion**, together with disagreement between levels. The signals themselves are adaptations of known ideas.

## 1. Signals

Let $s_i$ be a sentence, $A_i = \{a_{ij}\}$ its claims, and $\mathrm{ctx}_i$ the preceding sentence of $R$, which supplies local coreference context. $f$ is the frozen 3-way NLI model (V1). It is used here *between texts of the response itself*, not against the supporting context.

| Signal | Definition | Detects | Taxonomy |
|---|---|---|---|
| **Claim faithfulness** | $\phi_{ij} = f_\mathsf E(\mathrm{ctx}_i \oplus s_i,\; a_{ij})$. Does the sentence (with local context) entail the claim? | Content added by the decomposer; changed scope or qualifier | T3, T5 |
| **Faithfulness contradiction** | $\phi^{x}_{ij} = f_\mathsf X(\mathrm{ctx}_i \oplus s_i,\; a_{ij})$ | A claim that reverses the sentence (negation lost) | T5 |
| **Sentence coverage** | $\kappa_i = f_\mathsf E(a_{i1} \oplus \dots \oplus a_{ik_i},\; s_i)$. Do the claims jointly entail the sentence? | Omitted content; compositional or relational loss | T2, T13 |
| **Decontextualization flag** | $\omega_{ij} = \mathbb 1[$the claim contains an unresolved third-person pronoun, demonstrative or a definite NP with no antecedent in the claim$]$ (rule-based, spaCy POS and dependency parse) | Lost context or coreference | T4 |
| **Qualifier-mismatch flag** | $\mu_{ij} = \mathbb 1[$the set of negation, modal, hedge or quantifier lexemes differs between $s_i$ and $\bigcup_j a_{ij}$$]$ (fixed lexicon, frozen in the configuration file) | Lost qualifiers | T5 |
| **Structural statistics** | $k_i$ (number of claims); the length ratio $\sum_j |a_{ij}| / |s_i|$; $\mathbb 1[k_i = 0]$ | Over-splitting or under-splitting | T5–T6 (decomposition codes D5, D6) |

**Sentence-level pooling:**
- $\phi_i^{\min} = \min_j \phi_{ij}$
- $\phi_i^{x,\max} = \max_j \phi^x_{ij}$
- $\kappa_i$
- $\bar\omega_i = \max_j \omega_{ij}$
- $\bar\mu_i = \max_j \mu_{ij}$
- the structural statistics.

**Response-level pooling:** min, mean and max over sentences, as in the disagreement features.

## 2. Reliability-adjusted claim evidence (used only by the optional Model D)

The claim-implied sentence verdict, with each claim weighted by how reliable it is:

$$
\hat p^{\text{rel}}_{i,e} = \min_j \Big[\, \phi_{ij}\,\tilde q_{ij,e} + (1-\phi_{ij})\,\tilde p_{i,e} \Big]
$$

An unreliable claim (low $\phi$) falls back on its parent sentence's verdict. The gated fusion in Model D *learns* this mixing instead ([fusion_mechanism_comparison.md](fusion_mechanism_comparison.md)). The fixed formula above serves as a non-learned baseline for Model D.

## 3. Known limitations

- **The NLI model judges itself.** $\phi$ and $\kappa$ use the same family of NLI model as the verifier, so errors are correlated: an NLI model that misreads numbers misreads them in both places. **Mitigation:** an ablation computes $\phi$ and $\kappa$ with the *other* backbone, or with a base-size NLI model.
- **Coverage on long concatenations.** $\kappa_i$ compares a concatenation of claims with a sentence. If there are many claims, the premise is long but still well within 512 tokens, given the statistics measured on the train split (a median of 7 sentences and about 125 words per response).
- **Lexicon-based flags are crude.** They are cheap and interpretable. Their precision and recall will be measured against human decomposition-error labels (codes D3 and D4) on the annotated subset. If the measured precision is below 0.5, the flag is dropped before the test set is evaluated. The decision is made on pilot and dev-annotated data only.
- **Self-consistency is not truth.** A perfectly faithful decomposition of a false sentence yields faithful but false claims. These signals measure *decomposition quality*, not factuality. That is the reason they are combined with the context-grounded scores.

## 4. Validation (H2c and diagnostics)

1. **Intrinsic:** on the annotated subset, the AUROC of $\phi^{\min}_i$ for detecting human codes D2 and D4, and of $\kappa_i$ for D1 and D6. Reported with cluster-bootstrap CIs.
2. **Extrinsic:** Model C vs Model B, and C minus each signal group (leave-one-group-out ablation).
3. **Oracle decomposition:** human-corrected claims vs model claims on the annotated subset ([disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §6).

## 5. Compute cost

These signals add **one NLI call per claim** (for $\phi$ and $\phi^x$, from one forward pass) and **one per sentence** (for $\kappa$). The context is not involved, so the inputs are short. Both counts are included in [computational_budget.md](computational_budget.md).
