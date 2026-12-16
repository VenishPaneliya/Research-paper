# Disagreement Feature Specification

**Stage 4 deliverable. This document finalizes [disagreement_modeling_strategy.md](disagreement_modeling_strategy.md)** (Stage 3). Equations refer to [mathematical_formulation.md](mathematical_formulation.md). The taxonomy IDs T1–T13 come from [stage2_research_gap.md](stage2_research_gap.md) §2.

## 1. Feature catalogue

**Legend:**
- "Info" is the expected information content:
  - **IB**: inductive bias only, since the feature is deterministic in the scores already given to Model A;
  - **AL**: needs per-sentence alignment that pooled raw scores lose;
  - **NEW**: needs additional observations.
- "Red." is the redundancy risk.

| Feature | Definition (eq.) | Info | Scientific purpose | Redundancy | Failure cases | Hyp. | Taxonomy signal |
|---|---|---|---|---|---|---|---|
| **Sentence–claim signed gap** $\delta^e_i$ | $\ell(p_{i,e})-\ell(\hat p_{i,e})$ (18) | IB + AL | Directional conflict between a sentence and its claims; computed in log-odds so that saturated scores remain separable | Medium: the max and min pools partially overlap with `s_e_*` and `c_e_*` | A single unreliable claim dominates through the min; clipping at ±9.21 limits the range | H2a | $>0$: T1, T3, T4, T5, T9; $<0$: T2, T13, T8 |
| **Absolute gap** $\lvert\delta^e_i\rvert$ (mean) | — | IB + AL | Magnitude of disagreement, regardless of sign | High with the signed pools | — | H2a | Any |
| **Contradiction surfacing** $\delta^x_i$ | $\ell(\hat p_{i,x})-\ell(p_{i,x})$ (18) | IB + AL | A contradiction visible only after decomposition | Medium | Decomposer-introduced false content (T3) also produces it, which Model C disambiguates with φ | H2a, H2c | T1, T9 vs T3, T5 |
| **Soft $\mathcal D^+$** $D^+_i$ | $p_{i,e}(1-\hat p_{i,e})$ (19) | IB + AL | Probability-scale event "sentence supported AND some claim not" | Medium with $\delta^e$ | Bounded and insensitive to extremes; complementary to $\delta$ | H2a | T1, T3, T4, T5, T9 |
| **Soft $\mathcal D^-$** $D^-_i$ | $(1-p_{i,e})\hat p_{i,e}$ (19) | IB + AL | "Sentence not supported AND all claims supported" | Medium | Also arises from sentence-verifier failures on long or pronoun-laden sentences (T8, T10) | H2a | T2, T13, T8, T10 |
| **Distribution divergence** $J_i$ | JS between sentence and claim-implied distributions (20) | IB + AL | Captures neutral-vs-contradiction differences that $\delta^e$ misses | Medium | The claim-implied distribution is heuristic (Eq. 20) | H2a | T6 (N vs E), T8 |
| **Within-sentence claim disagreement** $W_i$ | Range of $q_{ij,e}$ (21) | IB + AL | One claim supported, a sibling not: the signature of a partial error | Low–medium | Zero for single-claim sentences | H2a, H1 | T1; also T3 (one bad claim) |
| **Response–sentence gap** $\Delta^{RS}_e$ | $\ell(r_e)-\ell(\min_i p_{i,e})$ (22) | IB | The whole response looks supported while the weakest sentence does not: dilution or surface similarity | High with `r_e` and `s_e_min` (it is their logit difference) | Windowing (Eq. 9) makes $r_e$ a min over windows, which reduces dilution in long responses | H2a | T9; negative values: T10 |
| **Response–claim gap** $\Delta^{RC}_e$ | $\ell(r_e)-\ell(\min q_e)$ (22) | IB | The same, against the weakest claim | High | Undefined if $N_c=0$ (imputed) | H2a | T9, T1 |
| **Contradiction gaps** $\Delta^{RS}_x$, $\Delta^{RC}_x$ | Eq. 22 | IB | A contradiction appears at finer levels but not at response level | High | — | H2a | T1, T9 |
| **Level dispersion** $\sigma_L$ | Eq. 23 | IB | Overall inconsistency across the three levels | Medium | It uses means, so a single extreme unit is diluted | H2a | Any |
| **Reliability-conditioned** $D^{+\phi}, D^{+\bar\phi}, D^{-\kappa}, D^{-\bar\kappa}$ | Eq. 24 | **NEW** (via φ, κ) × AL | Separates *trustworthy* from *artefactual* disagreement | Low | Inherits φ and κ errors (shared NLI) | H2c | $D^{+\phi}$: T1, T9; $D^{+\bar\phi}$: T3, T5; $D^{-\bar\kappa}$: T2, T13; $D^{-\kappa}$: T8, T10 |

**Which features are not included:**
- Raw counts of disagreeing sentences (a length bias); shares are implicit in the means.
- Per-claim parent-inconsistency beyond $\delta$ and $W$, which would be redundant.

**"Parent–child verification inconsistency"** is represented by $\delta^e,\delta^x,D^\pm,J$. Its necessity is tested with B-shuf.

## 2. The information question, stated precisely

Let $\mathcal I_A$ be the information available to Model A: the pooled marginals of $\mathbf r$, $\{\mathbf p_i\}$ and $\{\mathbf q_{ij}\}$.
- Features marked **IB** only (the Δ terms and $\sigma_L$) are functions of $\mathcal I_A$. A flexible enough learner given $\mathcal I_A$ could represent them.
- Features marked **AL** ($\delta$, $D^\pm$, $J$, $W$) are functions of the *aligned* per-sentence data $\mathcal I_{AL}\supset\mathcal I_A$. Pooling destroys the alignment, so they are **not** recoverable from $\mathcal I_A$. They *are* recoverable from $\mathcal I_{AL}$, which the SET models receive.
- Features marked **NEW** need data outside $\mathcal I_{AL}$.

**Therefore:**
- MLP **B > A** can reflect *alignment* (AL) as well as inductive bias. The **A-rf49** control (random functions with the same aligned access) and the **B-shuf** control separate the two.
- **SET-B > SET-A** is the clean test of **pure inductive bias**: both receive $\mathcal I_{AL}$.
- **C > B** tests **NEW** information.

We claim that disagreement features add information **only if** the controls show it. By default, they are treated as an inductive bias.

## 3. Pre-registered interpretation table

| Observed pattern (dev decisions, test confirmation) | Interpretation |
|---|---|
| B > A and B > A-rf49 and B > B-shuf | Designed, correctly aligned disagreement features help |
| B > A but B ≈ A-rf49 | Gain due to aligned access in general, not to the specific disagreement design |
| B > A but B ≈ B-shuf | Gain not due to parent–child structure (pooled distribution effects) |
| SET-B > SET-A | Explicit features provide useful inductive bias even with aligned inputs |
| SET-B ≈ SET-A ≥ B | A per-sentence learner can learn it; explicit features are unnecessary given SET |
| A×4 ≥ B | Capacity substitutes for disagreement features |
| C > B, and C > A-rf71 | Decomposition reliability contributes new information |
| None of the above | Disagreement is not predictive; report diagnostics only (H2b) and the fallback framing |

## 4. Validation against the taxonomy (E12)

On the annotated subset (test, evaluation only), with human cause labels T1–T13:
- multinomial logistic regression of cause on the features $\{\delta^e,\delta^x,D^\pm,J,W,\phi,\kappa,c^{lex},c^{num},\mu,\omega\}$;
- pre-specified contrasts: T1 vs T3 within $\mathcal D^+$; T2 vs T8 within $\mathcal D^-$.

**Results will be reported as associations.** They are **not causal explanations** of model decisions.
