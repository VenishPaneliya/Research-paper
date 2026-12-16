# Disagreement Modeling Strategy

**Stage 3 deliverable.** This document extends the formal definition ([formal_problem_definition.md](formal_problem_definition.md) §4) and the taxonomy T1–T13 ([stage2_research_gap.md](stage2_research_gap.md) §2). It is a design. **No features have been computed.**

## 1. Level scores (inputs to disagreement)

A frozen 3-way verifier $f$ outputs $(P_\mathsf E, P_\mathsf N, P_\mathsf X)$ for a (premise, hypothesis) pair. The context is split into chunks $c_1,\dots,c_k$ ([proposed_methodology.md](proposed_methodology.md) §4). For any hypothesis $h$:

$$
e(h) = \max_{j} f_\mathsf E(c_j, h), \qquad x(h) = \max_{j} f_\mathsf X(c_j, h), \qquad n(h) = 1 - \max\{e(h), x(h)\}
$$

This is the chunk-max convention of AlignScore and MiniCheck. $e$ and $x$ are each a maximum over chunks, so $n$ is a derived "no decisive evidence" score, not a probability that sums to one with the other two.

A 2-way checker (backbone V2) supplies $e(h)$ only. Features that need $x$ are then dropped for V2, and this is reported.

- **Response:** $r_e = e(R)$, $r_x = x(R)$. $R$ is truncated or windowed if it exceeds the verifier's input limit, and the truncation is recorded.
- **Sentence $i$:** $p_{i,e} = e(s_i)$, $p_{i,x} = x(s_i)$.
- **Claim $(i,j)$:** $q_{ij,e} = e(a_{ij})$, $q_{ij,x} = x(a_{ij})$.

**Per-level score normalization.** Verifiers saturate near 0 and 1; AlignScore §3.2 and MiniCheck §4.1 both report this, and it is risk T11. Before any difference is taken, each level's logit is mapped through a per-level temperature fitted on the **fit split** only:

$$
\tilde e = \sigma\big(\mathrm{logit}(e)/T_\ell\big)
$$

This keeps differences between levels comparable. The raw (unnormalized) variant is an ablation.

## 2. Claim-implied sentence verdict

Under ideal decomposition (assumption A3), a sentence is supported iff all of its claims are supported, and contradicted iff at least one claim is contradicted:

$$
\hat p_{i,e} = \min_j \tilde q_{ij,e} \quad(\text{"weakest link"}), \qquad \hat p_{i,x} = \max_j \tilde q_{ij,x}
$$

The product $\prod_j \tilde q_{ij,e}$ (independence) is an ablation. If a sentence yields no claims ($k_i = 0$), a missing-indicator feature is set and the claim-implied verdict defaults to the sentence verdict, so the disagreement is 0. The frequency of $k_i = 0$ is reported.

## 3. Disagreement features

### 3.1 Sentence ↔ claim (the main signal)

| Symbol | Definition | Intended meaning |
|---|---|---|
| $\delta^{e}_i$ | $\tilde p_{i,e} - \hat p_{i,e}$ (signed, in $[-1,1]$) | > 0: the sentence looks supported but some claim does not. < 0: the reverse. |
| $\delta^{x}_i$ | $\hat p_{i,x} - \tilde p_{i,x}$ | > 0: a contradiction appears only after decomposition (candidate T1 or T9) |
| $D^{+}_i$ | $\tilde p_{i,e}\,(1-\hat p_{i,e})$ | Soft event: sentence supported **and** claim not supported ($\mathcal D^+$) |
| $D^{-}_i$ | $(1-\tilde p_{i,e})\,\hat p_{i,e}$ | Soft event: sentence not supported **and** all claims supported ($\mathcal D^-$) |
| $J_i$ | $\mathrm{JS}\big(\boldsymbol\pi_i \,\|\, \hat{\boldsymbol\pi}_i\big)$, where $\boldsymbol\pi=(e,x,n)$ is renormalized to sum to 1 | Total divergence between the distributions |
| $\mathrm{dir}_i$ | $\mathrm{sign}(\delta^e_i)\cdot\mathbb 1[\lvert\delta^e_i\rvert>\tau]$ | Categorical direction (diagnostics only; $\tau$ is set on the dev split) |

### 3.2 Response ↔ sentence and response ↔ claim

$$
\Delta^{RS}_e = \tilde r_e - \min_i \tilde p_{i,e}, \qquad \Delta^{RC}_e = \tilde r_e - \min_{i,j} \tilde q_{ij,e}, \qquad \Delta^{RS}_x = \max_i \tilde p_{i,x} - \tilde r_x
$$

A large positive $\Delta^{RS}_e$ means the whole response looks supported while some sentence does not. This is the dilution and surface-similarity pattern (T9), or truncation of the response-level input (T10).

### 3.3 Pooling to a fixed-size response vector

Responses have a variable number of sentences and claims. The pooled features, used by Models B and C, are:

- for each of $\{\delta^e_i, \delta^x_i, D^+_i, D^-_i, J_i\}$: **max**, **mean** and **top-2 mean** over sentences;
- the **counts** $\#\{i : D^+_i > \tau\}$ and $\#\{i : D^-_i > \tau\}$, normalized by $n$ (the number of sentences in the response);
- $\Delta^{RS}_e$, $\Delta^{RC}_e$ and $\Delta^{RS}_x$.

This gives about 20 disagreement features. The exact list is frozen in the Stage 5 configuration file.

**Set-model variant (F3).** Per-sentence feature vectors (level scores plus sentence disagreement, plus decomposition reliability for Model C) are passed to a shared per-sentence MLP. Attention pooling then combines the sentences into a response score. This variant also produces sentence-level predictions ([fusion_mechanism_comparison.md](fusion_mechanism_comparison.md)).

## 4. The "no new information" concern, addressed explicitly

**Concern.** $\delta$, $D^\pm$, $J$ and $\Delta$ are deterministic functions of the level scores. A capable enough model given the raw per-sentence and per-claim scores could learn them itself, so they add **no information** in the information-theoretic sense.

**Our position.** We accept this. Explicit disagreement features can help only in three ways, and each is tested separately:

| Mechanism | What it means | How it is isolated |
|---|---|---|
| (i) **Inductive bias / sample efficiency** | Low-capacity or data-limited models cannot easily form "sentence-max minus claim-min" cross terms from pooled scores, because pooling destroys the alignment between a sentence and its own claims | **Model B vs Model A at matched parameter count**, with learning curves at 10/25/50/100% of the fit split |
| (ii) **Pooling-order effect** | Pooled raw scores (max over sentences, min over claims) lose the parent-child pairing. Disagreement features are computed *per sentence before pooling*, so they carry **aligned** information that pooled raw scores do not contain. | **Control A-aligned:** Model A also receives the per-sentence raw score pairs $(p_i, \hat p_i)$, pooled the same way, so that any B advantage is due to the *difference transform*, not to alignment. |
| (iii) **New information** | Decomposition-reliability features (faithfulness, coverage, decontextualization) need **extra verifier calls**. They are not functions of the level scores. | **Model C vs Model B** |

**Capacity control.** Model A's hidden width is increased until its parameter count matches B and C, within ±5%. A **random-feature control** (A + random projections of its own inputs, matching B's feature count) checks that "more inputs" alone does not explain any B advantage.

**Interpretation rules (fixed in advance):**
- B > A-aligned at matched capacity, and B > A + random-features: the gain is due to **disagreement modelling** (mechanism i or ii).
- B ≈ A-aligned but B > pooled A: the gain is due to **alignment**, not disagreement. We report it that way.
- C > B: decomposition reliability adds **new information** (iii).
- No difference anywhere: disagreement is **not predictive**. H2b, the diagnostic analysis, can still hold (the fallback framing).

## 5. Distinguishing causes with disagreement plus reliability

Disagreement direction alone is ambiguous: $\mathcal D^+$ arises both from T1 (genuine) and T3/T4/T5 (decomposer). The expected joint signatures below are **hypotheses**, to be validated on the annotated subset (H2b).

| Cause (taxonomy ID) | Disagreement signature | Reliability signature | Other cue |
|---|---|---|---|
| Genuine partial hallucination (T1) | $\delta^x_i \gg 0$ or $D^+_i$ high | Faithfulness high, coverage high | Claim-level contradiction is confident |
| Surface similarity misleading (T9) | $D^+$ high; $\Delta^{RS}_e > 0$ | Faithfulness high | High TF-IDF/embedding overlap between sentence and context |
| Decomposer-introduced content (T3) | $D^+$ high, claim N (not X) | **Faithfulness low** for that claim | — |
| Lost context / coreference (T4) | $D^+$ high, claim N | Faithfulness mid; **decontextualization flag** set | Unresolved pronoun in the claim |
| Lost qualifier / scope (T5) | $D^+$, claim N or X | Faithfulness lowered (the hedge is not entailed); **qualifier-mismatch flag** | Modal or negation token mismatch |
| Missing factual information: omission (T2) or compositional error (T13) | $D^-$ high | **Coverage low** | — |
| Insufficient supporting evidence (T6) | Claim N while sentence E (or the reverse), depending on chunking | Faithfulness and coverage high | Chunk-max vs full-window score gap; evidence spans several chunks |
| Verifier error (T8) | Any direction, no pattern | Reliability high | **Disagreement between V1 and V2**; high entropy |
| Long-context truncation (T10) | $\Delta^{RS}_e < 0$ (response N, sentences E) | — | Input length above the verifier limit |
| Saturated verifier (T11) | Large \|δ\| with extreme probabilities | — | Compare raw vs normalized δ |
| Gold label noise (T12) | Model flags it, gold says clean | Reliability high | Check on the annotated subset |

## 6. Validation plan

1. **Predictive (H2a):** the factorial comparisons A, A-aligned, A+random, B, C, as described in [experimental_design.md](experimental_design.md) E5 and E6.
2. **Diagnostic (H2b):**
   - On the annotated subset, a multinomial logistic regression of the human-attributed cause on the disagreement and reliability features, with cluster-robust standard errors by response.
   - Per-cause odds ratios with CIs.
   - Pre-specified contrasts: T1 vs T3 within $\mathcal D^+$; T2 vs T8 within $\mathcal D^-$.
3. **Oracle decomposition** (added after the reviewer simulation): on the annotated subset, replace the model's claims with **human-corrected claims** and recompute the claim-level scores. This measures how much of the claim-level error and the disagreement is caused by decomposition errors.
