# Formal Problem Definition

**Stage 2 deliverable.** This document defines the task, the notation and the quantities to be estimated. It deliberately does **not** fix a neural architecture; that is Stage 4. All statements are definitions or assumptions, not results.

---

## 1. Setting: context-grounded factual consistency

### 1.1 Inputs

- **Supporting context** $C$: a text, or a set of retrieved passages, given to the generator. It is segmented into premise units $C = (c_1,\dots,c_m)$, which may be sentences or fixed-length chunks.
- **Generated response** $R$: the LLM output produced when the generator is conditioned on $C$ and an instruction or question $Q$.
- **Sentences** $S(R) = (s_1,\dots,s_n)$: the output of a fixed, deterministic sentence segmenter $\sigma$, so $S(R)=\sigma(R)$.
- **Atomic claims** $A_i = \{a_{i1},\dots,a_{ik_i}\} = \delta(s_i;\,R)$: the output of a claim decomposer $\delta$ applied to sentence $s_i$, with the rest of $R$ available for resolving references. The full claim set is $A = \bigcup_i A_i$.
- **Parent map** $\pi : A \to \{1,\dots,n\}$, with $\pi(a_{ij}) = i$. Every claim has exactly one parent sentence. Claims that span several sentences are assigned to the sentence containing their main predicate. This is an assumption; see §6.

A claim is a **decontextualized proposition**: a declarative statement whose truth conditions can be evaluated without $R$. Pronouns are resolved and implicit arguments made explicit.

### 1.2 The verification relation

For a hypothesis $h$ (the response, a sentence or a claim) and a premise $P \subseteq C$, define the gold relation

$$
y(h, P) \in \{\mathsf{E}, \mathsf{X}, \mathsf{N}\}
$$

- $\mathsf{E}$ (**entailed / supported**): a careful reader of $P$ would infer that $h$ is true.
- $\mathsf{X}$ (**contradicted**): a careful reader of $P$ would infer that $h$ is false.
- $\mathsf{N}$ (**insufficient evidence / unsupported / baseless**): $P$ neither entails nor contradicts $h$.

**Evidence.** For a supported or contradicted hypothesis, the evidence is a minimal subset $e(h) \subseteq C$ such that $y(h, e(h)) = y(h, C)$. Evidence can be spread across several units $c_j$ (multi-hop).

### 1.3 Contextual factual consistency vs. open-world correctness

These two notions must be kept apart.

| Notion | Definition | In scope? |
|---|---|---|
| **Contextual consistency** | $h$ is consistent iff $y(h, C) = \mathsf{E}$ | **Yes**: this is the target |
| **Open-world correctness** | $h$ is true in the world $W$ | **No**: future extension |

The two can diverge in both directions:
- A claim can be *true in the world* yet $y = \mathsf{N}$, because the context is silent. Under our definition this is a hallucination (RAGTruth calls it "baseless information").
- A claim can be *entailed by $C$* yet false in the world, because the context itself is wrong. Under our definition this is **not** a hallucination.

**Assumption A-CK (common knowledge).** Annotation guidelines often tolerate trivial world knowledge, such as "Paris is in France". Whether a dataset does so must be checked per dataset; it is not assumed here. Our formal task follows whatever the dataset's guideline specifies, and that choice is recorded as a validity threat.

### 1.4 Hallucination types

- **Contradicted claim:** $y(a, C) = \mathsf{X}$. This is an intrinsic, or "conflict", hallucination.
- **Unsupported claim:** $y(a, C) = \mathsf{N}$. This is an extrinsic, or "baseless", hallucination.
- **Hallucinated sentence:** $Y_{s_i} = 1$ iff $s_i$ contains at least one contradicted or unsupported proposition.
- **Hallucinated response:** $Y_R = 1$ iff some sentence is hallucinated, that is, $Y_R = \max_i Y_{s_i}$.
- **Hallucinated fraction:** $\rho(R) = |\{a \in A : y(a,C) \neq \mathsf{E}\}| \,/\, |A|$.
- **Partially hallucinated response:** $0 < \rho(R) < 1$, and in practice $\rho$ is small. When only span labels exist, as in RAGTruth, we use a proxy $\tilde\rho$: the fraction of response characters covered by hallucination spans. This proxy must be reported as a proxy.

---

## 2. Ground-truth labels

| Level | Label | Source (to be confirmed per dataset in [dataset_feasibility_analysis.md](dataset_feasibility_analysis.md)) |
|---|---|---|
| Response | $Y_R \in \{0,1\}$ | Human (RAGTruth, Factcheck-Bench) |
| Sentence | $Y_{s_i} \in \{0,1\}$ | **Derived** from human span labels: $Y_{s_i}=1$ iff a gold span overlaps $s_i$. This is deterministic but depends on $\sigma$. |
| Claim | $Y_{a} \in \{\mathsf{E},\mathsf{X},\mathsf{N}\}$ | Human only on the annotated subset ([claim_annotation_strategy.md](claim_annotation_strategy.md)). Otherwise unavailable. |

**Label provenance must always be recorded:** human, derived by a deterministic rule from human labels, or model-generated. Model-generated labels are never used as gold test labels.

---

## 3. Verification scores (what the system computes)

Let $f_\theta(h, P) \in \Delta^2$ be a **frozen** verifier that outputs a probability vector $(p^{\mathsf{E}}, p^{\mathsf{N}}, p^{\mathsf{X}})$. A two-way verifier, such as MiniCheck or AlignScore's binary head, gives $p^{\mathsf{E}}$ and $1-p^{\mathsf{E}}$ only. Let $\varepsilon(h, C) \subseteq C$ be an evidence selector. It returns all of $C$ if $C$ fits the verifier's context window, and otherwise the top-$k$ chunks.

| Level | Score | Definition |
|---|---|---|
| Response | $\mathbf{r}$ | $f_\theta(R, \varepsilon(R,C))$, or a chunked variant, e.g. $\max_j p^{\mathsf{E}}(R, c_j)$ |
| Sentence | $\mathbf{p}_i$ | $f_\theta(s_i, \varepsilon(s_i,C))$ |
| Claim | $\mathbf{q}_{ij}$ | $f_\theta(a_{ij}, \varepsilon(a_{ij},C))$ |

**Fixed aggregators** (the baselines for H3). $g(\{x\})$ is one of:
- mean;
- min;
- max of the hallucination probability;
- geometric mean;
- product under independence;
- any-contradiction: $\mathbb{1}[\max x^{\mathsf{X}} > \tau]$, as in HallDetect;
- SummaC-style histogram plus a learned 1-D convolution, the only learned aggregator found in Stage 1, which operates within a single level.

---

## 4. Cross-granularity disagreement

**Claim-implied sentence support.** Under the idealized assumption that decomposition is faithful and complete (§6), $s_i$ is supported iff all its claims are supported. A claim-implied estimate is

$$
\hat p_i^{\mathsf{E}} \;=\; g_{\text{claim}\to\text{sent}}\big(\{q_{ij}^{\mathsf{E}}\}_{j}\big), \quad \text{e.g. } \min_j q_{ij}^{\mathsf{E}} \ \text{or}\ \textstyle\prod_j q_{ij}^{\mathsf{E}}.
$$

**Sentence-level disagreement.** The signed form keeps the direction; the divergence form captures differences in the full distribution:

$$
\Delta_i \;=\; p_i^{\mathsf{E}} - \hat p_i^{\mathsf{E}} \in [-1, 1], \qquad D_i^{\mathrm{JS}} = \mathrm{JS}\big(\mathbf{p}_i \,\|\, \hat{\mathbf{p}}_i\big)
$$

**Response-level disagreement.** Defined analogously:

$$
\Delta_R = r^{\mathsf{E}} - g_{\text{sent}\to\text{resp}}(\{p_i^{\mathsf{E}}\}).
$$

**Directional disagreement events** at threshold $\tau$:

- $\mathcal{D}^{+}_i$: the sentence is supported ($p_i^{\mathsf{E}} > \tau$) but some claim is not ($\min_j q_{ij}^{\mathsf{E}} < \tau$). Possible causes: the sentence-level verifier is fooled by surface similarity, or the decomposer hallucinated a claim.
- $\mathcal{D}^{-}_i$: the sentence is not supported but all claims are. Possible causes: an omission in the decomposition, lost context or scope, or the sentence-level verifier failing on long inputs.

**Central question of H2.** Is $Y$ conditionally dependent on the disagreement given the scores? Formally, is

$$
I\big(Y ;\, \Delta \,\big|\, \mathbf{r}, \{\mathbf{p}_i\}, \{\mathbf{q}_{ij}\}\big) > 0 \;?
$$

If a flexible enough function of the raw scores can already represent $\Delta$, explicit disagreement features add nothing. Because $\Delta$ is a deterministic function of the scores, the operational version of H2 is narrower: **does an explicitly parameterized disagreement term improve a model class of fixed capacity, or improve sample efficiency?** This makes H2 a claim about *inductive bias*, not about information-theoretic content, and it must be framed that way. See [research_questions_hypotheses.md](research_questions_hypotheses.md).

---

## 5. Hallucination probability and calibration

The detector outputs $\hat\eta_R = h_\phi(\mathbf{z}(C,R)) \in [0,1]$ and, optionally, $\hat\eta_{s_i}$, where $\mathbf{z}$ collects the multi-level scores and disagreement features. Only $\phi$ is trained; $\theta$ (the verifiers) and $\delta$ (the decomposer) are frozen.

- **Target:** $\hat\eta_R \approx \Pr(Y_R = 1 \mid C, R)$.
- **Perfect calibration:** $\Pr(Y_R = 1 \mid \hat\eta_R = p) = p$ for all $p \in [0,1]$.
- **Expected Calibration Error** over $M$ equal-mass bins $B_m$:
  $$\mathrm{ECE} = \sum_{m=1}^{M} \tfrac{|B_m|}{N}\,\big|\,\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\,\big|$$
  We report equal-width and equal-mass variants plus a bootstrap CI, because ECE depends on the binning.
- **Brier score:** $\frac{1}{N}\sum (\hat\eta - Y)^2$. It is a proper scoring rule, so it is preferred as the primary calibration metric.
- **Training objective (framework-level):** a proper scoring rule, such as log loss, on a training split. Post-hoc calibration (temperature, Platt or isotonic) is fit on a **separate calibration split**, never on the test split.

### 5.1 Kinds of uncertainty (must not be conflated)

| Kind | Meaning | Where it appears |
|---|---|---|
| Label class $\mathsf{N}$ | The context lacks the evidence. This is a property of $(h, C)$, **not** model uncertainty. | Gold labels |
| Aleatoric / annotation uncertainty | Annotators legitimately disagree | Inter-annotator agreement; soft labels |
| Verifier (epistemic) uncertainty | $f_\theta$ is unsure: high entropy of $\mathbf{p}$ | Score features |
| Decomposition uncertainty | $\delta$ may be unfaithful or incomplete | Disagreement features; claim-annotation subset |
| Predictive calibration | Whether $\hat\eta$ matches empirical frequencies | ECE, Brier, reliability diagrams |

---

## 6. Assumptions and limitations

| ID | Assumption | Consequence if violated |
|---|---|---|
| A1 | $C$ is the sole reference for truth (contextual consistency) | World-true but unsupported content counts as hallucination; this follows the dataset definition |
| A2 | $\sigma$ is deterministic and fixed for all methods | Sentence labels derived from spans depend on $\sigma$, so it must be reported |
| A3 | Decomposition is **faithful** ($s_i \models \bigwedge_j a_{ij}$) and **complete** ($\bigwedge_j a_{ij} \models s_i$), given the context of $R$ | Violations are exactly the decomposition errors in the disagreement taxonomy; they are measured, not assumed away |
| A4 | Each claim has one parent sentence | Claims spanning several sentences are rare; their frequency is measured on the annotated subset |
| A5 | Verifier and decomposer are frozen and shared across all compared aggregators | This is what isolates the effect of fusion (risk R-06) |
| A6 | Product aggregation assumes conditional independence of claim errors | A known approximation; the learned fusion relaxes it |
| A7 | Gold labels reflect contextual consistency under each dataset's guideline | Guideline differences across datasets cause label shift (risk R-13) |

**Out of scope:** open-world fact-checking, web retrieval, sampling multiple responses, generation-time mitigation, and multilingual data.
