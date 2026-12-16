# Decomposition Quality Architecture

**Stage 4 deliverable. This document finalizes [decomposition_quality_strategy.md](decomposition_quality_strategy.md).** Equations refer to [mathematical_formulation.md](mathematical_formulation.md) Eqs. 12–16. All quality scores are **automatic estimates, never ground truth**.

## 1. Check 1: sentence-to-claim faithfulness

**Purpose.** Does each claim follow from its parent sentence, given only the permitted context?

**Definition:**
- Premise $P_i$ is $[Q]_{\text{QA}} \oplus s_{i-1} \oplus s_i$ (Eq. 4). Hypothesis is $a_{ij}$. V1 then gives $(P_E,P_N,P_X)$.
- **Faithfulness score** $\phi_{ij}=P_E$; **faithfulness contradiction** $\phi^x_{ij}=P_X$ (Eq. 12).
- **Claim-level reliability:** $\rho_{ij}=\phi_{ij}$, used in Model D (Eq. 32) and in the reliability-conditioned features (Eq. 24).
- **Aggregation over the claims of a sentence:** $\phi^{\min}_i=\min_j\phi_{ij}$ (the weakest claim) and $\phi^{x,\max}_i=\max_j\phi^x_{ij}$.
- **Aggregation over the response:** min and mean of $\phi^{\min}$; max and mean of $\phi^{x,\max}$ (G-Q, Q1–Q4).

**Why $P_i$ and not the whole response?** The claim extractor may use the whole response to resolve references. Restricting the premise to the previous sentence (plus the question for QA) makes resolutions drawn from distant text look *unsupported* ($\phi$ low, $P_N$ high) rather than contradicted. That is intended: a distant resolution is a weaker, riskier one. The pilot measures how often this misfires (validation V3 in §4), and $P_i$ can be widened to two previous sentences **on dev evidence only**.

**What Check 1 can detect (expected behaviour; to be validated):**

| Error | Example | Expected signal |
|---|---|---|
| Invented claim (D2) | Sentence: "The café opened in 2011." Claim: "The café is family-owned." | $P_N$ high, $\phi$ low |
| Changed entity | "...in **Leeds**" becomes "...in **Leicester**" | $\phi^x$ high |
| Numerical error | "14 stores" becomes "41 stores" | $\phi^x$ high (if the NLI model handles numbers), and $c^{num}<1$ |
| Lost qualifier (D4) | "**may** expand" becomes "will expand" | $\phi$ reduced. **NLI models often miss modality**, so the lexicon flag $\mu$ backs this up. |
| Altered modality or negation | "did **not** close" becomes "closed" | $\phi^x$ high, $\mu=1$ |

**Known weakness.** $\phi$ judges *entailment*, so it cannot detect *omissions*. A claim that is faithful but incomplete still scores high. Check 2 covers omissions.

## 2. Check 2: claim coverage

**Purpose.** Do the claims *collectively* preserve the factual content of the sentence?

**Combined representation:**
- Claims are concatenated, in extraction order, as separate sentences: "$a_{i1}$. $a_{i2}$. …".
- Exact duplicates are removed beforehand ([claim_extraction_architecture.md](claim_extraction_architecture.md) §6).
- If the concatenation exceeds 256 V1 tokens, it is split into packed groups. Coverage is not computed for a split group: $\kappa_i$ is set to its fit mean and flagged. The pilot measures how rare this is.

**Coverage signals (four, deliberately heterogeneous):**

| Signal | Definition | What it captures | Its blind spot |
|---|---|---|---|
| $\kappa_i$ (NLI coverage) | $P_E(\text{concat},s_i)$ (Eq. 13) | Semantic entailment of the whole sentence by the claims | **Limitations below** |
| $\kappa^x_i$ | $P_X(\text{concat},s_i)$ | The claims contradict the sentence (e.g., negation flipped) | Rare |
| $c^{lex}_i$ | Content-lemma recall (Eq. 14) | Missing entities, predicates and attributes (**missing factual information**) | Paraphrase gives false "missing"; it cannot see logical relations |
| $c^{num}_i$ | Numeral and date recall | Missing or changed numbers and dates | Spelled-out vs digit forms; mitigated by canonicalization |

**Redundant claims.** Exact and near duplicates (normalized string equality) are removed before coverage. Redundant paraphrases inflate neither $c^{lex}$ (a set intersection) nor $\kappa$ (entailment is monotone in the premise). The structural ratio $\rho^{len}$ flags excessive verbosity.

**Incomplete decomposition.** This shows up as low $\kappa$ **or** low $c^{lex}$/$c^{num}$. Neither alone is treated as decisive. Model C sees all of them, and the human D1 labels (omission) validate them.

**Response-level aggregation:** min and mean of $\kappa$; max of $\kappa^x$; min and mean of $c^{lex}$; min of $c^{num}$ (G-Q, Q5–Q10).

### 2.1 Limitations of "concatenate the claims and run NLI"

1. **Logical and relational content is lost.**
   - Example sentence: "A is larger than B, so C closed."
   - Example claims: "A is large", "B is smaller", "C closed".
   - The claims may *entail* most words of the sentence but not the comparison or the causal link. Whether NLI marks this as non-entailment is uncertain.
   - This is the compositional error T13 (code D6). $c^{lex}$ does not catch it either, because all the words are present. **Coverage is weakest exactly here.** That is stated as a limitation and measured on the annotated subset, as κ's AUROC for D6.
2. **Negation and scope.** A claim set that drops a negation may still score as entailing a negated sentence if the NLI model under-weights negation. $\kappa^x$ and $\mu$ provide redundancy.
3. **Long premises.** Many claims form a long premise. NLI models are known to degrade with premise length, so κ may be noisier for complex sentences. κ is reported stratified by $k_i$.
4. **Self-assessment.** The same NLI family judges both claims and coverage, so errors may correlate with V1's verification errors. The lexical and numeric signals are independent of NLI by design.
5. **Paraphrase.** Correct paraphrasing lowers $c^{lex}$ without any real omission. κ is robust to paraphrase, so the two signals are complementary.

**Conclusion.** No single automatic coverage measure is valid on its own. The **combination** is what Model C uses, and its validity is an **empirical question** answered by V2 and V4 below. If a signal fails its validation on dev-pilot data, it is dropped *before* test evaluation, and the change is documented.

## 3. Shared-error mitigation

| Risk | Mitigation |
|---|---|
| φ and κ share the V1 backbone with verification | (i) Non-NLI signals ($c^{lex}$, $c^{num}$, $\mu$, $\omega$); (ii) ablation **E8-Qbackbone**: compute φ and κ with the DeBERTa-v3-**base** NLI model instead, and compare; (iii) the V2 runs use V1 for Q, so they are partly independent |
| The quality signals are judged against the extractor's own output | Human D1–D7 labels serve as the external reference |

## 4. Validation plan (annotated data)

| ID | Check | Data | Metric | Decision rule (fixed in advance) |
|---|---|---|---|---|
| V1 | φ detects D2/D4 (invented or altered claims) | **Dev pilot** (about 55 sentences), then the test subset (evaluation only) | AUROC of $1-\phi^{\min}_i$ for D2∨D4 | If pilot AUROC < 0.60, φ is flagged *weak* and its share of Model C's gain is reported. It is not dropped, because pilot n is small. |
| V2 | κ, $c^{lex}$, $c^{num}$ detect D1 and D6 (omission, compositional) | Same | AUROC of $1-\kappa_i$, $1-c^{lex}_i$, and their mean | The same rule. A signal is **dropped** only if its pilot AUROC is < 0.5 and its CI excludes 0.6. |
| V3 | Permitted-context choice for φ | Dev pilot | False "unsupported" φ on human-faithful claims | If more than 20% of faithful claims have $\phi<0.5$ because of distant references, widen $P_i$ to two previous sentences |
| V4 | μ and ω flag precision | Dev pilot | Precision for D4 and D3 | Precision < 0.5 means the flag is dropped (as in the Stage 3 rule) |
| V5 | Oracle decomposition | Test subset | Change in claim-level accuracy; change in disagreement rate (human-corrected vs model claims) | Descriptive (E12) |

**All automated quality scores remain *features*.** Human D-codes are the only reference for decomposition quality.
