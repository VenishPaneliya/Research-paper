# Claim-Level Annotation Strategy

**Stage 2 deliverable: a plan only.** No annotation has been performed. All effort figures are **planning assumptions**, to be replaced by values measured in the pilot (§9).

## 1. Why annotation is needed

The Stage 1 and Stage 2 dataset checks ([dataset_feasibility_analysis.md](dataset_feasibility_analysis.md)) show:
- Human response-level labels and span labels exist (RAGTruth), and sentence labels can be derived from the spans deterministically.
- Gold **claim-level** labels aligned with sentences and responses on LLM outputs are scarce. Factcheck-Bench is small and open-domain; EnokiQA's status is to be confirmed.

H2 asks whether disagreement reflects decomposition failure or genuine partial hallucination. That question cannot be answered without human judgements of (a) claim quality and (b) claim labels. The annotated subset is therefore an **evaluation and diagnostic set**, not training data.

## 2. Sample selection

- **Source pool:** the official **test split** of the primary dataset (proposed: RAGTruth; see the dataset feasibility analysis), so that annotated items never enter training or calibration.
- **Two strata, kept separate in reporting:**
  1. **Random stratum (about 60% of items):** stratified random sampling by task type × generator model × response label (hallucinated or not). This gives *unbiased* estimates of how often each disagreement type and decomposition error occurs.
  2. **Enriched stratum (about 40%):** oversamples sentences where frozen baseline verifiers disagree across levels ($|\Delta_i| > \tau$). These are computed **before** any fusion model is trained, so the selection cannot depend on the proposed method. This stratum gives enough disagreement cases for H2. Estimates from it are reported separately and never pooled with the random stratum without inverse-probability weighting.
- **Unit of annotation:** the full response. Every sentence and every claim of a selected response is annotated, so that the response, sentence and claim levels stay aligned.

## 3. Subset size and justification

- **Proposed target:** about **300 responses**, plus a **30-response pilot**.
- **Justification (a priori, assumptions stated):**
  - To estimate a claim-level proportion (e.g., the decomposition error rate) with a 95% CI half-width of ±5 percentage points at worst-case p = 0.5 requires $n \approx 385$ claims. If responses yield several claims each (**an assumption, to be measured in the pilot**), 300 responses comfortably exceed this. Claims within a response are clustered, so CIs must use a **cluster bootstrap** over responses, and the effective sample size will be smaller than the raw claim count.
  - For H2, the enriched stratum aims for at least 100 disagreement sentences per main direction ($\mathcal{D}^+$ and $\mathcal{D}^-$). If the pilot shows this is infeasible, H2 claims will be scaled back.
- The size is revised after the pilot from measured claims per response and minutes per response.

## 4. Atomic claim extraction guidelines

Claims are **model-proposed, then human-corrected**. Provenance is recorded per claim: `model_unchanged`, `model_edited`, `model_deleted` or `human_added`.

A valid claim must satisfy all of the following:
1. **Atomic:** one predicate-argument proposition. Conjunctions are split; a qualifier that changes the truth value stays attached.
2. **Decontextualized:** pronouns and definite descriptions are resolved using $R$; the claim must be interpretable alone (Molecular Facts' *decontextuality*).
3. **Minimal:** no information beyond what is needed for decontextualization is added (Molecular Facts' *minimality*).
4. **Faithful:** the sentence, read in the context of $R$, entails the claim. No new content.
5. **Complete:** the set of claims for a sentence jointly covers all its verifiable content.
6. **Modality and scope preserved:** negation, hedges ("may"), quantifiers, temporal and conditional scope are kept.
7. **Non-verifiable content** (opinions, instructions, discourse filler such as "Here is a summary:") is marked `non_verifiable` and excluded from factual labels, but recorded.

## 5. Claim-evidence alignment guidelines

- For each claim labelled E or X, annotators mark the **minimal evidence set** in $C$ (sentence IDs).
- Multi-hop evidence (two or more context sentences) is flagged.
- If the evidence lies outside the truncated window used by the verifier, the claim is flagged `long_context`. This uses offsets that are recorded but hidden from annotators.

## 6. Label definitions

| Label | Definition |
|---|---|
| `SUPPORTED` (E) | The context entails the claim. |
| `CONTRADICTED` (X) | The context entails the negation of the claim, or an incompatible value (wrong number, entity or date). |
| `INSUFFICIENT` (N) | The context neither entails nor contradicts the claim. This includes world-true but unmentioned facts. |
| `NON_VERIFIABLE` | Not a factual proposition. |

**Partial factuality.** Claims are atomic, so partial correctness is expressed at the **sentence** level, as a mix of claim labels. Annotators do **not** assign partial labels to single claims. If a claim seems "partly true", that is a decomposition error (it is not atomic) and is fixed by splitting.

**Ambiguous claims.** If a claim has more than one reasonable reading (ambiguous reference, vague quantifier), annotators label the **most plausible reading in the context of $R$** and set `ambiguous = true` with a note. Ambiguous items are analyzed separately; they are not dropped.

**Common knowledge.** The primary dataset's guideline is followed (assumption A-CK in the formal definition). The exact rule is quoted in the annotation manual once it has been checked against the dataset paper.

## 7. Decomposition error categories (per sentence)

| Code | Error | Example |
|---|---|---|
| D1 | **Omission:** sentence content not covered by any claim | "X founded Y in 1998 in Austin" gives claims only about founding and the year; the location is lost |
| D2 | **Hallucinated claim:** a claim not entailed by the sentence | The decomposer adds "Y is a tech company" |
| D3 | **Decontextualization failure:** unresolved or incorrectly resolved reference | "He resigned" with no antecedent, or the wrong antecedent |
| D4 | **Scope or modality loss:** negation, hedge, conditional or temporal scope dropped | "may reduce risk" becomes "reduces risk" |
| D5 | **Non-atomic claim:** several propositions in one claim | — |
| D6 | **Over-splitting:** a split that destroys the meaning needed for verification | Splitting a comparative ("A is larger than B") into independent facts |
| D7 | **Non-verifiable misclassified** as verifiable, or the reverse | — |

These categories match H2 and the disagreement taxonomy in [stage2_research_gap.md](stage2_research_gap.md).

## 8. Agreement, adjudication, quality control

- **Annotators:** at least **two** annotators. The user is one; a second annotator (a peer with NLP background) is **required** for agreement statistics. A third person, or a discussion between the two, adjudicates.
- **Double annotation:** 100% of the pilot, and **at least 30%** of the main set chosen at random; the rest is single-annotated with spot checks.
- **Metrics:**
  - Claim labels (3 classes plus `NON_VERIFIABLE`): **Krippendorff's α** (nominal) and **Cohen's κ**, with the confusion matrix.
  - Decomposition errors (multi-label per sentence): per-category κ, with prevalence reported so that the κ paradox can be read correctly.
  - Claim set agreement: alignment of the two annotators' claim sets, reported as the share of claims matched by mutual entailment judged by a third person, or by an exact edit-based match rule defined in the pilot.
  - Evidence: token-level or sentence-ID F1 between annotators.
- **Quality control:**
  - A written manual with at least 20 worked examples, fixed after the pilot.
  - Gold "sentinel" items (about 5%) with known answers.
  - Annotators blind to model predictions and to which stratum an item came from.
  - Disagreement logs reviewed weekly.
- **Thresholds (decided in advance):** if α < 0.67 on claim labels after the pilot, the guidelines are revised and the pilot repeated before the main round. The 0.67 threshold is a common convention for tentative conclusions (Krippendorff); it is not a guarantee of quality.

## 9. Effort estimate (planning assumption, to be measured)

| Item | Assumption | Basis |
|---|---|---|
| Minutes per response (correct claims + label + evidence) | 8–15 min | **Assumption.** Depends on response length and context length; to be measured in the pilot |
| Main set (300 responses × about 1.3 annotations) | about 50–100 person-hours | Derived from the assumption above |
| Pilot (30 × 2 annotators) | about 8–15 person-hours | Derived |
| Guideline writing and adjudication | about 15–25 hours | Assumption |

If measured effort exceeds the budget, the sample is reduced; the random stratum is protected first.

## 10. Separating human from automatic data

Release and report three tiers that are never merged in metrics:
1. **Human gold:** claims checked by humans and their labels.
2. **Rule-derived:** sentence labels obtained from human span labels by deterministic overlap.
3. **Model-generated:** raw decomposer claims and verifier scores. These are **features or predictions, never labels**.
