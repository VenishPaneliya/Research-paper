# Annotation Protocol

**Stage 3 deliverable. This document supersedes [claim_annotation_strategy.md](claim_annotation_strategy.md)** (Stage 2): the label definitions and error codes are kept, and sampling, workload and the single-annotator protocol are revised. **No annotation has been performed.** All effort figures are **planning assumptions**, to be replaced by values measured in the pilot.

## 1. Key revision: annotate sampled sentences, not whole responses

Annotating every sentence of about 300 test responses is not feasible:
- Responses average about 8 sentences in RAGTruth **train** (descriptive statistic; [notes/stage3_ragtruth_train_stats.py](notes/stage3_ragtruth_train_stats.py)).
- Assuming 2–3 claims per sentence (unmeasured), about 300 responses would mean about 2,400 sentences and about 5–7k claims.
- That is far beyond a feasible single-annotator budget.

**Revised design:**
- The **unit is the sentence**, together with its claims.
- Sentences are sampled from about 300 test responses, at most 2 per response.
- Response-level gold labels already exist (RAGTruth human labels), so whole-response annotation is not needed for the research questions.

| Stratum | Selection | Target | Purpose |
|---|---|---|---|
| **Random (R-str)** | 300 test responses, **at most 1 per source** (so 300 of the 450 sources), stratified by task × generator × response label. From each, **1 sentence chosen uniformly at random**. | 300 sentences | **Unbiased** frequencies of decomposition errors and disagreement causes; gold claim labels for estimating accuracy |
| **Enriched (E-str)** | Sentences from test responses with $\lvert\delta^e_i\rvert > \tau$ or a high $J_i$. These are computed with the **frozen V1 pipeline before any fusion training**; τ is set on dev. Balanced by direction: about 125 $\mathcal D^+$ and about 125 $\mathcal D^-$. The same 300 responses are preferred (as a second sentence); other test responses are used only if needed. | about 250 sentences | Enough disagreement cases for H2b |

- **Total:** about 550 sentences from about 300–400 responses. The user's "approximately 300 responses" is met.
- **Selection uses features only, never labels or results.** The annotated subset is an evaluation-only part of the test set. It is never used for training, tuning, thresholds or calibration.

### 1.1 Size justification
- **Random stratum (n = 300 sentences):**
  - A proportion such as a decomposition-error rate gets a 95% CI half-width of at most about ±5.7 percentage points (worst case p = 0.5). At most one sentence per response minimizes clustering.
  - With about 2–3 claims per sentence (an assumption), this gives roughly 600–900 claims. Claim-level accuracy CIs use a cluster bootstrap over sentences.
- **Enriched stratum (about 125 per direction):** this can detect an odds ratio of about 2.5 between a binary cue (e.g., low coverage) and a cause category with about 80% power, *if* the cue prevalence is about 30–50%. That is a rough planning calculation, to be revised once the pilot gives base rates.

## 2. Pilot (30 responses)

- **Revised in Stage 4:** 30 responses from the **dev split** (RAGTruth train-derived), chosen at random and stratified by task. The pilot informs design decisions (gates G3 and G4, and the validation checks V1–V4 on decomposition quality). Drawing it from test would leak test information into the architecture. The main annotated subset stays in test and is used for evaluation only.
- From each: 1 random sentence and 1 enriched sentence where available. **About 50–60 sentences.**
- **Goals:**
  1. Measure the minutes per sentence.
  2. Measure claims per sentence and the decomposition-error base rates.
  3. Revise the guidelines.
  4. Measure inter-annotator (protocol 2H) or intra-annotator (protocol 1H) agreement.
- **Go/no-go:**
  - If claim-label α ≥ 0.67 (Krippendorff's conventional threshold for tentative conclusions), proceed.
  - Otherwise revise the guidelines and run one more pilot of 20 sentences.
  - If reliability is still below the threshold, scale the annotation claims down and report the subset as exploratory.

## 3. Annotation phases (per sentence)

**Phase 1, blind** (no model outputs shown). The annotator sees the context, the full response with the target sentence highlighted, and the model-proposed claims.
1. **Sentence label:** SUPPORTED / CONTRADICTED / INSUFFICIENT / NON_VERIFIABLE / MIXED (at least two claims with different labels). Also an **ambiguity flag**, set when the annotator is unsure whether the context supports or contradicts the sentence.
2. **Claim correction:** for each model claim, mark `keep / edit / delete`, and add any missing claims (`human_added`). The rules are the claim validity rules in claim_annotation_strategy.md §4: atomic, decontextualized, minimal, faithful, complete, scope preserved.
3. **Decomposition error codes per sentence** (multi-label): D1 omission; D2 hallucinated claim; D3 decontextualization failure; D4 scope or modality loss; D5 non-atomic; D6 over-splitting or compositional loss; D7 verifiability misclassified. These are judged on the **original model claims**, before correction.
4. **Claim labels:** for every corrected claim, SUPPORTED / CONTRADICTED / INSUFFICIENT / NON_VERIFIABLE, plus an ambiguity flag.
5. **Evidence:** the IDs of the context sentences that form the minimal evidence for each SUPPORTED or CONTRADICTED claim, and a multi-hop flag.

**Phase 2, unblinded** (enriched sentences, plus any random-stratum sentences that show disagreement).
6. The model's sentence-level and claim-level verdicts are shown.
7. **Disagreement cause attribution (T1–T13).** A **deterministic rule first proposes** a cause from the Phase-1 gold labels. For example: a claim gold-labelled CONTRADICTED with no D2–D5 error gives T1; D2 gives T3; D1 gives T2. The annotator **confirms or overrides** the proposal and resolves residual categories, such as verifier error (T8), label noise (T12) and evidence-selection failure (T6), with a short note.

Recording both the rule's proposal and the human decision means the share of human overrides can be reported.

## 4. Guidelines (summary)

The full manual is drafted in Stage 5, with at least 20 worked examples.
- **Contradicted vs unsupported:**
  - CONTRADICTED requires that the context *entails the negation* or an *incompatible value*.
  - Silence in the context is INSUFFICIENT.
  - World knowledge that is true but absent from the context is INSUFFICIENT. This follows RAGTruth's "baseless information" category. The exact RAGTruth guideline will be quoted after checking the paper's appendix.
- **Ambiguity:** label the most plausible reading in the context of the response, and set `ambiguous = true`. Never force a label to look decisive. Ambiguous items are analysed separately.
- **Partial factuality:** expressed only at sentence level (MIXED), never within a claim. A "partly true" claim must be split.
- **Lost qualifiers:** if a claim drops a hedge, negation or quantifier, code **D4**. Then label the *corrected* claim.
- **Missing information:** content that the decomposition omitted is coded **D1**. The annotator adds the missing claim and labels it.

## 5. Two annotation protocols

### Protocol 2H: two independent human annotators (preferred if a second annotator becomes available)
- Both annotate the **entire pilot** independently.
- **At least 30%** of the main set (random selection across both strata) is double-annotated; the rest is single-annotated.
- **Agreement measures:**
  - Krippendorff's α for claim labels, sentence labels and per-code decomposition errors, with prevalence reported.
  - Cohen's κ for binary codes.
  - Claim-set agreement: the proportion of claims matched under the alignment rule fixed in the pilot.
  - Evidence: F1 over sentence IDs.
- **Adjudication:** the two annotators discuss and resolve each disagreement. Unresolved items go to a third person if available; otherwise they are marked `unresolved` and excluded from the gold analyses, with their count reported.
- **Reporting:** "two independent human annotators; α = … on n = … double-annotated items".

### Protocol 1H: a single human annotator (the fallback; designed so the project does not depend on a second person)
- **Intra-annotator reliability:**
  - A random 20% of items (including the pilot) is **re-annotated blind after a washout of at least 14 days**.
  - Intra-rater α and κ are reported.
  - This measures *consistency*, not *inter-subjective validity*, and the paper will say so.
- **External consistency check (informational only):**
  - Agreement between our sentence labels and RAGTruth's **span-projected sentence labels**, which come from different, professional annotators.
  - This is *not* an independent replication of our protocol, because the label definitions differ, and RAGTruth may under-label.
- **Optional LLM "second reader", used for flagging only:**
  - A local open-weight model, never an API, gives its own labels.
  - Every disagreement between it and the human is **re-examined by the human**. The re-examination step and how often labels changed are logged.
  - **The LLM is never counted as an annotator, and its labels are never reported as human labels or as agreement statistics.**
- **Self-adjudication:** decisions follow a written decision log. Every rule added during annotation is applied retroactively to all items, and how many items changed is reported.
- **Optional spot check:** if anyone with NLP background can spare 2–3 hours, they label a random 40–60 sentences. Agreement is reported as a *limited external check*.
- **Reporting:** "single expert annotator; intra-annotator α = …; external comparison with RAGTruth labels …". Conclusions from H2b are then framed as **diagnostic evidence from a single annotator**.

## 6. Quality control (both protocols)

- **Sentinels:** about 5% of items with predetermined answers, written during the pilot. The sentinel accuracy is reported.
- **Blinding:** in Phase 1, annotators are blind to model outputs and to which stratum an item comes from. Phase 2 is explicitly unblinded.
- **Order:** items are presented in random order, interleaving strata and tasks.
- **Fatigue limit:** at most 2 hours per session, with timestamps logged.
- **Tooling:** a simple, versioned spreadsheet or Label Studio schema. Each record stores annotator ID, timestamp, guideline version and item ID.
- **Provenance tiers** are kept separate in every file:
  - human gold;
  - rule-proposed, then human-confirmed;
  - human-corrected claims vs model-original claims;
  - model features (never labels).

## 7. Workload estimate (assumptions, to be measured in the pilot)

| Item | Assumption | Hours (1H) | Hours (2H, per annotator) |
|---|---|---|---|
| Guideline writing and worked examples | — | 12–20 | 12–20 (shared) |
| Pilot, about 55 sentences × 5–7 min | Slower while learning | 5–7 | 5–7 each |
| Main Phase 1, about 550 sentences × 3–5 min | Includes claim correction, labels and evidence | 28–46 | 28–46 (A1); 9–14 (A2 on 30%) |
| Phase 2, about 300 disagreement sentences × 1–2 min | — | 5–10 | 5–10 (A1) |
| Intra-rater re-annotation, 20% (1H) | — | 6–10 | — |
| Adjudication | — | 2–4 (self) | 4–8 joint |
| **Total** | | **about 58–97 h** | **A1 about 58–90 h; A2 about 28–41 h** |

If the pilot measurements exceed these figures, the **enriched stratum is reduced first**, and the random stratum is protected.
