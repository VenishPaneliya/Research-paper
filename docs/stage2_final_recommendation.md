# Stage 2: Final Recommendation

**Date:** 2026-12-16
**Decision: REVISE, then proceed to Stage 3 with the revised framing** (see §10). No experiments, training or annotation have been performed. Everything below is a plan or a hypothesis.

Supporting documents:
- [stage2_research_gap.md](stage2_research_gap.md)
- [closest_work_fulltext_analysis.md](closest_work_fulltext_analysis.md)
- [novelty_comparison_matrix.md](novelty_comparison_matrix.md)
- [research_questions_hypotheses.md](research_questions_hypotheses.md)
- [formal_problem_definition.md](formal_problem_definition.md)
- [dataset_feasibility_analysis.md](dataset_feasibility_analysis.md)
- [claim_annotation_strategy.md](claim_annotation_strategy.md)
- [research_risks_and_mitigation.md](research_risks_and_mitigation.md)

---

## 1. The strongest verified research gap

> In context-grounded hallucination detection, hierarchical systems (RT4CHART, Enoki, HallDetect) verify at fine granularity and combine verdicts with **fixed rules**. Learned and calibrated fusion exists only **within a single level or in closed-book settings** (SummaC-Conv, HALT-RAG, Chauhan et al. 2026). Meanwhile, published evidence **conflicts about which granularity is most reliable** (MiniCheck, Enoki Table 9, Bouchard et al., Hu et al.). **No verified work treats disagreement between response-, sentence- and claim-level verdicts as a signal.** No verified work tests whether conditioning a learned, calibrated fusion on that disagreement, and on cheap decomposition-quality signals, improves detection and probability reliability over the strongest single level and the best fixed rule under identical verifiers.

**Scope of this claim.** It holds for the literature we found and read, from 2022 to 16 December 2026; full text was read for all closest competitors. It is not a claim of absolute novelty, and the search **must be re-run** before Stage 3 sign-off and before submission (risk R-17).

## 2. Recommended research title

**"When Granularities Disagree: Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection"**

Reasons for changing the provisional title:
- "Multi-Granularity Evidence Fusion" alone overlaps with Enoki ("Multi-Level") and HallDetect.
- The defensible core is *disagreement*, so the title should lead with it.
- "Context-grounded" states the scope honestly. "Factual hallucination" in general would imply open-world fact-checking.

## 3. Primary research question

> **When response-, sentence- and claim-level grounded verification disagree, what causes the disagreement, and does explicitly modelling it in a learned, calibrated fusion improve hallucination detection and probability reliability beyond the strongest single granularity and the best fixed aggregation rule?**

## 4. Proposed methodological contributions (candidates; to be validated)

1. **C1. Disagreement-aware fusion formulation.** Signed and divergence-based cross-level disagreement features, plus cheap **decomposition-quality signals** (claim faithfulness: NLI(sentence ⊨ claim); claim coverage: NLI(∧claims ⊨ sentence)), feed a deliberately **low-capacity**, calibrated fusion head over *frozen* grounded verifiers.
2. **C2. A controlled empirical study** that isolates the fusion effect:
   - identical cached scores;
   - granularity ablations;
   - learned fusion vs tuned fixed rules, including the competitors' rules re-implemented on our scores;
   - a random-feature control;
   - two verifier backbones;
   - learning curves;
   - calibration per agreement stratum and under task shift.
3. **C3. A disagreement taxonomy (T1–T13) and a human-annotated diagnostic subset** of RAGTruth-test, with claim labels, evidence and decomposition-error labels. Inter-annotator agreement will be reported. This links disagreement to failure causes.
4. **C4 (secondary).** A **disagreement- or uncertainty-gated selective decomposition**, evaluated against random gating at matched budgets.

**Not claimed as novel:**
- multi-level verification;
- hierarchical pipelines;
- NLI;
- learned stacking;
- calibration methods;
- claim extraction;
- adaptive decomposition in general.

## 5. Existing techniques to be reused (and credited)

| Component | Reused technique | Source |
|---|---|---|
| Verifier | Frozen NLI cross-encoder / alignment model (DeBERTa-v3-large NLI-family; AlignScore; MiniCheck-class) | Zha et al. 2023; Tang et al. 2024 |
| Evidence selection | Chunking with max over chunks; multi-scale windows as an option | AlignScore, MiniCheck, FENICE, HallDetect |
| Claim extraction | LLM prompting under decontextualization and minimality guidelines, cached | FActScore; Molecular Facts; Claimify; Wanner et al. |
| Fixed aggregators (baselines) | Mean, min, product, geometric mean, veto, precedence rules, histogram convolution | FActScore, HallDetect, RT4CHART, SummaC |
| Learned fusion | ℓ2 logistic regression; monotone gradient-boosted trees; small MLP | Standard; compare Chauhan et al. 2026, HALT-RAG |
| Calibration | Temperature/Platt and isotonic scaling; Brier, ECE, reliability diagrams | Standard; Guo et al. 2017 (to be cited after verification in Stage 3) |
| Statistics | Cluster (paired) bootstrap; DeLong; Holm–Bonferroni; TOST non-inferiority | Standard |
| Artefact controls | TF-IDF similarity, length and generator baselines | PARALLAX (preprint) |

## 6. Recommended datasets

| Role | Dataset | Labels |
|---|---|---|
| Train (fusion head) + calibration split | **RAGTruth** train (15,090 responses; split by `source_id`) | Human response labels; sentence labels projected from human spans |
| Primary test | **RAGTruth** test (2,700; 943 hallucinated under the primary convention) | Same as above |
| Label-noise check | RAGTruth++ (408), *if its licence allows* | Human re-annotation |
| Claim-level diagnosis | **New annotated RAGTruth-test subset** (about 300 responses plus a 30-response pilot) | New human annotations, to be created |
| External, no retraining | FaithBench (660), TofuEval, ANAH; LLM-AggreFact without the RAGTruth subset (evaluation only) | Human (inherited) |
| Exploratory three-level check | Factcheck-Bench (94/311/678; no supplied context) | Human |
| Excluded from headline results | HaluEval (synthetic pairing), HaluBench (contains RAGTruth test) | — |

## 7. Research hypotheses (full specification in research_questions_hypotheses.md)

- **H1 (core).** Fusing R+S+C beats the strongest single level by at least 0.02 AUPRC.
- **H2 (core, headline).** Explicit disagreement features improve fixed-capacity fusion (learning curves, beyond a random-feature control), and/or are associated with identifiable failure causes on the annotated subset.
- **H3 (core).** Learned fusion beats the best *tuned* fixed rule on identical scores, and keeps the advantage under transfer.
- **H4 (core).** Calibration lowers the Brier score with non-inferior AUROC (margin 0.005), including in disagreement strata and under task shift.
- **H5 (secondary).** A gated decomposition reaches at least 95% of full AUPRC at a budget of 50% or less and beats random gating.

## 8. Computational feasibility (RTX 2050, 4 GB)

**Every figure below is a theoretical estimate, not a measurement.** Real values will be measured in a Stage 5 pilot.

| Component | Estimate | Bottleneck? | Plan |
|---|---|---|---|
| Verifier inference | DeBERTa-v3-large is about 435M parameters, so its fp16 weights take about 0.9 GB, leaving room for a batch of 4–8 at 512 tokens. Flan-T5-large (MiniCheck-FT5, about 770M) is about 1.5 GB in 16-bit. T5 is numerically fragile in fp16, so use bf16 if supported. | Moderate | Run once and **cache all scores**. Check GPU support with `torch.cuda.is_bf16_supported()`; the RTX 2050 laptop part is reported to be Ampere-based, which is unverified. |
| Number of verifier calls | $N_{\text{pairs}} = \sum_{\text{resp}} (k_R + n_s k + n_a k)$, where $k$ is the number of context chunks. **Illustration only:** with 5 sentences, 3 claims per sentence and 2 chunks, a response needs about 42 pairs, so about 750k pairs for all 17,790 responses. | Moderate | The pilot measures $n_s$, $n_a$, $k$ and throughput. Subsample train if needed, which the H2 learning curves require anyway. |
| Claim extraction | LLM generation for every sentence. **This is the dominant cost.** | **Yes** | Use a small 4-bit instruction model locally, or Google Colab. Cache once. Decompose train subsets in stages. Pin the decomposer model and prompt for reproducibility. |
| Evidence selection | Chunking plus max over chunks; optional BM25 on CPU | Low | CPU |
| Long-context verification | Contexts may exceed the 512-token window | Moderate (risk T10) | Chunk-and-max; record whether the evidence fits in the window; stratify results by context length |
| Response-, sentence- and claim-level scoring | Same verifier, different hypotheses | Already covered by the pair count above | Cached |
| Fusion-head training | Tens of features per response, about 15k responses, LR/GBT/small MLP | Negligible | CPU, seconds to minutes |
| Calibration | Fitted on about 2k calibration responses | Negligible | CPU |

**Verdict:** feasible on local hardware once claim extraction is precomputed, possibly on Colab. No LLM training is needed.

## 9. Remaining unresolved questions (for your decision or for Stage 3)

1. **Verifier choice.** Pick V1 and V2 after checking each model card for training-data overlap with RAGTruth, AggreFact or FaithBench (unverified so far).
2. **Decomposer.** Choose between a local small LLM (reproducible, slower, weaker) and an API model (stronger, cost, possible drift). This affects the reproducibility claims.
3. **Second annotator.** Required for inter-annotator agreement. **Who will it be?** Without a second annotator, C3 is much weaker.
4. **RAGTruth++ licence** (not stated on its card).
5. **SESOI values** (0.02 AUPRC / 0.01 AUROC / 0.005 Brier). Confirm them in Stage 3.
6. **RAGTruth label convention.** Primary: all spans. Sensitivity analysis: `implicit_true` excluded. Confirm.
7. **Intra-response consistency (T7).** Include it as a feature or leave it out. It adds pairwise sentence NLI cost.
8. **Bibliographic items still open:**
   - the RT4CHART venue;
   - the FRANQ Anthology page;
   - the PARALLAX title (it differs between the abstract page and the HTML);
   - the EC-MHD review status;
   - the Mycelium proceedings.
9. **Novelty re-check.** The area moved monthly in 2026. Re-run the search right before Stage 3 sign-off.
10. **Target venue.** This affects scope and page budget.

## 10. Decision: REVISE (proceed with the revised framing)

- **Not NO-GO.** A verified, specific gap exists: disagreement as a signal, fusion across granularities, calibration in the grounded setting. It is testable on available data with a modest annotation effort, and feasible on your hardware.
- **Not an unqualified GO.** The original framing ("multi-level + learned fusion + calibration") is **not novel as stated**. The Chauhan et al. (AACL 2026 Findings) and HALT-RAG precedents remove learned fusion with calibration as a stand-alone claim. RT4CHART, Enoki and HallDetect remove "multi-level" as a stand-alone claim.
- **REVISE means proceeding to Stage 3 with these changes:**
  1. Make cross-granularity disagreement the headline (title, RQ and H2).
  2. Add decomposition-quality signals as the mechanism that tells disagreement causes apart.
  3. Keep the fusion model deliberately simple and isolate it with shared frozen features.
  4. Re-implement the competitors' fixed rules as baselines.
  5. Add the annotated diagnostic subset as a contribution (C3). It is also the fallback (direction B).
  6. Treat adaptive decomposition as secondary.

**Fallback (direction B).** If H1 and H3 fail, the paper becomes a diagnostic/resource study: the taxonomy, the human-annotated claim and decomposition-error subset, and the analysis of when each granularity fails. It uses the same work, so the plan is low-regret.
