# Stage 3 Research Proposal

## When Granularities Disagree: Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection

**Date:** 2026-12-16. **Status:** proposal (Stage 3). **No implementation, annotation or experiment has been performed.**

## 1. Summary

Context-grounded hallucination detectors can verify an LLM response at three levels: the whole response, each sentence, and each atomic claim. The published evidence conflicts about which level is most reliable. The closest 2026 systems (RT4CHART, Enoki, and HallDetect at INLG 2026) merge levels with fixed rules, and none of them reports calibration.

We propose to study **cross-granularity disagreement**: cases where these levels reach different verdicts. Using frozen verifiers on RAGTruth, we will:
1. formalize disagreement and cheap decomposition-reliability signals;
2. test, with a **factorial and capacity-controlled design**, whether learned fusion that uses them improves detection and calibration over the best single level and the best fixed rule;
3. build a **human-annotated diagnostic subset** that links disagreement to its causes, such as genuine partial hallucinations, decomposition errors, lost qualifiers or verifier errors.

The approved fallback, if fusion does not help, is a diagnostic/resource paper.

## 2. Problem, objectives, questions

- Problem statement and objectives O1–O6: [final_research_objectives.md](final_research_objectives.md).
- Formal definitions: [formal_problem_definition.md](formal_problem_definition.md), from Stage 2.
- Research questions and hypotheses H1–H5, with success and failure criteria: [final_research_objectives.md](final_research_objectives.md) §3–4.

## 3. Positioning (existing vs proposed)

| Existing, reused and credited | Proposed, to be validated |
|---|---|
| NLI/grounded verifiers (DeBERTa-v3 NLI; MiniCheck); LLM claim decomposition (VeriScore-style prompt); chunk-max evidence; fixed aggregation rules; LR, MLP and attention pooling; temperature, Platt and isotonic calibration; cluster bootstrap and Holm | Disagreement features (aligned before pooling); decomposition-reliability signals **as detection inputs**; factorial attribution (disagreement vs new information vs capacity); disagreement-cause taxonomy plus annotated subset |

Evidence: [novelty_comparison_matrix.md](novelty_comparison_matrix.md) and [closest_work_fulltext_analysis.md](closest_work_fulltext_analysis.md).

## 4. Method

| Topic | Document |
|---|---|
| Pipeline and worked example | [proposed_methodology.md](proposed_methodology.md) |
| Disagreement mathematics and the "no new information" concern | [disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) |
| Decomposition reliability (φ, κ, ω, μ) | [decomposition_quality_strategy.md](decomposition_quality_strategy.md) |
| Models A, A-al, A-rf, B, C-noD, C, D × learners LR, MLP-s, MLP-s×4, SET (all under 10k parameters) | [fusion_mechanism_comparison.md](fusion_mechanism_comparison.md) |
| Two-stage calibration | [calibration_strategy.md](calibration_strategy.md) |
| Models (verified) | [pretrained_model_selection.md](pretrained_model_selection.md) |

## 5. Evaluation

| Topic | Document |
|---|---|
| Experiments E0–E17, splits, essential vs optional | [experimental_design.md](experimental_design.md) |
| Statistical analysis plan (4 confirmatory tests, Holm, SESOI justification, outcome categories, dev power check) | [statistical_analysis_plan.md](statistical_analysis_plan.md) |
| Annotation protocols (pilot, about 550 sentences from about 300–400 responses, 1H and 2H protocols) | [annotation_protocol.md](annotation_protocol.md) |
| Risks | [research_risks_and_mitigation.md](research_risks_and_mitigation.md) (Stage 2) and [simulated_reviewer_feedback.md](simulated_reviewer_feedback.md) |

## 6. Feasibility and reproducibility

- [computational_budget.md](computational_budget.md): three configurations; all GPU figures are assumptions until the pilot benchmark.
- [reproducibility_plan.md](reproducibility_plan.md): cache-first design; pinned revisions; pre-registration.

## 7. Timeline (indicative; depends on the user's availability)

| Stage | Main work | Indicative duration |
|---|---|---|
| 4. Architecture | Freeze feature lists, model I/O and configuration schema | about 1 week |
| 5. Implementation | Pipeline, caches, pilot benchmark, annotation pilot | about 2–4 weeks |
| 6. Experiments | Dev-only development → freeze SAP → dev power check → single test run; main annotation in parallel | about 3–5 weeks |
| 7. Analysis | — | about 1–2 weeks |
| 8. Writing | — | about 2–3 weeks |
