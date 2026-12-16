# Final Research Objectives

**Stage 3 deliverable, 2026-12-16.** This document builds on [stage2_final_recommendation.md](stage2_final_recommendation.md), which the user approved, and [formal_problem_definition.md](formal_problem_definition.md). It contains objectives and hypotheses only. No experiment has been run.

**Title (approved):** *When Granularities Disagree: Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection*

## 1. Research problem

We are given a supporting context $C$ and an LLM response $R$, and we want to estimate a **calibrated** probability that $R$ contains content that $C$ contradicts or does not support.

Frozen verifiers can judge $R$ at three granularities: response, sentence and atomic claim. The published evidence on which granularity is most reliable conflicts, and current grounded detectors merge granularities with fixed rules. **The problem is that nobody knows when the granularities disagree, why they disagree, or whether using that disagreement, together with cheap evidence about decomposition quality, makes detection more accurate and better calibrated.**

## 2. Objectives

| # | Objective | Type |
|---|---|---|
| O1 | Build a reproducible, cached pipeline that computes frozen grounded verification scores at the response, sentence and claim levels, plus decomposition-quality signals, on RAGTruth | Enabling |
| O2 | Formalize cross-granularity disagreement and decomposition reliability (faithfulness, coverage, decontextualization) as features ([disagreement_modeling_strategy.md](disagreement_modeling_strategy.md), [decomposition_quality_strategy.md](decomposition_quality_strategy.md)) | Methodological |
| O3 | Test whether combining levels helps, and whether gains come from **disagreement modelling**, from **new decomposition-reliability information**, or merely from **added capacity**, using a factorial, capacity-controlled design ([fusion_mechanism_comparison.md](fusion_mechanism_comparison.md)) | Core scientific |
| O4 | Produce calibrated hallucination probabilities and measure their reliability overall, in agreement and disagreement strata, and under task and generator shift ([calibration_strategy.md](calibration_strategy.md)) | Core |
| O5 | Build a human-annotated diagnostic subset of RAGTruth-test that links disagreement to its causes, and estimate how often each cause occurs ([annotation_protocol.md](annotation_protocol.md)) | Core (resource; it is also the fallback) |
| O6 | Measure the computational cost and test a selective-decomposition gate against a random gate | Secondary / optional |

## 3. Research questions and hypotheses

These are summarized here; the full specification, including variables, tests and rejection rules, is in [experimental_design.md](experimental_design.md) and [statistical_analysis_plan.md](statistical_analysis_plan.md).

| RQ | Hypothesis (alternative) | Confirmatory test |
|---|---|---|
| RQ1: Does combining levels help? | **H1.** Learned R+S+C fusion beats the best single-level detector. The best single level is chosen on the **dev split**, not the test split. | P1 |
| RQ2: Does modelling disagreement help, and why? | **H2a.** With model capacity matched, adding explicit disagreement features improves fusion (Model B vs A). **H2b.** Disagreement is associated with identifiable causes on the annotated subset. | P2 (H2a); H2b is diagnostic |
| RQ2′: Does decomposition-reliability information help? | **H2c.** Decomposition-reliability features improve on disagreement alone (Model C vs B). | Secondary (Holm within the secondary family) |
| RQ3: Does learned fusion beat fixed rules? | **H3.** Learned fusion beats the best dev-tuned fixed rule on identical scores. | P3 |
| RQ4: Does calibration help? | **H4.** Post-hoc calibration lowers the Brier score, and AUROC stays within a 0.005 non-inferiority margin. | P4 |
| RQ5: Can decomposition be selective? | **H5.** A disagreement- or uncertainty-gated decomposition beats random gating at matched budgets. | Exploratory |

## 4. Success and failure criteria (fixed before any test evaluation)

**SESOI** (smallest effect size of interest; justification in [statistical_analysis_plan.md](statistical_analysis_plan.md) §4): ΔAUPRC = 0.02, ΔAUROC = 0.01, ΔBrier = −0.005.

Every primary comparison ends in exactly one of four outcomes, decided before the test set is used:
1. **Supported:** the lower bound of the Holm-adjusted one-sided CI is above 0 **and** the point estimate is at least the SESOI.
2. **Significant but not practically meaningful:** the CI excludes 0, but the point estimate is below the SESOI.
3. **Practically equivalent:** the CI lies entirely within ±SESOI.
4. **Inconclusive:** none of the above. This includes being underpowered (see §4.3 of the statistical plan).

**Project-level criteria:**
- **Primary direction succeeds** if P1 **or** P3 is *Supported* **and** P2 is *Supported* or H2b shows a significant association. The paper then leads with disagreement-aware fusion.
- **Partial success:** if P4 is supported but P1–P3 are not, the paper is framed around calibrated grounded detection plus the diagnostic analysis.
- **Fallback (approved):** if P1, P2 and P3 are not *Supported*, the paper becomes the **diagnostic/resource paper**. It would contain the taxonomy, the annotated subset with cause frequencies, the analysis of when each granularity fails, and the negative or equivalence results, reported honestly.
- **NO-GO signal:** the project stops for re-planning, which is a decision for the user, if either of two things happens before any test evaluation:
  - the dev-split power check shows the primary comparisons cannot detect the SESOI even with highly correlated models (minimum detectable effect more than 2× SESOI);
  - the annotation pilot reliability is unacceptable after one revision.

## 5. Contributions

### Essential (the paper needs these)
- **E-C1.** A formalization of cross-granularity disagreement and decomposition-reliability signals for grounded detection. It is new as a *formulation and test*; its building blocks (NLI, stacking) are existing techniques.
- **E-C2.** A factorial, capacity-controlled study that separates three possible sources of gain: disagreement modelling, new decomposition information and model capacity. It uses identical frozen backbones and also re-implements the competitors' fixed rules on our cached scores.
- **E-C3.** Calibration analysis of the fused output, including per-stratum and under-shift results.
- **E-C4.** A disagreement-cause taxonomy and a human-annotated diagnostic subset, released together with its annotation protocol and provenance tiers.

### Optional extensions (only if time and resources allow)
- **O-C1.** Selective decomposition gate (H5).
- **O-C2.** A long-context verifier that avoids chunking (ModernBERT-class), testing risk T10.
- **O-C3.** Decomposer sensitivity with a second, stronger decomposer run on Colab.
- **O-C4.** Conformal claim or response filtering using the calibrated scores.
- **O-C5.** Intra-response sentence–sentence consistency features (T7).

## 6. Explicitly *not* claimed as novel

The following are existing techniques, and the paper will credit them as such:
- multi-level or hierarchical verification (RT4CHART, Enoki, HallDetect);
- NLI or grounded checkers (AlignScore, MiniCheck);
- claim decomposition (FActScore, Molecular Facts, Claimify);
- learned stacking with calibration (Chauhan et al. 2026; HALT-RAG);
- temperature, Platt and isotonic calibration;
- adaptive decomposition in general (DyDecomp).
