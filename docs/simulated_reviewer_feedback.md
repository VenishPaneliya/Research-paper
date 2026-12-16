# Simulated Reviewer Feedback

**Stage 3 deliverable.** Three reviewers, each simulated with an adversarial brief, assess the Stage 3 proposal as it would look if submitted with results. For each point I give the weakness, why it could lead to rejection, and the **revision made**. Where a document was changed, the change is marked "added after reviewer simulation" or appears in the table below.

**Score scale:** 1 = strong reject … 5 = strong accept. These scores are a judgement of the *proposal*. They are not a prediction of acceptance.

---

## Reviewer 1: novelty and scientific contribution (score before revisions: 2 → after: 3)

| # | Weakness | Rejection risk | Revision |
|---|---|---|---|
| 1.1 | "This is feature engineering plus logistic regression or an MLP on top of NLI scores. Hierarchical grounded detection exists (RT4CHART, Enoki, HallDetect), and learned calibrated stacking exists (Chauhan et al. 2026; HALT-RAG)." | High | The contribution is now framed as a **controlled scientific question** (when and why granularities disagree, and whether modelling that helps), not as a new architecture. E-C2 (the factorial attribution design) and E-C4 (the taxonomy plus annotated subset) are essential contributions. No novelty claims are made for the components ([final_research_objectives.md](final_research_objectives.md) §6). |
| 1.2 | "The disagreement features are functions of the scores, so the information is trivially redundant." | High | This is addressed head-on with the A / A-al / A-rf / A×4 / B / C design, learning curves, and pre-stated interpretation rules ([disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §4). Decomposition-reliability features are the only *new-information* channel, and they are tested separately (C vs B). |
| 1.3 | "Faithfulness and coverage resemble DecMetrics, DnDScore and DecompScore." | Medium | We cite them and state the difference: those works *evaluate* or *optimize* decomposition, while we use such signals *as detection inputs* together with disagreement. We claim no novelty for the signals themselves ([decomposition_quality_strategy.md](decomposition_quality_strategy.md)). |
| 1.4 | "Single primary dataset (RAGTruth); LLM-AggreFact transfer is degenerate (sentence = response)." | Medium | E9 now states explicitly that LLM-AggreFact tests **S+C transfer only**. FaithBench is an essential three-level transfer set. The limitation will be stated in the paper. |
| 1.5 | "What if fusion doesn't help? Then there is no paper." | Medium | The fallback is approved: diagnostic/resource framing with the same data. The outcome categories, including "practically equivalent", are pre-registered, so negative results are interpretable. |
| 1.6 | "Why should anyone care about calibration?" | Low | Motivated by thresholding and deployment, and by the fact that none of the grounded 2026 competitors reports calibration. E7 includes the disagreement strata. |

## Reviewer 2: experimental validity and statistics (score before revisions: 2 → after: 4)

| # | Weakness | Rejection risk | Revision |
|---|---|---|---|
| 2.1 | "Many comparisons on one test set lead to garden-of-forking-paths inflation." | High | 4 confirmatory tests with Holm correction; Holm within the secondary family; exploratory work labelled; a single test-scoring run enforced by script; SAP frozen and hashed ([statistical_analysis_plan.md](statistical_analysis_plan.md), [reproducibility_plan.md](reproducibility_plan.md) §4). |
| 2.2 | "The SESOI is arbitrary; the test set may be underpowered." | High | Synthetic power simulation (code in notes/). The SESOIs are retained but **qualified**: nested comparisons are at the detection limit, and less-correlated ones may be "Inconclusive". A **dev-split power check** is run before the test set. |
| 2.3 | "Responses that share a source are not independent." | High | Cluster bootstrap by `source_id`; splits formed by `source_id`; MinHash near-duplicate grouping. |
| 2.4 | "Seed-averaging gives learned models an ensemble advantage over fixed rules." | Medium | **Added:** single-seed sensitivity (the median-dev-AUPRC seed) for every primary comparison. |
| 2.5 | "Pooled AUPRC is dominated by Data2txt (64% hallucinated in test)." | Medium | **Added:** per-task and macro-averaged AUPRC and Brier reported alongside the primary result, with a sign-reversal flag (SAP §6a). |
| 2.6 | "RAGTruth under-labels (RT4CHART: 1.68×), so false positives may be correct." | Medium | E16: `implicit_true` sensitivity (essential) and RAGTruth++ (optional, depends on its licence). The annotated subset re-checks sentence labels (E12 analysis 5). |
| 2.7 | "Sentence labels projected from spans are noisy; the SET multi-task training inherits that noise." | Medium | Splitter pinned; spans crossing boundaries reported; sentence-level claims evaluated against the **human** annotated subset as well. |
| 2.8 | "Capacity confounds: B has more inputs than A." | High | Parameter matching (±5%), the A×4 control and the random-feature control (A-rf). |
| 2.9 | "Enriched annotation sampling uses model features from the test set." | Low | Disclosed. The features come from the frozen V1 pipeline, not from any trained fusion. Labels are never used for selection. Population estimates use the random stratum only. |
| 2.10 | "Baselines are re-implementations of the competitors' rules, not the systems themselves." | Medium | Stated explicitly as "rule re-implementations on identical scores". This is *intended*, because it isolates aggregation. LettuceDetect and HHEM are reported separately as reference systems. |

## Reviewer 3: technical feasibility and reproducibility (score before revisions: 2 → after: 4)

| # | Weakness | Rejection risk | Revision |
|---|---|---|---|
| 3.1 | "Claim extraction on about 145k sentences with a 4B LLM on a 4 GB GPU is infeasible." | High | Three configurations ([computational_budget.md](computational_budget.md)): the minimum viable configuration runs about 55k sentences locally; the recommended one runs bulk extraction on Colab. All estimates are labelled as assumptions until the pilot benchmark. |
| 3.2 | "Mixing decomposer runtimes (local GGUF vs Colab fp16) silently changes the claim level." | High | **Added: single-implementation rule.** All claims in an experiment come from one checkpoint, quantization, runtime and prompt version. |
| 3.3 | "Small decomposers are weak (CoRefact F1 below 0.5)." | High | Oracle decomposition (E12) and decomposer sensitivity (E13) are now explicit. **Pilot gate:** if the human-coded D1–D5 error rate exceeds 50% of sentences in the pilot, switch to the stronger Colab decomposer before running at scale. |
| 3.4 | "LLM decoding is non-deterministic." | Medium | Generate once and cache, with hashes; prompt caching off; one slot. Reproducibility relies on the released caches. |
| 3.5 | "Data2txt contexts are JSON; NLI models were trained on prose." | Medium | **Added:** fixed, versioned linearization template ([proposed_methodology.md](proposed_methodology.md) §2, row 3), and per-task reporting. |
| 3.6 | "T5 in fp16 overflows." | Medium | V2 runs in bf16 (the GPU is Ampere, compute capability 8.6, bf16 supported in hardware; the PyTorch check is the first task) or in fp32. On a Colab T4, V2 runs in fp32. |
| 3.7 | "Community GGUF builds have uncertain provenance." | Low | Pinned by SHA-256 and source repository, and flagged as community builds. The recommended configuration uses the official safetensors on Colab. |
| 3.8 | "Can derived caches and annotations be released?" | Medium | The licence check of RAGTruth's source terms (Yelp, MS MARCO, CNN/DM) is listed as an open item before release. |

## Summary of changes made because of the simulation

1. Single-seed sensitivity and task-macro reporting were added to the SAP.
2. The decomposer single-implementation rule and the pilot decomposition-quality gate were added.
3. Data2txt JSON linearization was added.
4. LLM-AggreFact was re-scoped to S+C transfer; FaithBench is essential for three-level transfer.
5. Oracle decomposition and the A-al and A-rf controls were made explicit essentials. They were already present but are now emphasized.

**Residual weaknesses** that no revision removes:
- The method's novelty is modest; its value depends on the quality of the controlled study and the resource.
- There is a single primary in-domain dataset.
- Annotation reliability may be single-annotator only.
- The SESOIs sit near the test set's limit of detection.
