# Stage 3: Final Recommendation

**Date:** 2026-12-16. **Decision: GO to Stage 4**, conditional on the Stage 5 pilot gates in §9. No implementation, annotation or experiments have been performed. All performance-related statements are hypotheses.

## 1. Final research direction

**Title (approved):** *When Granularities Disagree: Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection.*

**The question:**
- When response-, sentence- and claim-level grounded verification disagree, **why**?
- Does modelling disagreement, together with decomposition-reliability information, improve detection and calibration?
- Is any improvement due to **disagreement**, to **new information** or to **extra capacity**?

The study is a controlled comparison over frozen verifiers on RAGTruth, plus a human-annotated diagnostic subset. The approved fallback is a diagnostic/resource paper.

## 2. Recommended pretrained models

Details are in [pretrained_model_selection.md](pretrained_model_selection.md).

| Role | Primary | Fallback |
|---|---|---|
| 3-way NLI: verification, faithfulness φ, coverage κ | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (MIT, 435M, 512 tokens) | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT, 184M) |
| Grounded checker (replication backbone) | `lytang/MiniCheck-Flan-T5-Large` (MIT, about 783M; **bf16/fp32 only**) | `yaxili96/FactCG-DeBERTa-v3-Large` (MIT; same backbone as V1) |
| Evidence selection | Chunking with max over chunks (no model) | BM25 |
| Segmentation | spaCy 3.8.x `en_core_web_sm` 3.8.0, plus a list/newline rule | NLTK `punkt_tab` |

## 3. Recommended claim-splitter

- **Primary:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, 4.0B parameters). It was the best small model for claim extraction in CoRefact (arXiv 2612.15725, a preprint), with F1 about 0.41–0.47.
  - VeriScore-style `<SOS>…<EOS>` prompt, greedy decoding, JSON output, cached once.
  - Local runs use a community Q4_K_M GGUF (2.5 GB, pinned by hash). The bulk run uses the official weights on Colab.
  - **One implementation per experiment.**
- **Fallback:** `HuggingFaceTB/SmolLM3-3B` (Apache-2.0), with thinking off.
- **Colab comparator** (sensitivity analysis only): `principled-intelligence/claim-extractor-4B-q-2605` (Apache-2.0; no published quality numbers).
- **Caveat:** small-model decomposition is imperfect. The study is designed to measure that, through the reliability features, oracle decomposition (E12) and the pilot gate.

## 4. Recommended fusion and calibration

- **Fusion family:** the 2×2 factorial {disagreement off/on} × {decomposition reliability off/on}, i.e. A, B, C-noD and C, with controls A-al (alignment), A-rf (random features) and A×4 (capacity). The learners are LR, capacity-matched MLP-s and SET (attention pooling). All have under 10k parameters, far below the 1M limit.
  - **Pre-specified proposed model:** C + MLP-s. If LR is within the SESOI on dev, the simpler LR is designated before testing.
  - **Optional:** Model D, a reliability-gated fusion with under 50 parameters.
- **Calibration** happens in two stages:
  1. Per-level temperature normalization, fitted on the fit split, before disagreement features are computed.
  2. Post-hoc calibration of the output with temperature, Platt or isotonic scaling, **fitted on the cal split** and **chosen on dev**.
- Brier score is the primary calibration metric. ECE uses 15 equal-mass bins.

## 5. Experimental plan

Experiments E0–E17 are specified in [experimental_design.md](experimental_design.md).

**Confirmatory tests (Holm-corrected), on the RAGTruth test split scored once:**

| Test | Comparison | Metric |
|---|---|---|
| P1 | Proposed vs best single level (chosen on dev) | ΔAUPRC |
| P2 | B vs A at matched capacity | ΔAUPRC |
| P3 | Proposed vs best dev-tuned fixed rule (including the HallDetect, RT4CHART and Enoki rules re-implemented on our scores) | ΔAUPRC |
| P4 | Calibrated vs uncalibrated | ΔBrier, plus AUROC non-inferiority within 0.005 |

P1–P3 are replicated with V2.

**SESOIs:** 0.02 AUPRC, 0.01 AUROC, 0.005 Brier. These are **retained after a synthetic power simulation**, with the qualifications in [statistical_analysis_plan.md](statistical_analysis_plan.md) §4.

**Splits:** RAGTruth train is split **by `source_id`** into fit 70% / dev 15% / cal 15%. The official test split is used once. The annotated subset is used for evaluation only.

## 6. Essential vs optional experiments

| Essential | Optional |
|---|---|
| E0 data and leakage audit | E9 ANAH, TofuEval, Factcheck-Bench |
| E1 artefact controls | E13 decomposer sensitivity (Colab comparator) |
| E2–E4 single-level, subset and fixed-rule baselines | E15 selective-decomposition gate (H5) |
| E5 factorial fusion | E16 RAGTruth++ (licence pending) |
| E6 learning curves | E17 Model D |
| E7 calibration | Long-context verifier (O-C2) |
| E8 ablations | Conformal filtering (O-C4) |
| E9 FaithBench and LLM-AggreFact (non-overlapping; S+C only) | |
| E10 leave-one-generator-out / leave-one-task-out | |
| E11 partial-hallucination analysis | |
| E12 diagnostics and oracle decomposition | |
| E13 V2 replication | |
| E14 efficiency | |
| E16 `implicit_true` sensitivity | |

## 7. Computational feasibility

Details are in [computational_budget.md](computational_budget.md).
- **Feasible** on the RTX 2050 (compute capability 8.6, 4 GB) for verification and fusion. Models are loaded one at a time, and V1 and V2 run in bf16.
- **Claim extraction is the bottleneck.** For about 145k sentences, it is about 100–225 h locally (assumption), versus about 3–10 h on Colab (assumption).

| Configuration | What it covers |
|---|---|
| Minimum viable | About 6.7k responses; V1 only; local decomposition |
| Recommended | All data; V1 + V2; Colab decomposition |
| Extended | + external sets, comparator decomposer, optional experiments |

**Every throughput and VRAM figure is a theoretical estimate.** They are measured first in Stage 5.

## 8. Remaining risks and unresolved questions

1. **Decomposition quality** from small models may be low. Mitigated by the pilot gate, oracle decomposition and the comparator.
2. **Power.** P1 and P3 compare less correlated methods and may end "Inconclusive" even if the effects are real. A dev power check runs before the test.
3. **Novelty erosion.** Competing preprints appeared monthly in 2026. Re-run the search before Stage 6 and before submission.
4. **Single-annotator reliability** (protocol 1H) limits the strength of H2b claims.
5. **Label noise in RAGTruth** (under-labelling).
6. **Open verification items:**
   - `torch.cuda.is_bf16_supported()` on the GPU;
   - fp32 vs bf16 agreement on about 200 pairs;
   - whether CoRefact used the exact Qwen3-4B-2507 checkpoint;
   - RAGTruth++ licence;
   - whether the RAGTruth source terms allow releasing caches;
   - whether a decomposition model license applies to released claims;
   - the exact wording of RAGTruth's common-knowledge guideline.

## 9. Pilot gates (Stage 5, before running at scale)

| Gate | Pass condition |
|---|---|
| G1 Hardware | bf16 is supported; V1, V2 and the splitter each fit in VRAM, *measured* |
| G2 Throughput | The measured throughput makes the chosen configuration finish within the user's time budget; otherwise drop to a lighter configuration |
| G3 Decomposition | Human-coded D1–D5 errors in **50% or fewer** of pilot sentences; otherwise switch to the Colab comparator decomposer |
| G4 Annotation | Pilot α ≥ 0.67 (inter-annotator for 2H, intra-annotator for 1H) after at most one revision |
| G5 Power (Stage 6, on dev) | MDE ≤ 2 × SESOI for P2 and P4 |

## 10. Decisions made without explicit guidance from you (please confirm or override)

1. **V2 = MiniCheck-Flan-T5-L** rather than FactCG, for architectural diversity.
2. **Annotation unit changed** from whole responses to **sampled sentences**: about 550 sentences from about 300–400 test responses. Whole-response annotation (about 2.4k sentences) is infeasible for one person. Response-level gold labels already exist.
3. **Split proportions:** 70/15/15 by source; split seed 20261216.
4. **Primary metric:** AUPRC; **primary backbone:** V1; **proposed model** pre-specified as C + MLP-s.
5. **Seed-averaged predictions** are used for the primary tests, with a single-seed sensitivity analysis.
6. **LLM-AggreFact** is used only for S+C transfer.
7. **Data2txt JSON is linearized** with a fixed template.
8. **Greedy decoding** for the splitter, deviating from the card's recommended temperature of 0.7.
9. **SESOIs retained unchanged** after the simulation.
10. **The optional LLM "second reader"** in protocol 1H is used only for flagging and is never counted as an annotator.

## 11. Decision: GO (to Stage 4)

**Justification:**
- The research question is specific and pre-registered.
- The attribution design answers the "no new information" objection directly.
- All models are verified, permissively licensed (MIT or Apache-2.0) and fit 4 GB when loaded one at a time.
- The data and splits are leakage-audited.
- A fallback paper uses the same work.

**What is still unknown** (hardware fit, throughput, decomposition quality, annotation reliability) is covered by explicit pilot gates rather than by assumptions. This is a GO for **architecture finalization (Stage 4)**, not a guarantee of positive results or of publication.
