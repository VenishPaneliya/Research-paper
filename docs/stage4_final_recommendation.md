# Stage 4: Final Recommendation

**Date:** 2026-12-16. **Decision: GO to Stage 5 (implementation and feasibility pilots)**, subject to acceptance gates G1–G11. **No implementation, training, annotation or experiment has been performed.**

## 1. Final architecture

The final architecture is described in [stage4_architecture_design.md](stage4_architecture_design.md), Fig. 1. The pipeline:
1. Linearize the context.
2. Segment sentences with spaCy.
3. Extract claims with Qwen3-4B-Instruct-2507 (greedy decoding, grammar-constrained, cached).
4. Split the context into shared 256-token chunks; split long responses into 240-token windows.
5. Run the frozen verifiers: V1 DeBERTa-v3-large NLI (E/N/X) and V2 MiniCheck-Flan-T5-L (support).
6. Compute response, sentence and claim scores.
7. Apply label-free clipped-logit normalization.
8. Compute decomposition quality: φ, κ, lexical and numeric coverage, μ, ω.
9. Compute the disagreement features: δ, D±, J, W, Δ, σ_L, and the reliability-conditioned D±.
10. Apply masked pooling.
11. Run the learnable fusion: LR, MLP-s or SET.
12. Calibrate with Platt scaling.
13. Output the probability, the decision and the diagnostics.

## 2. Complete mathematical framework

Equations 1–38 with the notation table are in [mathematical_formulation.md](mathematical_formulation.md). The tensors and the feature dictionary are in [tensor_and_feature_specification.md](tensor_and_feature_specification.md).

## 3. Selected feature representations

| Group | V1 dims |
|---|---|
| G-R | 5 |
| G-S | 12 |
| G-C | 13 |
| G-D | 19 |
| G-Q | 14 |
| G-QD | 8 |

| Model | Groups | F |
|---|---|---|
| A | R + S + C | 30 |
| B | A + D | 49 |
| C-noD | A + Q | 44 |
| **C (primary)** | A + D + Q + QD | **71** |

**Controls:** A-al (34), A-rf49, A-rf71, B-shuf, MLP×4, SET-A/B/C-noD/C, Model D, and the fixed rules (including re-implementations of the HallDetect, RT4CHART and Enoki rules).

## 4. Exact fusion dimensions and trainable parameters

| Model | Architecture | Parameters |
|---|---|---|
| **C, MLP-s** | 71 → 32 → 1 | **2,337** |
| C, LR | — | 72 |
| SET-C | d_s = 29, d_g = 10, H = 16 | **541** |
| Model D | — | 16 |

- All MLP-s variants are matched to within +0.43%, and all SET variants to within −1.48%.
- The largest control is 9,361 parameters, **below 10,000**.
- Counts were computed by [notes/stage4_param_counts.py](notes/stage4_param_counts.py).

## 5. Recommended training configuration

- Unweighted BCE.
- AdamW grid: lr {3e-4, 1e-3, 3e-3} × weight decay {0, 1e-4, 1e-3, 1e-2} × dropout {0, 0.1, 0.2}. That is 36 configurations, used for every learned model.
- LR: L-BFGS over 13 values of C.
- Early stopping on dev NLL (patience 25, at most 300 epochs).
- Selection by mean dev NLL over 3 seeds; final models trained with 10 seeds and their predictions averaged.
- Learner rule L\* is applied on dev only.
- **Splits:** fit, dev and cal at 70/15/15 by source with MinHash grouping. The test split is scored once, after `PREREGISTRATION.md` exists.

## 6. Calibration configuration

- **Primary:** Platt scaling, $\sigma(az+b)$, fitted by NLL on the cal split.
- **Secondary:** temperature scaling, isotonic regression and no calibration.
- The same procedure is applied to every detector.
- The threshold θ\* maximizes MCC on calibrated dev predictions.
- Metrics: Brier score (primary), NLL, ECE (15 equal-mass bins) and reliability diagrams. Discrimination metrics are reported separately.

## 7. Data flow

Raw data → linearization → segments → chunks and windows → claims → pairs → scores (V1, V2) → features → fusion → calibration → pre-registration → a single test scoring. Each cache is versioned and content-hashed, with its lineage recorded ([stage5_implementation_blueprint.md](stage5_implementation_blueprint.md) §3).

## 8. Theoretical hardware feasibility (not measured)

| Component | Estimate | Verdict |
|---|---|---|
| V1 | About 1.6–2.0 GB | Feasible |
| V2 bf16 | About 2.2–2.6 GB | Conditional on gate G10 |
| V2 fp32 | — | Colab |
| Extractor | About 3.1–3.9 GB | **Marginal** (fallback ladder in place) |
| Fusion and calibration | — | CPU |

**Workload:** about 1.83M V1 calls, about 1.32M V2 calls and about 145k extraction calls. Extraction takes about 100–225 h locally against about 3–10 h on Colab. **All figures are assumptions until gates G1 and G2.**

## 9. Remaining technical risks

1. Claim-extraction quality from a small model.
2. Errors shared between the NLI verifier and the quality signals (partly mitigated).
3. The weakness of coverage checks for compositional errors.
4. Extractor VRAM is marginal.
5. MiniCheck is used outside its documented regime (multi-sentence windows).
6. Length confounding through max and min pooling.
7. Power near the SESOIs.
8. Disagreement features may prove redundant. That would be a pre-registered, publishable negative result, and the fallback framing stays intact.

## 10. Stage 5 acceptance criteria

The full table is in [stage5_validation_gates.md](stage5_validation_gates.md).

| Gate | What it checks | Pass condition |
|---|---|---|
| G1 | Hardware and VRAM | bf16 supported; peaks ≤ 3.5 GB |
| G2 | Throughput | Within the time budget |
| G3 | Extraction quality | D1–D5 in ≤ 50% of dev-pilot sentences; failures ≤ 2% |
| G4 | Annotation reliability | α ≥ 0.67 |
| G5 | Statistical power (Stage 6, on dev) | MDE ≤ 2 × SESOI for P2 and P4 |
| G6 | Feature correctness | Unit tests reproduce the worked examples; invariants hold |
| G7 | Split integrity | Leakage and count checks pass |
| G8 | Cache reproducibility | Within the stated tolerances |
| G9 | Baseline fairness | Automated checklist passes |
| G10 | Verifier reliability | bf16 vs fp32 agreement; sanity accuracy checks |
| G11 | Cost | Recorded |

**Change control:** every gate-driven change is logged before pre-registration.

## 11. Decisions made without explicit guidance from you (please confirm or override)

1. **Clipped-logit normalization** replaces the Stage 3 per-level temperature, because claims have no labels.
2. **Annotation pilot moved from test to dev**, to prevent test leakage into design choices.
3. **Platt scaling is the fixed primary calibrator.** Stage 3 chose the calibrator on dev.
4. **Response windows** use conjunction semantics instead of truncation.
5. **Chunk sizes:** $T_c$ = 256 and $T_h$ = 240 V1 tokens, with a one-sentence overlap. Verification is exhaustive, with a BM25 cap of 16 chunks for external data only.
6. **MiniCheck uses our shared chunks** rather than its official 500-word chunks (an ablation compares the two). It runs in bf16 only after the fp32 agreement gate.
7. **Extractor prompt:** VeriScore-derived (Apache-2.0), with two added rules for qualifiers and relations, **bullet-list output constrained by a GBNF grammar** (not JSON), at most 384 tokens, an explicit ChatML template and the unsloth Q4_K_M GGUF (sha256 pinned).
8. **QA question** is excluded from the evidence but used for decontextualization.
9. **Data2txt `None` values** become "not provided", never "no".
10. **The SET model** (per-sentence encoder with linear attention pooling) is a secondary model. It is used for the "can a network learn it" test and for sentence-level outputs. It is not a confirmatory model.
11. **A uniform 36-configuration grid** for all learned models; selection by dev NLL.
12. **Lexical, numeric, qualifier and reference signals** added to the decomposition-quality set.
13. **Python 3.11** in a separate environment, rather than the installed 3.13.

## 12. Decision: GO (to Stage 5)

**Justification:**
- Every component is specified mathematically, with dimensions, parameter counts, data splits, failure handling and cache contracts.
- Two real flaws in the Stage 3 plan were found and fixed: claim-level temperature without labels, and test leakage through the pilot.
- The "no new information" objection is answered by design, not by assertion.
- All open questions are now **measurable acceptance gates**, not assumptions.

**What GO means:** proceed to *implementation and feasibility pilots*. It does **not** mean the architecture has been shown to work, that it fits the hardware, or that it will outperform baselines. Stage 5 must pass G1–G4 and G6–G10 before any large-scale run. G5 runs at the start of Stage 6.
