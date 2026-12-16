# Stage 4: Final Architecture Design

## When Granularities Disagree: Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection

**Date:** 2026-12-16. **Status:** architecture blueprint. **No code has been written, no model has been downloaded or trained, no annotation has been done, and no experiment has been run.** Every numeric example is hypothetical. Every hardware figure is theoretical until the Stage 5 gates pass.

This document is self-contained. The supporting documents give the details:

| Topic | Document |
|---|---|
| Equations | [mathematical_formulation.md](mathematical_formulation.md) |
| Components | [architecture_component_specification.md](architecture_component_specification.md) |
| Claim extraction | [claim_extraction_architecture.md](claim_extraction_architecture.md) |
| Evidence processing | [evidence_processing_architecture.md](evidence_processing_architecture.md) |
| Verification | [verification_architecture.md](verification_architecture.md) |
| Decomposition quality | [decomposition_quality_architecture.md](decomposition_quality_architecture.md) |
| Disagreement | [disagreement_feature_specification.md](disagreement_feature_specification.md) |
| Fusion | [fusion_model_architecture.md](fusion_model_architecture.md) |
| Training | [training_objective_and_optimization.md](training_objective_and_optimization.md) |
| Calibration | [calibration_architecture.md](calibration_architecture.md) |
| Tensors and features | [tensor_and_feature_specification.md](tensor_and_feature_specification.md) |
| Algorithms | [algorithm_pseudocode.md](algorithm_pseudocode.md) |
| Worked examples | [worked_examples.md](worked_examples.md) |
| Compute | [computational_complexity_analysis.md](computational_complexity_analysis.md) |
| Stage 5 blueprint | [stage5_implementation_blueprint.md](stage5_implementation_blueprint.md) |
| Stage 5 gates | [stage5_validation_gates.md](stage5_validation_gates.md) |
| Critical review | [stage4_critical_review.md](stage4_critical_review.md) |

Editable diagrams are in [figures/](figures/), as eight Mermaid files.

---

## 1. Plain-language overview

We check an LLM answer against its supporting text at three zoom levels: **the whole answer, each sentence and each small fact (claim)**. Each check is done by a frozen, pretrained "fact checker". We never retrain the checkers.

When the zoom levels disagree, the system asks two extra questions about the claim-splitting step:
- *Did the splitter invent or distort something?* This is the **faithfulness** check.
- *Did it leave something out?* This is the **coverage** check.

A very small learned model (about 2,300 parameters) combines all the signals. A two-number calibration step then turns its output into an honest probability that the answer contains a hallucination. The study is designed to show **whether** this helps, and **why**: through modelling disagreement, through the extra splitting-quality information, or merely through extra model capacity.

## 2. End-to-end architecture (Fig. 1)

```mermaid
flowchart TD
    IN["Context C (+Q) + response R"] --> LIN["Linearize (Eq.1)"]
    IN --> SEG["Segment σ (spaCy)"]
    SEG --> EXT["Claims: Qwen3-4B-Instruct-2507, greedy (frozen)"]
    LIN --> CH["Chunks T_c=256, 1-sent overlap"]
    SEG --> WIN["Response windows T_h=240"]
    CH --> VER["Frozen V1 NLI (E/N/X) · V2 MiniCheck (support)"]
    WIN --> VER
    SEG --> VER
    EXT --> VER
    VER --> LVL["Level scores r, p_i, q_ij (max over chunks)"]
    LVL --> NORM["Clipped logit + z-score"]
    EXT --> DQ["PROPOSED: decomposition quality φ, κ, c_lex, c_num, μ, ω"]
    VER --> DQ
    NORM --> DIS["PROPOSED: disagreement δ, D±, J, W, Δ, σ_L"]
    DQ --> RCD["PROPOSED: reliability-conditioned D±·φ/κ"]
    DIS --> RCD
    NORM --> POOL["Masked pooling → f ∈ R^30/49/44/71"]
    DIS --> POOL
    DQ --> POOL
    RCD --> POOL
    POOL --> FUS["TRAINABLE fusion: LR / MLP-s (H=32) / SET"]
    FUS --> CAL["TRAINABLE Platt σ(az+b) on cal split"]
    CAL --> OUT["P(hallucinated), ŷ, diagnostics"]
```

| Kind | Components |
|---|---|
| **Frozen** | spaCy; Qwen3-4B extractor; V1 `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` @ `b3546ea6…`; V2 `lytang/MiniCheck-Flan-T5-Large` @ `96eafd01…` |
| **Trainable** | Fusion (at most 9,361 parameters across all models; 2,337 for the proposed MLP-s) and Platt (2) |
| **Cached** | Segments, chunks, claims, pairs, scores, features (versioned, content-hashed) |
| **Proposed** | Decomposition-quality signals *as detection inputs*; disagreement features; reliability-conditioned disagreement; the factorial attribution design |

## 3. Mathematical summary

Full numbered equations (1)–(38) and the notation table are in [mathematical_formulation.md](mathematical_formulation.md).

1. **Inputs.** $\tilde C=\mathrm{Lin}_\tau(C)$; $(s_i)=\sigma(R)$; $A_i=\mathrm{Extract}(R,i,Q)$ with parent map $\pi$; chunks $c_k$ ($T_c$ = 256) and response windows $W_w$ ($T_h$ = 240).
2. **Verification.** For any hypothesis $h$: $e=\max_kP_E(c_k,h)$, $x=\max_kP_X$; $n$ and $u$ come from the decisive chunk. The response is the conjunction over windows, $r_e=\min_w e(W_w)$.
3. **Normalization.** The clipped logit $\ell(p)$ with $\varepsilon=10^{-4}$ is label-free; features are z-scored on the fit split.
4. **Decomposition quality.**
   - Faithfulness: $\phi_{ij}=P_E(P_i, a_{ij})$.
   - Coverage: $\kappa_i=P_E(\oplus_j a_{ij}, s_i)$.
   - Plus lexical and numeric coverage, a qualifier flag μ and an unresolved-reference flag ω.
5. **Disagreement.**
   - Claim-implied verdict: $\hat p_{i,e}=\min_j q_{ij,e}$.
   - $\delta^e_i=\ell(p_{i,e})-\ell(\hat p_{i,e})$.
   - $D^+_i=p_{i,e}(1-\hat p_{i,e})$ and $D^-_i=(1-p_{i,e})\hat p_{i,e}$.
   - The JS divergence $J_i$ and the within-sentence range $W_i$.
   - Response gaps $\Delta^{RS},\Delta^{RC}$ and the level dispersion $\sigma_L$.
   - Reliability-conditioned: $D^+\phi$, $D^+(1-\phi)$, $D^-\kappa$, $D^-(1-\kappa)$.
6. **Fusion.**
   - $z=\mathbf w^\top\tilde{\mathbf f}+b$ (LR); or
   - $z=\mathbf w_2^\top\mathrm{ReLU}(\mathbf W_1\tilde{\mathbf f}+\mathbf b_1)+b_2$ (MLP-s); or
   - a per-sentence MLP with masked attention pooling (SET).
7. **Calibration and decision.** $\eta^{cal}=\sigma(az+b)$, with $(a,b)$ fitted by NLL on the cal split; $\hat Y=\mathbb 1[\eta^{cal}\ge\theta^*]$, with $\theta^*$ the MCC-optimal threshold on dev.

## 4. Feature representations and model dimensions (V1)

| Group | Dims | Models |
|---|---|---|
| G-R response | 5 | All |
| G-S sentence pools | 12 | All |
| G-C claim pools | 13 | All |
| G-AL aligned raw pairs | 4 | A-al |
| G-D disagreement | 19 | B, B-shuf, C |
| G-Q decomposition quality | 14 | C-noD, C |
| G-QD reliability × disagreement | 8 | C |
| G-RF random aligned functions | 19 / 41 | A-rf49 / A-rf71 |

**Exact trainable parameters.** These come from [notes/stage4_param_counts.py](notes/stage4_param_counts.py). The capacity target is $P^\star=2{,}337$.

| Model | F | LR | MLP-s (H) | MLP-s params | MLP-s×4 |
|---|---|---|---|---|---|
| A | 30 | 31 | 73 | 2,337 | 9,345 |
| A-al | 34 | 35 | 65 | 2,341 | 9,361 |
| A-rf49 / B / B-shuf | 49 | 50 | 46 | 2,347 | 9,334 |
| C-noD | 44 | 45 | 51 | 2,347 | 9,339 |
| A-rf71 | 71 | 72 | 32 | 2,337 | 9,345 |
| **C (primary)** | **71** | **72** | **32** | **2,337** | 9,345 |

| Other model | Parameters |
|---|---|
| SET-A | 541 |
| SET-B | 533 |
| SET-C-noD | 536 |
| SET-C | 541 |
| Model D | 16 |

V2 runs use reduced sizes (A = 18, B = 33, C-noD = 32, C = 55) with the same matching rule.

## 5. Training and calibration configuration

- **Splits:** RAGTruth train is split by source (with MinHash grouping) into fit 70%, dev 15% and cal 15%, using seed 20261216. The official test split is scored once.
- **Loss:** unweighted BCE (calibration-preserving). SET adds an auxiliary sentence BCE weighted by $\lambda_s\in\{0, 0.5, 1\}$.
- **Optimization:**
  - MLP and SET: AdamW; lr {3e-4, 1e-3, 3e-3}; weight decay {0, 1e-4, 1e-3, 1e-2}; dropout {0, 0.1, 0.2} (for SET, $\lambda_s$ replaces dropout); batch 256 (128 for SET); up to 300 epochs; early stopping on dev NLL with patience 25.
  - LR: L-BFGS over 13 values of C.
- **Equal tuning budget:** 36 configurations for every learned model (13 for LR). The configuration is selected on mean dev NLL over 3 seeds, then retrained with 10 seeds and the predictions averaged.
- **Learner rule L\* (dev only):** use MLP-s for the proposed model only if it beats LR by at least 0.02 dev AUPRC without worse dev NLL. Otherwise use LR.
- **Calibration:** Platt as primary. Temperature, isotonic and no calibration are secondary, applied identically to every baseline.

## 6. Data flow and caching

```
raw (sha-verified) → linearized sources → segments → chunks/windows → claims (+raw) → pairs
→ scores_v1 / scores_v2 → level scores → quality + disagreement → pooled & per-sentence features
→ fusion training (fit/dev) → Platt (cal) → frozen preregistration → test scoring (once)
```

- Every arrow writes a **versioned, content-hashed** cache that records its lineage ([stage5_implementation_blueprint.md](stage5_implementation_blueprint.md) §3).
- All compared methods read the **same score cache**. The evaluator refuses to compare methods built from different caches.

## 7. Theoretical hardware feasibility (not measured)

| Component | Peak estimate | Where it runs |
|---|---|---|
| V1, bf16, batch 16 × 512 | About 1.6–2.0 GB | Local GPU |
| V2, bf16 | About 2.2–2.6 GB, **only if** the bf16 vs fp32 agreement gate passes | Local GPU; otherwise fp32 on Colab |
| Extractor Qwen3-4B Q4_K_M | About 3.1–3.9 GB. **Marginal**: use q8_0 KV at 2k context, or partial offload, or the SmolLM3-3B fallback | Local GPU or Colab |
| Fusion and calibration | Under 100 MB | CPU |

**Workload (full data):** about 1.83M V1 pair evaluations, about 1.32M V2 evaluations and about 145k extraction calls. Extraction dominates: about 100–225 h locally, against about 3–10 h on Colab. **These are all assumptions until gate G2.**

## 8. Changes from Stage 3, documented

| Stage 3 | Stage 4 | Why |
|---|---|---|
| Per-level temperature normalization | Label-free clipped logit | Claims have no labels |
| Calibrator chosen on dev | Platt fixed as primary | Removes a forking path |
| Response truncated if too long | Response windows (conjunction) | No silent truncation |
| Mostly NLI-based quality signals | Added lexical, numeric and qualifier signals | Reduces shared errors |
| Annotation pilot drawn from **test** | **Dev** | **Pilot results inform design; using test data would leak** |
| 30 random configurations per model | An identical 36-configuration grid for every model | Equal, reproducible budgets |
| MiniCheck in bf16 assumed | bf16 only after the fp32 agreement gate; official input format adopted (`"predict: " + chunk + "</s>" + claim`) | Verified official code |
| — | Controls added: B-shuf, aligned A-rf, SET-A vs SET-B | Answer the "a network can learn it" objection |

## 9. What remains unresolved (resolved by the Stage 5 gates, not by assumption)

1. Real VRAM and throughput (gates G1, G2).
2. Extraction quality under greedy decoding (G3).
3. Annotation reliability, especially with a single annotator (G4).
4. bf16 vs fp32 fidelity for both verifiers (G10).
5. Dev-based statistical power (G5, at the start of Stage 6).
6. Whether each quality signal is valid (checks V1–V4, on the dev pilot).
7. The licence terms for releasing derived caches.
