# Stage 4 Critical Architecture Review

**Stage 4 deliverable.** Four simulated adversarial reviewers examined the draft architecture. Each issue states the weakness, its severity and the **revision applied**, with the document that changed. Issues marked "residual" are accepted limitations.

## Reviewer DL: deep learning researcher

| # | Weakness | Severity | Revision |
|---|---|---|---|
| DL-1 | "Disagreement features are deterministic functions of the scores. An MLP could learn them." | High | The information levels (IB, AL, NEW) are made explicit ([disagreement_feature_specification.md](disagreement_feature_specification.md) §2). Added **SET-A vs SET-B**, where both get aligned per-sentence inputs (a clean inductive-bias test), and **A-rf49** (random functions with the same aligned access) and **B-shuf** (pairing destroyed). |
| DL-2 | "Capacity comparisons are unfair: B has more inputs." | High | Exact parameter matching: MLP-s within +0.43%, SET within −1.48% (computed). MLP-s×4 control. The LR fallback uses A-rf as the capacity control ([fusion_model_architecture.md](fusion_model_architecture.md) §3, §7). |
| DL-3 | "Attention pooling is gratuitous." | Low | Kept only in SET: a single scoring vector for masked pooling over a variable number of sentences, initialized at zero so it starts as mean pooling. It is not the primary model. |
| DL-4 | "Seed-averaging gives learned models an ensemble advantage." | Medium | Single-seed sensitivity was already in the SAP. Retained. |
| DL-5 | "There is no label for claim-level temperature." (**This found a real flaw in Stage 3.**) | High | Per-level temperature was replaced by the **label-free clipped logit** (Eq. 11) and z-scoring ([mathematical_formulation.md](mathematical_formulation.md) §10, change 1). |

## Reviewer NLP: factuality researcher

| # | Weakness | Severity | Revision |
|---|---|---|---|
| NLP-1 | "Errors are shared: φ and κ use the same NLI family as the verifier." | High | Added **non-NLI** quality signals ($c^{lex}$, $c^{num}$, μ, ω). Ablation **E8-Qbackbone** computes φ and κ with a different (base-size) NLI model. Residual: the V2 runs still use V1 for Q. |
| NLP-2 | "Concatenated-claims NLI is a weak coverage test." | High | Four heterogeneous coverage signals. The limitations are enumerated, especially compositional errors (T13). Validation rules V2 and V4 can drop signals **using dev-pilot evidence only** ([decomposition_quality_architecture.md](decomposition_quality_architecture.md)). |
| NLP-3 | "Evidence availability differs across levels: long responses are disadvantaged." | Medium | **Response windows** with conjunction semantics instead of truncation; one shared chunk set; the disadvantage is documented as a real source of disagreement (T6, T10), measured with the truncation flag and the chunk ablation ([evidence_processing_architecture.md](evidence_processing_architecture.md) §5). |
| NLP-4 | "MiniCheck is used outside its documented regime (multi-sentence windows, non-official chunks)." | Medium | Documented. E13-native compares against the official chunking; G10(c). Residual. |
| NLP-5 | "Mapping D2T `None` to 'no' would create false contradictions." | High | The linearization maps `None` → "not provided", with a preservation invariant test. |
| NLP-6 | "Small-model extraction is weak (CoRefact F1 < 0.5)." | High | Prompt rules 4–5 target D4 and D6; grammar-constrained output; status taxonomy with no silent drops; G3 with a fallback ladder. Residual: quality is still uncertain. |
| NLP-7 | "Diagnostic 'patterns' could be read as causal explanations." | Medium | Alg. 14 emits rule-based *pattern labels* with a mandatory disclaimer. E12 reports associations only. |

## Reviewer ST: statistical methodologist

| # | Weakness | Severity | Revision |
|---|---|---|---|
| ST-1 | **"The annotation pilot comes from test but informs design (flags, quality-signal drops, extractor choice): test leakage."** (**A real flaw found in Stage 3.**) | High | **The pilot was moved to the dev split** ([annotation_protocol.md](annotation_protocol.md) §2; [mathematical_formulation.md](mathematical_formulation.md) §10, change 6). The test subset is evaluation only. |
| ST-2 | "Choosing the calibrator on dev adds a forking path." | Low | **Platt is fixed as primary**; the others are pre-declared secondary comparisons. |
| ST-3 | "Hyperparameter budgets differ (random-30 vs grids)." | Medium | A **uniform 36-configuration grid** for every learned model (13 for LR, its whole space). |
| ST-4 | "Max and min pooling encode response length, so length becomes a shortcut." | Medium | No count features; length-stratified evaluation (E1); a sensitivity run adds log(1+n) to every model. Residual: length remains a partial confound. |
| ST-5 | "B-shuf is degenerate for single-sentence responses." | Low | Their share is reported. Single-sentence responses are kept unshuffled. |
| ST-6 | "The selected learner L\* could be chosen opportunistically." | Medium | Rule L\* is pre-specified, uses dev only, is logged in pre-registration, and applies to all confirmatory models. |
| ST-7 | "Sentence labels projected from spans are noisy." | Medium | The $Y_R=\max Y_s$ invariant check (≥ 99.5%); SET's sentence loss is auxiliary only (λ_s, which can be 0); human evaluation on the annotated subset. |

## Reviewer SE: software and reproducibility engineer

| # | Weakness | Severity | Revision |
|---|---|---|---|
| SE-1 | "`response_format=json_schema` is silently ignored by llama-cpp-python." | High | Use an explicit **GBNF grammar** (`grammar=`), plus a strict parser ([claim_extraction_architecture.md](claim_extraction_architecture.md) §5). |
| SE-2 | "Library defaults are not greedy." | High | `temperature=0.0` is set explicitly; the decoding parameters are hashed into the cache key. |
| SE-3 | "The embedded GGUF chat template differs from upstream." | Medium | The ChatML prompt is rendered explicitly from a pinned template string. |
| SE-4 | "The fast DeBERTa-v3 tokenizer lacks byte fallback ([UNK])." | Medium | [UNK] rate logged; G6 threshold; switch to the slow tokenizer, documented. |
| SE-5 | "MiniCheck fp32 does not fit; fp16 overflows." | High | bf16 only if G10 agreement passes; otherwise fp32 on Colab; fp16 forbidden. |
| SE-6 | "Cache staleness." | Medium | Content-hash keys; versioned directories; lineage in every manifest; G8 re-runs. |
| SE-7 | "The fallback DeBERTa-base has an unset `model_max_length`, which disables truncation." | Low | Pass `max_length=512` explicitly in the adapter. |
| SE-8 | "The SmolLM3 default system header inserts today's date, so prompts change daily." | Medium | Use `/system_override` with an empty system prompt and `/no_think` if the fallback is used. |

## Residual risks (no revision removes them)

1. Decomposition quality may be poor. The main hypotheses then weaken, while the fallback framing gains value.
2. The NLI and verifier share errors (partly mitigated).
3. A single primary dataset, with known under-labelling.
4. Hardware throughput is unknown. The minimum viable configuration may be the realistic one.
5. The SESOIs are near the detection limit for less-correlated comparisons.
6. Disagreement features may turn out to be purely redundant. That would be a legitimate, publishable negative finding under the pre-registered interpretation table.
