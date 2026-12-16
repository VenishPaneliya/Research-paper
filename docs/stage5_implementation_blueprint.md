# Stage 5 Implementation Blueprint

**Stage 4 deliverable: interfaces only, no code.** This document extends the directory layout in [reproducibility_plan.md](reproducibility_plan.md) §6. Package name: `hallucination_mg`.

## 1. Environment specification (pinned in Stage 5)

| Package | Constraint | Purpose |
|---|---|---|
| Python | 3.11.x (a separate conda environment; the base Python 3.13 is not used, for wheel availability) | — |
| torch | CUDA 12.x build that supports compute capability 8.6; exact version pinned at install | V1, V2, fusion |
| transformers | Exact version pinned (record whether 4.x or 5.x, because the DeBERTa tokenizer behaviour differs) | Adapters |
| sentencepiece, protobuf | Pinned | Slow DeBERTa tokenizer fallback |
| llama-cpp-python | 0.3.38 (CUDA build) | Local extractor |
| spacy | 3.8.x + `en_core_web_sm` 3.8.0 (wheel sha256 pinned) | Segmentation, lexical features |
| scikit-learn, numpy, scipy, pandas, pyarrow | Pinned | LR, isotonic, metrics, caches |
| datasketch | Pinned | MinHash near-duplicate check |
| rank-bm25 | 0.2.2 | Cap fallback (external data) |
| pyyaml, pydantic | Pinned | Configuration schemas |
| pytest, hypothesis | Pinned | Tests |
| matplotlib | Pinned | Figures |
| Optional | vllm (Colab/Linux only), mlflow (offline) | Bulk extraction, logging |

The resolved files are `environment.yml` and `requirements.lock`. `scripts/env_report.py` writes the GPU, driver, CUDA and package versions into every run directory.

## 2. Module responsibilities and interfaces

| Module | Key classes / functions | Input → output contract |
|---|---|---|
| `config/` | `ExperimentConfig` (pydantic), `load_config(path) -> ExperimentConfig`, `resolve_and_hash(cfg) -> (dict, sha256)` | YAML → validated configuration. Unknown keys are an error. |
| `data/loaders.py` | `load_ragtruth(raw_dir, manifest) -> (Sources, Responses)` | Verifies sha256; returns typed dataframes |
| `data/linearize.py` | `linearize(source_info, task, version="lin_d2t_v1") -> str` | Deterministic; property-tested (every scalar value is preserved) |
| `data/splits.py` | `build_splits(sources, seed, ratios, minhash_cfg) -> SplitManifest`; `assert_no_leakage(manifest)` | Group-level, task-stratified splitting |
| `data/labels.py` | `response_label(spans, convention) -> int`; `project_spans(spans, sentences) -> list[int]` | Eq. 34 |
| `segment/segmenter.py` | `class Segmenter(cfg)` with `.split(text) -> list[Sentence]` (`Sentence`: idx, start, end, text, flags) | Alg. 2; reconstruction invariant |
| `decompose/prompt.py` | `render_prompt(sentences, i, question, version) -> str`; `GRAMMAR_BULLETS` | Explicit ChatML |
| `decompose/extractor.py` | `class ClaimExtractor(backend: LlamaCppBackend or HFBackend, cfg)` with `.extract(response, sentences, question) -> list[ClaimRecord]` | Alg. 3; idempotent by cache key |
| `decompose/validate.py` | `validate_claims(raw, sentence, window) -> list[ClaimRecord]` | Status assignment (claim-extraction architecture §6) |
| `evidence/chunker.py` | `chunk_context(text, segmenter, tokenizer, T_c=256, overlap_sents=1) -> list[Chunk]`; `make_windows(sentences, tokenizer, T_h=240)` | Alg. 4 |
| `evidence/select.py` | `select_chunks(chunks, hypothesis, k_max=16) -> list[int]` | Alg. 5 |
| `verify/adapters.py` | `class NLIAdapter(model_id, revision, dtype)` with `.score(pairs) -> np.ndarray[N,3]` (E, N, X order enforced); `class MiniCheckAdapter(...)` with `.score(pairs) -> np.ndarray[N]` | Alg. 6. The label mapping is asserted. |
| `verify/runner.py` | `run_verification(pair_table, adapter, cache_dir, batch_size) -> CacheRef` | Batching, out-of-memory backoff, sharded atomic writes |
| `features/levels.py` | `aggregate_chunks(probs) -> (e, x, n, u, k*)`; `level_scores(response_id) -> LevelScores` | Eqs. 7–10 |
| `features/decomp_quality.py` | `quality_features(sentences, claims, faith_probs, cov_probs, lexicons) -> np.ndarray[n,9]` | Eqs. 12–16 |
| `features/disagreement.py` | `disagreement_features(levels, parent, quality, shuffle_seed=None) -> (per_sent[n,7], qd[n,4], global[5])` | Eqs. 17–24 |
| `features/pooling.py` | `pool_response(per_sent, mask, groups) -> np.ndarray[F]`; `random_features(u_raw, omega)` | Eq. 25; G-RF |
| `features/build.py` | `build_feature_cache(score_cache, claims_cache, split_manifest, out_dir) -> FeatureManifest` | Alg. 10 |
| `fusion/models.py` | `LRFusion`, `MLPFusion(F, H, p)`, `SetFusion(d_s, d_g, H)`, `GatedFusion()`; `param_count(model)` | Eqs. 28–32. Parameter counts are asserted against the spec. |
| `fusion/rules.py` | `fixed_rule(name, levels) -> score`: mean, min, product, geomean, veto, halldetect_fed, rt4chart_precedence, enoki_max, sentence_max, claim_min | E4 baselines |
| `training/train.py` | `train_model(spec, data, hp, seed) -> TrainedModel`; `grid_search(spec, grid, seeds=(0,1,2)) -> config*` | Alg. 11 |
| `calibration/calibrate.py` | `PlattCalibrator`, `TemperatureCalibrator`, `IsotonicCalibrator` with `.fit(z, y)` and `.transform(z)`; `choose_threshold(p_dev, y_dev) -> θ*` | Alg. 12 |
| `evaluation/metrics.py` | `auprc`, `auroc`, `brier`, `nll`, `ece(p, y, bins=15, scheme="mass")`, `mcc_at`, `reliability_table` | SAP §2; unit-tested against scikit-learn |
| `evaluation/bootstrap.py` | `cluster_bootstrap_indices(source_ids, B, seed)`; `paired_diff_ci(metric, pa, pb, y, idx)`; `holm(pvals)` | SAP §1, §3 |
| `evaluation/report.py` | `outcome_category(delta_ci, sesoi)`; table and figure writers | SAP §5 |
| `annotation/` | `sample_annotation_set(test_features, strata_cfg, seed)`; `export_tasks(...)` (Label Studio JSON or CSV); `import_annotations(...)`; `agreement(...)` (Krippendorff α, κ) | Annotation protocol |
| `logging/` | `RunLogger(run_dir)` with `.log_config`, `.log_metrics`, `.log_artifact` | Plain files canonical |
| `viz/` | `reliability_diagram`, `pareto_plot`, `disagreement_heatmap` | From saved predictions only |
| `scripts/` | `run_segment.py`, `run_decompose.py`, `run_verify.py`, `build_features.py`, `train_fusion.py`, `calibrate.py`, `power_check_dev.py`, `score_test.py`, `make_figures.py`, `env_report.py`, `count_params.py` | Command-line entry points; each takes `--config` |
| `tests/` | `test_linearize.py`, `test_segment.py`, `test_labels.py`, `test_chunker.py`, `test_adapters.py` (label mapping on toy inputs), `test_features_worked_examples.py` (reproduces [worked_examples.md](worked_examples.md)), `test_pooling_masks.py`, `test_param_counts.py`, `test_metrics.py`, `test_bootstrap.py`, `test_no_leakage.py` | Gate G6 |

## 3. Cache schemas (Parquet; one directory per version, with `MANIFEST.json`)

| Cache | Key columns | Payload columns | Lineage stored |
|---|---|---|---|
| `segments/v{N}` | response_id or source_id, sent_idx | start, end, text, flags, n_tok_v1 | Segmenter version, abbreviation-list hash |
| `chunks/v{N}` | source_id, chunk_idx | start, end, text, n_tok_v1, flags | Segmenter version, $T_c$, overlap, linearization version |
| `claims/v{N}` | response_id, sent_idx, claim_idx | claim_text, status, flags | Prompt sha, model revision, GGUF sha, decoding parameters, runtime version |
| `claims_raw/v{N}` | response_id, sent_idx | raw_output, raw_sha256 | Same |
| `scores_v1/v{N}` | pair_id | pE, pN, pX | Model revision, dtype, tokenizer mode, adapter version, claims and chunks versions |
| `scores_v2/v{N}` | pair_id | psup | Same |
| `pairs/v{N}` | pair_id | pair_type, response_id, sent_idx, claim_idx, window_idx, chunk_idx, premise_sha, hypothesis_sha | — |
| `features/v{N}` | response_id | split, label(s), pooled feature columns (by name) | Score, claims and segments cache shas, code commit, feature-spec version |
| `features_sent/v{N}` | response_id, sent_idx | per-sentence vectors, mask, $Y_s$ | Same |

**Invalidation rule:** any change in an upstream hash creates a new downstream version. Nothing is overwritten.

## 4. Configuration files (to be written in Stage 5)

`configs/`:
- `data.yaml`: paths, sha256 values, split ratios and seed, label convention.
- `segment.yaml`
- `decompose.yaml`: model, revision, GGUF sha, prompt version, decoding parameters, grammar.
- `evidence.yaml`: $T_c$, $T_h$, overlap, $K_{\max}$.
- `verify_v1.yaml`, `verify_v2.yaml`: revision, dtype, batch sizes.
- `features.yaml`: groups and order, ε, imputation.
- `fusion/*.yaml`: one per model, giving the feature groups, learner and $H$.
- `training.yaml`: grid, seeds, early stopping.
- `calibration.yaml`
- `evaluation.yaml`: B, bootstrap seed, SESOIs, Holm families.

## 5. Stage 5 work order

1. Environment setup and `env_report`.
2. Gate G1 hardware probe.
3. Data loader, linearization and splits, with gate G7.
4. Segmenter, chunker and tests.
5. Adapters, with G10 (fp32 vs bf16, sanity checks).
6. Extractor plus the **dev pilot extraction** (G3, with the annotation pilot G4).
7. Throughput benchmarks (G2), then choose the configuration.
8. Full caching runs.
9. Features and tests (G6).
10. Fusion, rules and the fairness checklist (G9); cache reproducibility (G8).
11. **Stop.** Stage 6 starts with dev-only development, then G5, `PREREGISTRATION.md`, and the single test run.
