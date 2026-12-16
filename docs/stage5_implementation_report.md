# Stage 5 Implementation Report

**Date:** 2026-12-16. **Scope:** implementation and feasibility pilots only. **No official-test evaluation and no scientific experiment.** All data used come from RAGTruth official-train-derived splits.

## 1. Completion status

The status labels are:
- **IV**: implemented and verified;
- **IU**: implemented but not exercised;
- **Syn**: tested only on synthetic data;
- **Real**: tested on real pilot data;
- **Pending**: needs human input;
- **Future**: Stage 6.

| Area | Module / script | Status |
|---|---|---|
| Environment | `.venvs/hmg` (Python 3.11.15), `requirements.txt`, `env_report.py` | IV |
| Assets | `download_assets.py` (hash-verified; direct-HTTP resume) | IV: dataset, prompts, V1, V2, GGUF, llama.cpp all verified |
| Data | `data/ragtruth.py` (test-label seal), `linearize.py`, `splits.py` (MinHash groups), `labels.py`; `prepare_data.py` | IV (Syn + Real) |
| Segmentation | `segment/segmenter.py` | IV (Syn + Real: 2,268 dev and 200 fit responses) |
| Claim extraction | `decompose/prompt.py` (VeriScore-derived; grammar v2), `llama_server.py`, `extractor.py` (exact-key cache), `validate.py` | IV (Real: 519 sentences; 60/60 reproducible) |
| Evidence | `evidence/chunker.py` (shared 256-token chunks, windows, BM25 cap) | IV (Syn + Real). The BM25 cap is IU on RAGTruth (never triggered). |
| Verifiers | `verify/adapters.py` (NLI E/N/X by label name; MiniCheck official format), `runner.py` (keyed, resumable shards) | IV (Real: V1 bf16 and fp32, V2 bf16 and fp32 reference) |
| Features | `features/levels.py`, `quality.py`, `disagreement.py`; `pipeline.py` | IV (Syn fixtures and exact real re-derivation) |
| Fusion | `fusion/models.py` (MLP-s, SET, Gated D), `rules.py` (10 fixed rules) | IV (Syn and Real smoke). Model D: IU (parameter count tested, not trained). |
| Training | `training/train.py` (AdamW, early stopping, determinism, LR, grids, checkpoints) | IV (Syn and Real smoke). The full 36-setting grid is Future, by design. |
| Calibration | `calibration/calibrate.py` (Platt, temperature, isotonic, threshold, split guard) | IV (Syn and Real smoke) |
| Evaluation | `evaluation/metrics.py`, `bootstrap.py` (cluster bootstrap, Holm, outcome categories), `test_lock.py`; `score_test.py` | IV (Syn). The lock is **verified to refuse** (exit code 3). Test scoring is Future. |
| Annotation | `annotation/export.py` (CSV, `.xlsx` with dropdowns, numbered viewers, validator, α); `export_annotation_pilot.py` | IV (files produced, validator tested). **Labels: Pending (you).** |
| Colab | `notebooks/colab/claim_extraction_colab.ipynb` | IU (not run; commands cross-checked against the scripts) |
| External datasets (FaithBench, LLM-AggreFact) | — | Future (LLM-AggreFact is gated) |

## 2. Repository structure (actual)

```
TU9 research papare/          (OneDrive: code, configs, docs, small outputs)
├─ configs/ default.yaml, assets.yaml
├─ src/hallucination_mg/ {data, segment, decompose, evidence, verify, features, fusion,
│                         training, calibration, evaluation, annotation, utils} + config.py, pipeline.py
├─ scripts/ 19 entry points (see README)
├─ tests/ 5 files, 49 tests
├─ prompts/veriscore/ (Apache-2.0 templates, pinned commit)
├─ data/splits/ (manifest + sha256), data/annotations/pilot_dev/ (annotation pilot)
├─ notebooks/colab/
├─ outputs/ logs/, gates/, pilots/, benchmarks/
└─ docs/
C:\Users\MSI\hmg_store\       (outside OneDrive: models 9.7 GB, raw/processed data, caches, runtime)
C:\Users\MSI\.venvs\hmg\      (outside OneDrive: Python environment)
```

The structure follows the Stage 4 blueprint, with one adaptation: large artefacts live outside OneDrive to avoid syncing gigabytes.

## 3. Models

| Model | Loaded? | Notes |
|---|---|---|
| V1 `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` @ b3546ea6 | ✅ bf16 and fp32 | **fp32 required** (G10a); MNLI sanity 0.920 |
| V2 `lytang/MiniCheck-Flan-T5-Large` @ 96eafd01 | ✅ bf16 (and fp32 reference on GPU at batch 1) | bf16 agreement passes; bf16 batch nondeterminism documented |
| Extractor `unsloth/Qwen3-4B-Instruct-2507-GGUF` Q4_K_M @ a06e946b | ✅ (llama.cpp b13346 CUDA 13.5) | Fully on the GPU, 3.1 GiB device-level |
| V1 base fallback; SmolLM3 fallback | Not downloaded | Not needed (no gate required them) |
| **Models that failed to load** | **None** | — |

## 4. Pilot findings

### Claim extraction (measured, 75 responses / 519 sentences)

| Measure | Value |
|---|---|
| Usable claims per sentence | 1.96 |
| "No verifiable claim" | 8.1% |
| Failures / truncations | 0 / 0 (after the grammar fix) |
| Time per sentence | 3.5 s |
| Reproducibility | 60/60 byte-identical |

**Quality is not yet known.** It needs your annotation (G3). The `novel_content` flag is low-precision: 31.8% flagged, mostly inflection or paraphrase. It is not evidence of invention and is not used by any feature.

### Decomposition-quality signals

They are computed for every sentence that has claims, with no NaN in the pilots. **Their validity is untested** until human D-codes exist (checks V1–V4 in the Stage 4 decomposition-quality architecture).

### Features

All 71 pooled and 29 per-sentence features are produced. They are bit-reproducible, match an independent derivation exactly, and respect the ranges and missing-value rules.

## 5. Known issues and bugs

**Open:**
1. **V2 bf16 batch-nondeterminism** (G8: 0.0106 > 1e-3). Documented; a decision is offered.
2. **MiniCheck chunking sensitivity** (r = 0.80). A risk for V2 comparisons.
3. **V2 peak RAM about 4.9 GB** on a machine with 1–4 GB free, so paging is likely.
4. **`novel_content` heuristic** has low precision (informational only).
5. The testing report's section order is cosmetic (section 4 is listed before 3).

**Fixed:** 12 defects, listed in [testing_report.md](testing_report.md) §2.

## 6. Architectural deviations

**None at the level of the research design.** The implementation and gate-driven changes are listed in [implementation_changes.md](implementation_changes.md) and [stage5_change_log.md](stage5_change_log.md). The most consequential is **V1 in fp32**, a pre-defined fallback.
