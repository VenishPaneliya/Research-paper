# Reproducibility Instructions (Stage 5)

## 1. What is pinned

| Artefact | Pin | Where recorded |
|---|---|---|
| RAGTruth | Commit `c103204b…` | `configs/assets.yaml`; the files are verified by git blob SHA-1 (`outputs/logs/download_dataset.json`; sha256 values also recorded) |
| V1 DeBERTa-v3-large NLI | Revision `b3546ea6…`; `model.safetensors` sha256 `c03cd208…524b` | `configs/assets.yaml`, `outputs/logs/download_v1.json` |
| V2 MiniCheck-Flan-T5-L | Revision `96eafd01…`; `pytorch_model.bin` sha256 `41291881…26c0` | `outputs/logs/download_v2.json` |
| Claim extractor | `unsloth/Qwen3-4B-Instruct-2507-GGUF` @ `a06e946b…`; Q4_K_M sha256 `3605803b…e597` | `outputs/logs/download_extractor_gguf.json` |
| Runtime | llama.cpp **b13346**, Windows CUDA 13.5 archives sha256-verified | `outputs/logs/download_llama_cpp.json` |
| Prompt | `claim_extraction_v1` = VeriScore templates @ `8714bca2` plus our rule block | `src/hallucination_mg/decompose/prompt.py`; the template sha is stored with every claim |
| Splits | Seed 20261216; manifest sha256 `fb52e967…66d2` | `data/splits/ragtruth_splits_v1.csv(.sha256)` |
| Python environment | `requirements.txt` (exact freeze), Python 3.11.15 | Repository |
| Code version | Content hash of `src/`, `scripts/`, `configs/`, `prompts/` (`utils.io.code_version`) | Every pilot metrics JSON (`code_version`) |
| Configuration | `configs/default.yaml` hash | Every pilot metrics JSON (`config_hash`) |

## 2. Caches and resume

| Cache | Format | Key | Resume behaviour |
|---|---|---|---|
| Claims (`<store>/cache/claims/v1/claims.jsonl`) | Append-only JSONL, flushed and fsync'ed per record | sha256(response ‖ sentence index ‖ window ‖ prompt sha ‖ model ‖ GGUF sha ‖ decoding parameters ‖ segmenter ‖ **runtime**) | Rerun the same command; finished sentences are cache hits |
| Verifier scores (`<store>/cache/scores_<v>_<dtype>_<device>/`) | Atomic Parquet shards plus `MANIFEST.json` | sha256(premise ‖ hypothesis ‖ revision ‖ dtype ‖ tokenizer mode ‖ adapter version) | Only missing keys are scored. A manifest mismatch (for example a different dtype) raises an error instead of mixing results. |
| Features (`<store>/cache/features/pilot_<name>/`) | Parquet | — | Recomputed deterministically from the caches; must be bit-identical (gate G8-cpu) |

**Single-implementation rule (enforced in code).** The claim-cache key includes the runtime ID, and the pipeline loads only claims whose runtime matches `outputs/logs/download_llama_cpp.json`. Local and Colab claims therefore never combine.

## 3. Determinism

| Component | Determinism |
|---|---|
| Segmentation, linearization, chunking, lexical features, splits | Deterministic. Checked by gate G8-cpu and the unit tests. |
| Fusion training | CPU, `torch.use_deterministic_algorithms(True)`, one thread, fixed seeds. A unit test confirms identical predictions across two runs. |
| Verifiers | GPU bf16 is not guaranteed bit-identical. The tolerance (max \|Δp\| ≤ 1e-3) is checked by G8-verifier. |
| Extractor | Greedy decoding, `cache_prompt=false`, one slot, seed 0. Identical-output rate is checked by G8-extractor. **The released cache is the reference.** |

## 4. Test-set protection

- `load_responses` removes official test labels at load time.
- The processed test table contains **no label columns** (checked by a test).
- `scripts/score_test.py` and `evaluation/test_lock.load_test_labels` refuse to run unless `PREREGISTRATION.md` exists with matching SAP and configuration hashes and an explicit authorization line. Verified in Stage 5: exit code 3, "REFUSED".
