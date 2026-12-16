# Testing Report (Stage 5)

The latest run gave **49 passed, 0 failed**, including 4 new regression tests in `test_regressions_extraction.py`: grammar termination, truncation detection from `stop_type`, grammar-v1, runtime and decoding isolation, and exact-key retrieval. The command was `python -m pytest -rA -q`, and the per-test record is in `outputs/logs/pytest_report.txt`. Gate scripts (real-data and GPU checks) are reported separately in [validation_gate_results.md](validation_gate_results.md).

## 1. Test inventory

| File | Type | Tests | What it covers |
|---|---|---|---|
| `test_core_units.py` | **Synthetic** | 10 | D2T linearization (None → "not provided", never "no"; nested dictionaries; every value preserved; deterministic); span → sentence projection and 3-way types; grouped splits (no leakage, near-duplicate grouping, deterministic, a leakage detector that fires on an injected error); chunking (token budget, one-sentence overlap, full coverage, long-sentence splitting); response windows; BM25 cap; chunk aggregation and the clipped logit; claim-output parsing (no-claim, bullets, junk; only the leading bullet is stripped); claim statuses (valid, duplicate, trivial, novel content, too long, copy of sentence); prompt rendering (VeriScore window, `<SOS>`/`<EOS>`, QA format, ChatML) |
| `test_features_worked_examples.py` | **Synthetic fixtures** (hypothetical scores from Stage 4) | 6 | Reproduces every Stage 4 worked-example value within ±0.001 (Examples A, B and C: δ, D±, J, W, Δ, σ_L, reliability-conditioned D); feature group sizes (5/12/13/4/19/14/8) and model sizes (30/34/49/44/71; V2: 18/33/32/55); missing-claim rules (p̂ ← p, D = 0, NaN pools, z0); the B-shuf control changes only the pairing |
| `test_models_calibration_eval.py` | **Synthetic** | 21 | **Exact parameter counts** for every approved model (MLP-s: 2,337 / 2,341 / 2,347 / 2,347 / 2,337; ×4 controls up to 9,361; SET: 541 / 533 / 536 / 541; D: 16); forward and backward passes, finite gradients, parameters update; a training smoke run (early stopping, checkpoint round-trip, bit-identical reruns); Platt scaling recovers known (a, b); the calibration-split guard refuses dev; temperature and isotonic calibrators; metrics against scikit-learn; ECE edge cases; cluster bootstrap reproducibility; paired difference; Holm; outcome categories; fixed rules stay in [0, 1]; the HallDetect veto; quality lexicon (changed numbers, lost negation or modality, unresolved pronoun, omitted fact); **test-label sealing and the test lock**; score-cache resume and manifest-mismatch refusal; claim extractor with a fake server (cache hit, retry, failure, timeout, a different model **or a different runtime** gives a cache miss) |
| `test_segmenter.py` | **Synthetic** | 3 | Abbreviations (Dr., St.), decimals and percentages, bullets and list markers, the incomplete flag, CRLF, empty text; offset invariants |
| `test_realdata_integration.py` | **Real data (official TRAIN only)** | 5 | Linearization of 100 real Yelp records (every value preserved; every `None` attribute → "not provided"; every `False` → "no"); segmentation invariants on 200 fit responses; the processed test table has **no label columns**; the split manifest matches its hash and no group crosses splits; annotation validator and Krippendorff's α |

## 2. Defects found by tests and pilots (all fixed)

| # | Found by | Defect | Fix |
|---|---|---|---|
| 1 | Unit test | Equal-mass ECE split tied probabilities across bins (a constant, perfectly calibrated predictor got ECE 0.396) | Quantile bin edges ([implementation_changes.md](implementation_changes.md) #4) |
| 2 | Code review | B-shuf seed used Python `hash()`, which is randomized per process, so it was not reproducible | sha256-based seed |
| 3 | Code review | The smoke script's local `load()` shadowed the calibration `load()` | Renamed |
| 4 | Review while preparing Colab | The claim-cache key did not include the runtime, so local and Colab claims could mix | Runtime added to the key, plus a regression test |
| 5 | Dev pilot | `NaN` question passed to the prompt builder (non-QA tasks) | NaN → None |
| 6 | **Dev pilot** | **The grammar forbade end-of-sequence, so every sentence ran to 384 tokens and produced repetitive claims** | Grammar v2 (#14); its output is identical to unconstrained output |
| 7 | Dev pilot | Truncation not detected (llama.cpp `stop_type`) | #15 |
| 8 | Real-data test | (False alarm) My own assertion was badly written; the linearization itself was correct | Assertion corrected |
| 9 | Tooling | A PowerShell edit introduced a UTF-8 BOM and garbled text (Â§) | Repaired; no further PowerShell file edits |
| 10 | Audit | Claim loading picked records by (response, sentence index) and runtime only, so grammar-v1 records could have been chosen by file order | Exact-key lookup, plus a real-cache audit (0 stale records loaded) |
| 11 | Gate G8 | V1 bf16 and V2 bf16 scores change with batch composition | V1 switched to fp32 (G10a fallback); V2 documented |
| 12 | Feature validation | The checker (not the pipeline) mixed float32 and float64 arithmetic (1e-7 differences) | Checker given float64 inputs; the strict tolerance was kept, and the result is exact |

## 4. Real-data gate scripts (beyond pytest)

| Script | Result |
|---|---|
| `scripts/gate_g6_projection.py --split dev` | 2,268/2,268 consistent |
| `scripts/validate_features.py <pilot>` | Exact re-derivation; all checks pass on 3 pilots |
| `scripts/cache_audit.py` | Pass |
| `scripts/gate_g8_repro.py` | CPU ✅, extractor ✅, V1 fp32 ✅, V1 bf16 ❌, V2 bf16 ❌ |
| `scripts/gate_g10_verifier.py` | (a) V2 ✅ V1 ❌→fp32; (b) MNLI ✅, LLM-AggreFact blocked; (c) descriptive |
| `scripts/smoke_train_calibrate.py` | All models train; parameter counts as specified; Platt split guard ✅ |

The smoke test used features built from the V1 **bf16** cache. It is a pipeline check only. fp32 features for all pilots were built and range-checked (0 NaN or infinite values).

## 3. Not covered by automated tests

- GPU verifier outputs (checked by gate G10, not by unit tests).
- Real extractor quality: this needs human annotation (gate G3).
- Model D end-to-end training: implemented and its parameter count tested, but optional and not trained.
- External datasets (FaithBench, LLM-AggreFact): no loaders yet. These are Stage 6 extensions, and LLM-AggreFact is gated.
