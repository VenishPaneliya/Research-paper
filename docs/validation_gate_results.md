# Validation Gate Results (Stage 5)

All values are **measured** on the user's machine on 2026-12-16 unless marked. The thresholds are those in [stage5_validation_gates.md](stage5_validation_gates.md) and were **not** changed after seeing results. Raw records are in `outputs/gates/*.json`, `outputs/pilots/*/*.json` and `outputs/logs/`.

**Data used:** only RAGTruth **official-train**-derived splits:
- dev pilot: 30 responses / 202 sentences;
- fit pilot: 30 / 202;
- cal pilot: 15 / 115;
- the whole dev split (2,268 responses) for G6 projection;
- MNLI validation for G10b.

**The official test set was not evaluated.** Its labels are sealed.

**Environment:** RTX 2050 (compute capability 8.6, 3,305 MiB usable by CUDA), i7-12650H, 15.7 GB RAM (often only 1–4 GB free), Python 3.11.15, torch 2.14.1+cu126, transformers 5.27.1, llama.cpp b13346.

## Summary

| Gate | Status | One-line result |
|---|---|---|
| G1 Hardware and memory | ✅ **PASS** | bf16 supported. Peaks: V1 fp32 2.74 GiB allocated / 3.21 reserved; V2 bf16 2.01 / 2.13; extractor 3,185 MiB device-level; all layers on the GPU |
| G2 Throughput and cost | ⚠️ **PASS for the minimum viable configuration / needs your decision for the full one** | Measured extrapolation: minimum viable about 67 GPU-hours (2.8 days); full about 179 h (7.4 days), which exceeds the default 7-day budget |
| G3 Claim-extraction quality | ⛔ **BLOCKED (human annotation)** | Automatic part passes: 0 / 519 sentences failed (≤ 2% required). The human D1–D5 part is pending your annotation |
| G4 Annotation reliability | ⛔ **BLOCKED (human annotation)** | Pilot prepared (54 sentences); no labels yet |
| G5 Statistical power | ⏸ **Not executable in Stage 5** (Stage 6 gate by design) | Needs dev predictions from fully trained models on full-scale features |
| G6 Feature correctness | ✅ **PASS** | 49/49 tests; worked examples reproduced; independent re-derivation exact (error 0.0) on 30 real responses; projection 2,268/2,268; 0 [UNK]; 0 truncated pairs; Platt a > 0 |
| G7 Data and split integrity | ✅ **PASS** | Raw hashes match; 0 sources or groups cross splits; 0 train–test near-duplicates; test labels physically absent |
| G8 Cache reproducibility | ⚠️ **PARTIAL** | CPU stages bit-identical ✅; extractor 60/60 identical ✅; V1 bf16 ❌ → **V1 fp32 ✅** (5.8e-6); **V2 bf16 ❌ (0.0106)** → documented under the pre-defined fallback |
| G9 Baseline fairness | ✅ **PASS** | Capacity within 1.5%; budgets 36/36/13; identical seeds; unweighted BCE; all below 10k parameters |
| G10 Verifier reliability | ⚠️ **PARTIAL** | (a) V2 bf16 **PASS** (99.6%); **V1 bf16 FAIL (98.4%) → fallback fp32 applied**. (b) V1 MNLI **PASS** (0.920 vs 0.912); V2 LLM-AggreFact **BLOCKED** (gated dataset). (c) V2 chunking sensitivity: r = 0.80 (descriptive) |
| G11 Computational cost | ✅ **Recorded** | [hardware_benchmark_results.md](hardware_benchmark_results.md) |

---

## G1 Hardware and memory (PASS)

- **Procedure:** `scripts/env_report.py`; `run_pilot.py verify` reports `torch.cuda.max_memory_allocated/reserved`; `run_pilot.py extract` polls device-level memory with `nvidia-smi`.
- **Criteria:** bf16 supported; V1 and V2 peak ≤ 3.5 GB; extractor runs fully offloaded or with ≥ 80% of layers on the GPU.

| Component | Peak allocated | Peak reserved | Criterion |
|---|---|---|---|
| V1 bf16 (batch 16) | 1,922.7 MiB | 2,396 MiB | ✅ |
| **V1 fp32 (batch 8)** (required by G10a) | **2,737.5 MiB** | **3,208 MiB** | ✅, but little headroom |
| V2 bf16 (batch 8) | 2,014.9 MiB | 2,134 MiB | ✅ |
| V2 fp32 (batch 1, G10a reference) | 3,251 MiB | — | Fits only just |
| Extractor (Q4_K_M, n_ctx 4096, f16 KV, `-ngl 99`) | 3,185 MiB (device-level, includes the CUDA context) | — | ✅ all layers on GPU |

**Discovered problem:** process RAM peaks at **4.1–4.9 GB for V2** (fp32 `.bin` loaded then cast) and 3.3 GB for V1 fp32. Free system RAM was often only 1–4 GB because of other applications, so paging is likely during long runs.

## G2 Throughput and cost (PASS for minimum viable; decision needed for full)

Measured throughput:
- extraction **3.50 s per sentence** (6.92 sentences and 1.96 claims per response);
- V1 fp32 **11.4 pairs/s**;
- V2 bf16 **18.8 pairs/s**;
- V1 pairs per response 92.4; V2 pairs per response 72.4.

`scripts/estimate_workload.py` → `outputs/benchmarks/workload_estimate.json`:

| Configuration | Extraction | V1 fp32 | V2 bf16 | Total |
|---|---|---|---|---|
| Minimum viable, 6,700 responses | 45.1 h | 15.0 h | 7.2 h | **67.3 h** |
| Full, 17,790 responses | 119.7 h | 39.9 h | 19.1 h | **178.7 h** |

The default budget (GPU work ≤ 7 days locally) is met by the minimum viable configuration and **exceeded by about 0.4 days for the full one**. Per the gate: switch to the minimum viable configuration, or move bulk extraction to Colab. **This is your decision** (see the final recommendation).

## G3 Claim-extraction quality (BLOCKED, human input required)

- **Automatic part:** 0 `extraction_failed` and 0 `truncated` among 519 sentences after the grammar fix (≤ 2% required) ✅. There were 42 `no_claim` sentences (8.1%).
- **Human part (D1–D5 ≤ 50% of pilot sentences):** pending. Files are in `data/annotations/pilot_dev/`; procedure in [annotation_instructions.md](annotation_instructions.md).
- **Defect found and fixed during this gate:** grammar v1 forced run-on generation ([implementation_changes.md](implementation_changes.md) #14). Stale records are proven unloadable (`outputs/gates/cache_audit.json`: 17 v1 records present, 0 loaded).

## G4 Annotation reliability (BLOCKED)

No human labels exist yet. The Protocol 1H re-annotation file can be generated with `--repeat 0.2`, after a washout of at least 14 days (shortened for the pilot).

## G5 Statistical power (not executable in Stage 5)

The gate needs the error correlation ρ and dev AUROC from **fully trained** models on full-scale features. Smoke models on 30 responses would give meaningless ρ estimates. The code is in place (`docs/notes/stage3_power_simulation.py`), and the gate runs at the start of Stage 6.

## G6 Feature correctness (PASS)

| Check | Result |
|---|---|
| Unit and integration tests | **49 passed, 0 failed** (`outputs/logs/pytest_report.txt`) |
| Stage 4 worked examples (hypothetical fixtures) | Reproduced within ±0.001 |
| Independent re-derivation of r, sentence and claim levels, δ, D±, Δ from raw cached V1 probabilities | **max error 0.0** on 10 responses × 3 pilots (after giving the checker the same float64 inputs; the first run, with mixed float32 arithmetic, showed 1e-7) |
| Ranges per feature dictionary; dimensions 30/34/49/44/71 | ✅ |
| B-shuf changes only pairing-dependent features | ✅ (`d_e_max` changed in 27/30 responses; response-level terms unchanged) |
| Missing-value rules on a real response (one or all sentences without claims) | ✅ |
| Y_R = max Y_s on the full **dev split** | **2,268 / 2,268** (≥ 99.5% required); 0 segmentation-invariant failures; 68/1,877 spans cross a sentence boundary; 0 unmatched |
| [UNK] rate (V1) / truncated pairs | 0.0 / 0 |
| Platt slope a > 0 (smoke) | a = 1.27 ✅ |

## G7 Data and split integrity (PASS)

- Raw RAGTruth files match the pinned git blob SHA-1 (commit `c103204b`).
- Split manifest sha256 `fb52e967…66d2`; 0 sources or groups cross splits.
- 2 near-duplicate context pairs within train were merged into groups; **0 train–test near-duplicates**.
- Sizes: fit 1,760 sources / 10,560 responses; dev 378 / 2,268; cal 377 / 2,262 (prevalence 44.5 / 44.4 / 45.0%).
- Test: 2,700 rows. Labels absent from the processed file (tested). **Test label counts were deliberately not recomputed.**
- Pilots were drawn only from fit, dev and cal, which is asserted in code.

## G8 Cache reproducibility (PARTIAL)

| Part | Result | Threshold | Status |
|---|---|---|---|
| CPU: segmentation, chunking, features (recomputed) | Bit-identical, max diff 0.0 | Bit-identical | ✅ |
| Extractor: 60 sentences regenerated with a fresh server and empty cache | **60/60 identical raw output** | ≥ 99% | ✅ |
| V1 bf16, 100 pairs re-scored with a different batch composition | max \|Δp\| 0.043 | ≤ 1e-3 | ❌ |
| **V1 fp32**, same procedure | **5.8 × 10⁻⁶** | ≤ 1e-3 | ✅ |
| **V2 bf16**, same procedure | **0.0106** | ≤ 1e-3 | ❌ |

**Pre-defined fallback for G8:** document the nondeterminism and treat the released cache as the reference. Applied to V2 bf16. Alternatives for your decision: V2 in fp32 (fits only just, about 6 pairs/s), or deterministic scoring at batch size 1 (not yet measured).

## G9 Baseline fairness (PASS)

`outputs/gates/G9_fairness.json`:
- All MLP-s variants within +0.43% of 2,337 parameters; SET within −1.48% of 541; ×4 controls ≤ 9,361; Model D 16.
- Grid sizes 36 (MLP), 36 (SET), 13 (LR); seeds identical.
- Unweighted BCE.
- Smoke training confirmed the identical parameter counts in real runs.
- **Still to verify in Stage 6:** all runs cite one score-cache hash. Enforced at evaluation time.

## G10 Verifier reliability (PARTIAL)

| Part | Result | Status |
|---|---|---|
| (a) V1 bf16 vs fp32, 500 dev pairs | 98.4% within 0.02 (needs ≥ 99%); p99 0.026; max 0.060; **0 label flips** | ❌ → **pre-defined fallback: V1 runs in fp32.** fp32 fits locally (2.74 GiB) at 11.4 pairs/s. |
| (a) V2 bf16 vs fp32, 500 dev pairs (fp32 ran on GPU at batch 1) | 99.6% within 0.02; p99 0.018; flips 0.2% | ✅ bf16 approved for V2 |
| (b) V1 MNLI validation-matched, 500 pairs | Accuracy **0.920** vs card 0.912 (±0.03); confirms the E/N/X label mapping | ✅ |
| (b) V2 LLM-AggreFact sanity | `GatedRepoError 401`: needs your Hugging Face account, licence acceptance and token | ⛔ BLOCKED |
| (c) V2 shared 256-token chunks vs official-style 500-word chunks, 202 sentences | Pearson 0.80, Spearman 0.87, label agreement 88.6%, mean \|Δ\| 0.116 | Descriptive (no threshold) |

**Why the V1 fallback matters:** bf16 vs fp32 moves the log-odds disagreement features (DRC_x, d_e_*, DRC_e, DRS_*) by up to 0.49, although probability features move by a median of only 0.0002. The bf16 noise would distort exactly the features this research studies.

## G11 Computational cost (recorded)

See [hardware_benchmark_results.md](hardware_benchmark_results.md).
