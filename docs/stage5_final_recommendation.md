# Stage 5 Final Recommendation

**Decision: CONDITIONAL GO for Stage 6.** The implementation is complete, tested and shown feasible on your hardware. Large-scale processing must **not** start until the blockers in §2 are cleared. **No redesign is needed.**

## 1. Justification

| Evidence | Result |
|---|---|
| Implementation | Complete for the approved architecture. 49/49 tests pass. Features match the Stage 4 equations exactly: worked examples, plus an independent re-derivation on real data with error 0.0. |
| Feasibility, measured | Every model fits the GPU when run alone: V1 fp32 3.2 GiB reserved; V2 bf16 2.1 GiB; extractor 3.1 GiB. End to end, about 36 s per response. |
| Workload (extrapolated from measurements) | Minimum viable about 67 GPU-hours; full about 179 h |
| Reproducibility | CPU stages bit-identical; extraction 60/60 identical; V1 fp32 reproducible (5.8e-6) |
| Integrity | Test labels sealed and the test lock verified. No stale (grammar-v1) claim can be loaded. All thresholds kept as pre-registered. |
| Gate failures | Each was handled by its **pre-defined** fallback (V1 → fp32) or documented as the fallback requires (V2 bf16 nondeterminism) |

## 2. Remaining blockers (must be cleared before large-scale processing)

| # | Blocker | Type | Owner |
|---|---|---|---|
| B1 | **G3 (human part):** decomposition error rate on the 54-sentence dev pilot | Human annotation | **You** |
| B2 | **G4:** annotation reliability (Protocol 1H: intra-annotator re-annotation after a washout) | Human annotation | **You** |
| B3 | **Configuration and time budget (G2):** minimum viable (about 2.8 GPU-days) or full (about 7.4 GPU-days) | Decision | **You** |
| B4 | **V2 precision (G8):** keep bf16 (documented nondeterminism; default) or use fp32 or batch-size-1 scoring (slower) | Decision | **You** |
| B5 | **G10c:** promote the MiniCheck native-chunking ablation (E13-native) to *essential* | Decision | **You** |
| B6 | **G10b, V2 sanity check:** needs access to the gated LLM-AggreFact dataset (optional; it does not block extraction) | Account action | **You (optional)** |
| B7 | **G5 power check:** runs at the start of Stage 6 on dev, by design | Stage 6 | Me |

## 3. My recommendations on the decisions

- **B3:** start with the **minimum viable configuration, run locally** (one runtime, zero cost, measured reproducibility). Extend to the full configuration afterwards if the dev results justify it. The caches make the extension incremental, with no rework.
- **B4:** **keep V2 in bf16**, under the pre-defined fallback. G10a agreement passed, and V2 is the replication backbone, not the primary one. Report the nondeterminism.
- **B5:** **yes**. The chunking sensitivity is large enough that a reviewer would ask about it.
- **Optional speed-up:** test llama.cpp prompt caching under a new runtime configuration, with a fresh G8-extractor check. It could cut extraction time substantially (an assumption, not measured), and only with your approval.

## 4. Decisions I made without your explicit guidance

1. Storage and environment outside OneDrive (`C:\Users\MSI\hmg_store`, `C:\Users\MSI\.venvs\hmg`).
2. The llama.cpp **binary** (b13346) instead of `llama-cpp-python` (no Windows CUDA wheel).
3. Grammar v2 (a bug fix) and exact-key claim lookup.
4. Applying the **pre-defined** G10a fallback: **V1 in fp32**, now the configured default.
5. The fp32 MiniCheck reference ran on the GPU at batch size 1 instead of the CPU (low free RAM). The precision compared is unchanged.
6. Added `openpyxl` for the annotation workbook.
7. Pilot sizes: 30 dev, 30 fit and 15 cal responses, `quality = good`, at most one response per source.
8. Stopping a stalled-looking download, which in fact turned out to be progressing. This was my error, and it cost one re-download.

## 5. What Stage 6 will do (after your approval)

1. Clear blockers B1–B5.
2. Run claim extraction for the chosen configuration, locally, in resumable batches.
3. Run V1 fp32 and V2 bf16 scoring.
4. Build the features.
5. Run the dev-only experiments: E1–E8 on dev.
6. Run the G5 power check.
7. Freeze `PREREGISTRATION.md`.
8. Score the test set once.

**I will stop again before step 2.**
