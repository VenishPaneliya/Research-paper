# Computational Budget

**Stage 3 deliverable.** Each figure carries a provenance tag:
- **[measured-data]**: computed from the RAGTruth **train** files by [notes/stage3_ragtruth_train_stats.py](notes/stage3_ragtruth_train_stats.py). These are descriptive statistics only.
- **[verified-spec]**: taken from a model card or file listing ([pretrained_model_selection.md](pretrained_model_selection.md)).
- **[assumption]**: a planning estimate. **No throughput, latency or memory value has been measured on the GPU yet.** All of these are measured in a Stage 5 pilot that benchmarks 1,000 pairs and 200 decompositions.

## 1. Workload drivers

| Quantity | Value | Tag |
|---|---|---|
| Responses (train / test) | 15,090 / 2,700 | [measured-data] / [verified, Stage 2] |
| Sentences per response (train, naive splitter) | Mean 8.2, median 7, p90 14 | [measured-data] |
| Total train sentences (naive splitter) | 123,184 | [measured-data] |
| Test sentences | about 22k (train mean × 2,700) | [assumption] |
| Context length, train sources (words) | Mean 380, median 319, p90 681, max 1,749. Summary task: mean 557, p90 998 | [measured-data] |
| Response length (words) | Mean 131, p90 212, max 632 | [measured-data] |
| Claims per sentence | 2.5 | **[assumption]**, measured in the pilot |
| Tokens per word | about 1.3 | [assumption] |
| Context chunks per hypothesis (k) | About 2 on average (about 3 for Summary), with 350-token chunks at stride 300 | [assumption, derived from the length data] |

## 2. Verifier calls (full data: train + test = 17,790 responses)

| Call type | Pairs (approx.) | Input length |
|---|---|---|
| Response level (R × k) | about 36k | Long (about 512 tokens) |
| Sentence level (S × k) | about 290k | Long |
| Claim level (C × k) | about 726k | Long |
| Faithfulness φ (claim vs sentence) | about 363k | Short (under 128 tokens) |
| Coverage κ (claims vs sentence) | about 145k | Short |
| **V1 total** | **about 1.56M** (about 1.05M long + about 0.5M short) | |
| **V2 total** (R, S, C only) | **about 1.05M long** | |

**Time scenarios. These are assumptions, not measurements.**

| Model | Assumed throughput on RTX 2050 (bf16, batch 8–16) | Time for full data |
|---|---|---|
| V1 DeBERTa-v3-large | 15–40 long pairs/s; 4× faster on short pairs | about 8–22 h |
| V2 MiniCheck-Flan-T5-L | 8–25 long pairs/s | about 12–36 h |
| Fallback DeBERTa-v3-base | about 2.5× V1 | about 3–9 h |

## 3. Claim extraction (the dominant cost)

| Setting | Calls | Assumptions | Time |
|---|---|---|---|
| Local RTX 2050, Qwen3-4B Q4_K_M (llama.cpp, one sentence per call) | about 145k (all data) | Prompt about 700 tokens at 300–800 tokens/s prefill; about 50 output tokens at 15–35 tokens/s; so about 2.4–5.6 s per call | **about 100–225 h. Not practical for all data.** |
| Colab T4, Qwen3-4B official weights in fp16 (the T4 lacks bf16), vLLM batched | about 145k | Aggregate 500–2,000 output tokens/s; prefill 5–20k tokens/s | about 3–10 h (several sessions) |
| Local, MVP subset (§5) | about 55k | As in the first row | about 37–86 h of background running |

**Consistency rule (from the reviewer simulation).** **All claims used in one experiment must come from one decomposer implementation**: one checkpoint, one quantization, one runtime and one prompt version. Mixing local GGUF Q4 outputs with Colab fp16 outputs would break the isolation principle. Therefore:
- the **recommended** configuration decomposes *everything* on Colab with the official safetensors;
- the **minimum viable** configuration decomposes *everything* locally with the pinned GGUF.

## 4. Memory (theoretical)

| Component | Weights | Expected peak VRAM (to be measured) |
|---|---|---|
| V1 bf16 | about 0.87 GB | About 1.5–2.5 GB at batch 8 × 512 |
| V2 bf16 (not fp16) | about 1.57 GB | About 2.5–3.5 GB at a small batch |
| Qwen3-4B Q4_K_M + 4k KV | about 2.5 + 0.3–0.6 GB | About 3.1–3.5 GB. **Tight**; fall back to SmolLM3-3B (about 1.9 GB) |
| Fusion training | under 10k parameters | CPU; under 1 GB RAM |

Models are loaded **one at a time** (sequential passes), and the cache is written between passes.

## 5. Three computational configurations

| | **1. Minimum viable** | **2. Recommended full** | **3. Optional extended** |
|---|---|---|---|
| Data | Train subset: fit 2,800 / dev 600 / cal 600 responses (sampled by source) + full test 2,700. **About 6,700 responses, about 55k sentences** | All 15,090 train + 2,700 test | + FaithBench, LLM-AggreFact non-overlapping subsets, ANAH, TofuEval, RAGTruth++ |
| Verifiers | V1 only (fallback: DeBERTa-v3-base) | V1 + V2 | + FactCG, + ModernBERT long-context |
| Decomposer | Local Qwen3-4B Q4 (or SmolLM3-3B), everything local | Colab Qwen3-4B official fp16, everything on Colab | + a Colab comparator on a 2k subset + test |
| Experiments | E0–E8, E11, E12, E14, E16 (implicit_true); V1 only | All essential experiments, E0–E14 and E16 | + E15, E17, optional E9 sets, decomposer sensitivity |
| GPU time (assumption) | About 6–10 h verification + about 37–86 h local decomposition | About 20–60 h verification (local) + about 3–10 h Colab | + about 10–30 h |
| Storage (assumption) | About 8 GB (models) + under 1 GB (data and caches) | About 12 GB + about 2 GB | About 25 GB |
| Annotation | Protocol 1H: about 58–97 h | 1H or 2H | Same |
| Weakness | Smaller training set; single backbone, so no replication | — | — |

## 6. Storage details (assumption)

- **Models:** V1 0.87 GB; V2 1.57 GB; splitter GGUF 2.5 GB; fallbacks 2–3 GB; spaCy model under 50 MB.
- **Data:** RAGTruth about 37 MB (raw jsonl, [verified Stage 2]).
- **Caches:**
  - claims about 60–100 MB (JSONL);
  - verifier scores about 150–300 MB (Parquet: ids plus 3 floats per pair per model);
  - features under 50 MB.
- **Environments:** about 5–8 GB (PyTorch with CUDA).

## 7. Bottlenecks and mitigations

1. **Claim extraction:**
   - Use Colab with batching, or the MVP subset locally.
   - Decompose one sentence per call so claims stay aligned to their sentence.
   - Prefix (prompt) caching is **not** used locally, because it can make outputs non-deterministic.
2. **V2 (T5-large) inference:** bf16 with small batches. Run on Colab if local throughput is under about 8 pairs/s.
3. **Long inputs at response level:** handled by chunking and truncation flags. No long-context model is required.
4. **Colab availability** (free GPU time is not guaranteed): checkpointed, resumable jobs that write the cache in shards.

## 8. Fusion and calibration cost

The learned models have under 10k parameters, on about 10k training responses. Each training run takes seconds to minutes on CPU [assumption]. The search for E5 (6 feature sets × 4 learners × 30 configurations × 10 seeds, about 7,200 small fits) is feasible on CPU in hours [assumption].
