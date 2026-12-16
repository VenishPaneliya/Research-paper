# Computational Complexity and Hardware Feasibility

**Stage 4 deliverable. Every number is THEORETICAL.** Each carries one of these tags:
- **[data]**: a descriptive statistic of RAGTruth train;
- **[spec]**: a verified model card, config or file size;
- **[assume]**: an assumption.

**No GPU measurement has been made. The pipeline is not hardware-verified until the Stage 5 gates pass.**

Hardware: RTX 2050, 4,096 MiB, compute capability 8.6 [spec, from `nvidia-smi`].

## 1. Notation and workload

| Symbol | Meaning | Value |
|---|---|---|
| $N$ | Responses | 17,790 (15,090 train + 2,700 test) [data] |
| $\bar n$ | Sentences per response | 8.2 [data, naive splitter] |
| $\bar k$ | Claims per sentence | 2.5 [assume] |
| $\bar K$ | Chunks per context | About 2.5 at $T_c$ = 256 [assume, from word counts × 1.3 tokens per word] |
| $\bar m_R$ | Windows per response | About 1.1 [assume; response p90 = 212 words] |

**Call counts (full data).** Let $S=N\bar n\approx145$k and $A=S\bar k\approx363$k.

| Component | Complexity | Calls (approx.) |
|---|---|---|
| Claim extraction | $O(S)$ LLM generations | about 145k |
| Chunking / evidence selection | $O(N\cdot|\tilde C|)$ on CPU; exhaustive, so no retrieval | — |
| Response verification | $O(N\bar m_R\bar K)$ | about 49k (V1) + 49k (V2) |
| Sentence verification | $O(S\bar K)$ | about 363k + 363k |
| Claim verification | $O(A\bar K)$ | about 908k + 908k |
| Faithfulness φ | $O(A)$ | about 363k (V1, short) |
| Coverage κ | $O(S)$ | about 145k (V1, short) |
| Lexical, numeric and qualifier features | $O(S\cdot\text{len})$ on CPU, spaCy | — |
| **Total** | | **about 1.83M V1 calls + about 1.32M V2 calls** |

The cost of one encoder forward pass with sequence length $L$ is $O(\text{layers}\cdot(L^2d+Ld^2))$. With $L\le512$ and $d=1024$, the $Ld^2$ term dominates.

## 2. Memory analysis (including overheads)

| Component | Weights | Activations / KV | Framework overhead | Peak estimate | Fits 4 GB? |
|---|---|---|---|---|---|
| **V1** DeBERTa-v3-large, bf16, batch 16 × 512 | 0.87 GB [spec] | Per layer transient: attention $B\cdot h\cdot L^2\cdot2$ B = 16·16·512²·2 ≈ 134 MB. DeBERTa's disentangled attention adds c2p/p2c terms of similar size, so about 0.3–0.4 GB transient. Hidden states 16·512·1024·2 ≈ 17 MB per tensor. | CUDA context + PyTorch allocator about 0.4–0.6 GB [assume] | **About 1.6–2.0 GB** | Likely yes |
| **V2** MiniCheck-Flan-T5-L, **bf16**, batch 8 × 512 | about 1.57 GB (fp32 file 3.13 GB [spec] ÷ 2) | Encoder 24 layers, attention 8·16·512²·2 ≈ 67 MB transient; one decoder step is small | About 0.4–0.6 GB | **About 2.2–2.6 GB** | Likely yes, **if** bf16 passes G10 |
| V2 in **fp32** | 3.13 GB [spec] | About 0.2 GB | About 0.5 GB | **About 3.8+ GB** | **No** (Colab T4) |
| **Extractor** Qwen3-4B Q4_K_M, $n_{ctx}$ = 4096 | 2.50 GB [spec] | KV cache: 36 layers × 8 KV heads × 128 dims × 2 (K, V) × 2 B ≈ 147 KB per token, so 0.60 GB at 4096 tokens (fp16) or about 0.30 GB (q8_0) [assume, from config-derived figures in the notes] | Compute buffers about 0.3–0.5 GB, CUDA context about 0.3 GB [assume] | **About 3.4–3.9 GB (fp16 KV)**, about 3.1–3.6 GB (q8_0 KV) | **Marginal.** Use q8_0 KV and $n_{ctx}$ = 2048 (prompts about 1.5k tokens with demos) or partial offload. |
| Extractor fallback SmolLM3-3B Q4_K_M | 1.92 GB [spec] | KV is about half of Qwen's [notes] | About 0.6 GB | About 2.6–3.0 GB | Likely yes |
| Fusion training (all models) | under 10k parameters | Batch 256 × 71 floats | — | Under 100 MB RAM, CPU | Yes (CPU) |
| Calibration | 2–3 parameters | — | — | Negligible, CPU | Yes |

**Notes:**
- The **display** may also use the dGPU and consume VRAM. Gate G1 measures the free memory first.
- Only **one model is loaded at a time**. Scores are cached between passes.

## 3. Time scenarios [assume]

| Stage | Throughput assumption (RTX 2050) | Full data | Minimum viable data (about 6.7k responses, about 55k sentences) |
|---|---|---|---|
| Claim extraction (local Q4) | About 2.4–5.6 s per call | About 100–225 h | About 37–86 h |
| Claim extraction (Colab T4, batched) | — | About 3–10 h | About 1–4 h |
| V1 (long pairs) | 15–40 pairs/s | About 9–24 h | About 3–9 h |
| V1 (short φ and κ pairs) | 60–160 pairs/s | About 1–2.5 h | About 0.4–1 h |
| V2 bf16 (long pairs) | 8–25 pairs/s | About 15–46 h | About 6–17 h |
| spaCy features | CPU | About 0.5–2 h | Under 1 h |
| Fusion: E5 grid (8 feature sets × 2 pooled learners × 36 configs × 3 seeds, plus 10-seed finals), plus SET (4 × 36 × 3) | CPU, seconds per fit | About 2–8 h on CPU | Less |
| Calibration and evaluation (10k bootstrap × about 40 methods) | CPU, vectorized | About 1–3 h | Less |

## 4. CPU vs GPU vs Colab

| Component | Where |
|---|---|
| Linearization, segmentation, chunking, lexical features, feature building, fusion training, calibration, evaluation, bootstrap | **CPU** |
| V1 inference | **Local GPU** (bf16) |
| V2 inference | Local GPU in bf16 if G10 passes; otherwise **Colab** in fp32 |
| Claim extraction | Local for the minimum viable configuration; **Colab** for the recommended full configuration (one implementation for all data) |

## 5. End-to-end inference for one new example [assume]

About 8 sentences, about 20 claims and 2.5 chunks per example:
- **Extraction:** about 8 local calls, so about 20–45 s. This is the dominant cost.
- **V1:** about (1.1 + 8 + 20) × 2.5 ≈ 73 long pairs plus about 28 short pairs, so about 2–5 s.
- **Fusion and calibration:** about 1 ms.

The total is **about 25–50 s per response locally, dominated by claim extraction.** This cost is the motivation for the optional selective-decomposition experiment (H5).

## 6. Exact trainable parameters

These come from [fusion_model_architecture.md](fusion_model_architecture.md), computed by [notes/stage4_param_counts.py](notes/stage4_param_counts.py).

| Model | Parameters |
|---|---|
| C (MLP-s) | **2,337** |
| C (LR) | 72 |
| SET-C | **541** |
| Model D | 16 |
| Largest control (MLP-s×4) | 9,361 |
| **Frozen** | V1 435,064,835; V2 about 783M; extractor 4,022,468,096 [spec] |
