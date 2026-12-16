# Pretrained Model Selection

**Stage 3 deliverable, 2026-12-16.** Every specification was checked against the official model card, `config.json`, the Hugging Face API file listing, the official GitHub repository or the paper. **No weights were downloaded.** The full evidence is in:
- [notes/stage3_verifier_models.md](notes/stage3_verifier_models.md)
- [notes/stage3_claim_splitter_tools.md](notes/stage3_claim_splitter_tools.md)

**Memory figures:**
- "Weights" means parameters × bytes per parameter, or the published file size. These are **theoretical**, not measured.
- Real VRAM use, including activations, KV cache and the CUDA context, is **measured in the Stage 5 pilot**.

**Hardware.** `nvidia-smi` on the user's machine reports `NVIDIA GeForce RTX 2050, compute capability 8.6, 4096 MiB`. Compute capability 8.6 is Ampere, so bf16 is supported in hardware. `torch.cuda.is_bf16_supported()` has **not yet been run**, because PyTorch is not installed. That check is the first Stage 5 task.

## 1. Roles and recommendations

| Role | Primary | Lightweight fallback | Notes |
|---|---|---|---|
| **3-way NLI** (R/S/C verification with E/N/X; faithfulness φ; coverage κ) | **V1 = `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | See §2 |
| **Grounded factuality checker** (2-way; replication backbone) | **V2 = `lytang/MiniCheck-Flan-T5-Large`** | `yaxili96/FactCG-DeBERTa-v3-Large` (optional alternative; same backbone as V1) | V2 was chosen for **architectural diversity** from V1 |
| **Atomic claim extraction** | **`Qwen/Qwen3-4B-Instruct-2507`** as a Q4_K_M GGUF (community build), greedy decoding, cached | `HuggingFaceTB/SmolLM3-3B`, thinking off (official `ggml-org` GGUF) | A Colab comparator is in §4 |
| **Sentence-to-claim entailment (φ)** | V1 | Fallback NLI | Premise = previous sentence + sentence; hypothesis = claim |
| **Claim coverage (κ)** | V1 | Fallback NLI | Premise = concatenated claims; hypothesis = sentence |
| **Evidence selection** | **Not a separate model:** the context is split into overlapping chunks and the maximum score over all chunks is used (contexts are short: train mean about 380 words, max 1,749) | BM25 (`rank-bm25`) top-k, only if chunk counts become a bottleneck | Dense retrieval (`BAAI/bge-small-en-v1.5`) is optional and not needed |
| **Sentence segmentation** | spaCy 3.8.x `en_core_web_sm` 3.8.0, pinned | NLTK 3.10.x `punkt_tab` | Plus pinned newline and list rules for Data2txt |
| **Long-context verifier** (optional, O-C2) | `tasksource/ModernBERT-large-nli` (Apache-2.0; 2,048 positions in its config) | — | Weaker on ANLI; trained on doc-nli (news); used only for ablation |

## 2. Verifier details (verified)

| Model | License | Params | Max input | Labels (`id2label`) | Training data (from card/paper) | Overlap risk with our evaluation data | Weights (bf16/fp16, theoretical) |
|---|---|---|---|---|---|---|---|
| **V1** DeBERTa-v3-large-mnli-fever-anli-ling-wanli | MIT | 435,064,835 | 512 | {0: entailment, 1: neutral, 2: contradiction} | MNLI, FEVER-NLI, ANLI, LingNLI, WANLI (885,242 pairs) | **None found** with RAGTruth, LLM-AggreFact, FaithBench, TofuEval or ANAH | about 0.87 GB |
| **V2** MiniCheck-Flan-T5-Large | MIT | about 783M | Chunked (official code) | 2-way (supported probability) | ANLI subset + MiniCheck synthetic data | **None with RAGTruth.** Its synthetic data is built from news documents, which may be close to the LLM-AggreFact news subsets, so those subsets are flagged for V2 | about 1.57 GB. **bf16 or fp32 only; fp16 overflows in T5** |
| FactCG-DeBERTa-v3-Large (alternative) | MIT | 435,063,810 | 550-token chunks (official) | 2-way | ANLI subset, MiniCheck synthetic data, GPT-4o synthetic multi-hop data (HotpotQA, MuSiQue) | None with RAGTruth, but its paper analysed RAGTruth validation data, and its "dynamic threshold" was tuned on LLM-AggreFact validation sets, which include RAGTruth. **Use a fixed threshold or our own calibration only.** | about 0.87 GB |
| Fallback DeBERTa-v3-base-mnli-fever-anli | MIT | 184,424,451 | 512 | Same order as V1 | MNLI, FEVER-NLI, ANLI | None found | about 0.37 GB |

Official LLM-AggreFact leaderboard figures (average / RAGTruth-subset balanced accuracy), as reported by the leaderboard and **not reproduced by us**:

| Model | Average | RAGTruth subset |
|---|---|---|
| FactCG-DeBERTa-L | 75.6 | 82.3 |
| MiniCheck-FT5 | 75.0 | 78.0 |
| AlignScore | 70.5 | 71.7 |

**Why V1 + V2.**
- V1 is the strongest *3-way* NLI model whose training data is free of the evaluation corpora. It is needed for the contradiction channel and for φ and κ.
- V2 is a strong *grounded* checker with a **different architecture** (T5 vs DeBERTa). It gives a meaningful cross-backbone replication.
- FactCG shares V1's backbone, so it would test model *data*, not *architecture*. It is kept as an optional third backbone.

**Excluded as backbones:**
- **LettuceDetect:** trained on RAGTruth train. Reported only as a *supervised reference system*.
- **HHEM-2.1-open:** training data undisclosed, and its card reports RAGTruth results. Secondary comparison only.
- **Bespoke-MiniCheck-7B:** CC BY-NC 4.0 per the card text, and too large for 4 GB.
- **Granite Guardian:** hallucination training data undisclosed.
- **`tasksource/deberta-base-long-nli`:** its training includes WiCE, which is part of LLM-AggreFact.

**Mapping rule.** Labels are always mapped through each model's `id2label`, never by index position, because the order differs across families (e.g., `cross-encoder/*` uses {0: contradiction, 1: entailment, 2: neutral}).

## 3. Claim-splitter details (verified)

| Model | License | Params | Format and size | Context | Published decomposition evidence |
|---|---|---|---|---|---|
| **Qwen3-4B-Instruct-2507** (primary) | Apache-2.0 | 4,022,468,096 | Q4_K_M GGUF, 2.497 GB (community build; **no official GGUF for the 2507 release**) | 262,144 native | CoRefact (arXiv 2612.15725, **preprint**, 9 Dec 2026): best of the 1.7–4B models. F1 0.409 with the VeriScore prompt and 0.472 with the CoRefact method. Whether CoRefact used the exact 2507 checkpoint is **unverified**. |
| **SmolLM3-3B** (fallback) | Apache-2.0 | about 3B | Q4_K_M, 1.915 GB (official `ggml-org`) | — | CoRefact F1 0.263 / 0.333 |
| Qwen3-1.7B (minimum) | Apache-2.0 | 1.7B | Q8_0 official, 1.834 GB | — | CoRefact F1 0.173 / 0.258. The card warns against greedy decoding in thinking mode, so **non-thinking mode is required** |
| Propositionizer (`chentong00/propositionizer-wiki-flan-t5-large`) | Apache-2.0 | 783,150,080 | about 1.57 GB bf16 | 512 | Dense X (EMNLP 2024): low error rates **on Wikipedia passages**. It decomposes whole passages and cannot target one sentence, so it is an **ablation baseline only** |

**Estimated VRAM for the primary splitter (theoretical).**
- About 2.50 GB of weights, plus about 0.3–0.6 GB of KV cache at a 4k context (q8_0 or fp16 KV), plus the CUDA context.
- This is **tight but plausible** on 4 GB. It is measured in the pilot. If it does not fit, use SmolLM3-3B.

**Prompt.** Use the VeriScore format: the target sentence is marked `<SOS>…<EOS>` inside the full response, which gives sentence-level claims with coreference context. Qwen3-4B with this prompt was the strongest small single-pass configuration in CoRefact. The prompt text is pinned and versioned (see [reproducibility_plan.md](reproducibility_plan.md)).

**Decoding.**
- Greedy (temperature 0) with a repetition guard (`repeat_penalty` 1.05; max 256 new tokens per sentence). This deviates from the card's recommended temperature of 0.7 and is chosen for reproducibility. The deviation is recorded.
- JSON-list output, validated by a parser. A sentence whose output is malformed is retried once with a stricter instruction. If it fails again, it is marked `k_i = 0` and counted.

**Determinism caveat.** Neither llama.cpp nor vLLM guarantees bit-identical outputs across batch sizes or hardware. **The claims are therefore generated once, cached and released with hashes.** Reproducibility rests on the released cache, not on regeneration. Settings: llama.cpp with `cache_prompt` off and a single slot.

**Quality risk (important).** CoRefact's best small-model F1 is below 0.5, so decomposition errors will be **common**. This does not invalidate the study, since decomposition errors are what the reliability features and the diagnostics study. It does make three things **mandatory**: the oracle decomposition analysis (E12), the decomposer-sensitivity check (E13), and honest reporting.

**Excluded on licence or evidence:**
- Qwen2.5-3B-Instruct (Qwen Research licence, non-commercial).
- Llama-3.2-3B (gated community licence; weak decomposition scores).
- Gemma 3 and 3n (Gemma terms; gated).
- The VeriScore extractor (`SYX/*`; no licence).
- The Enoki encoder (no licence; outputs triples).
- The FENICE extractor (CC BY-NC-SA; summaries only).

## 4. Colab comparator (decomposer sensitivity, E13)

- **`principled-intelligence/claim-extractor-4B-q-2605`.** Apache-2.0, a fine-tune of Qwen3.5-4B for atomic, decontextualized claims, about 9.3 GB in bf16, so it fits a 16 GB T4. **It has no published quality numbers.**
- **`openai/gpt-oss-20b`** (Apache-2.0; MXFP4 GGUF, 12.1 GB). Mixed evidence in CoRefact. Whether it runs on a T4 is **unverified**, so it is a stretch option.

The comparator runs only on a 2,000-response train subset plus the test split.

## 5. Supporting libraries (verified versions; pinned in Stage 5)

| Library | Version | Licence |
|---|---|---|
| spaCy | 3.8.x, with `en_core_web_sm` 3.8.0 | MIT |
| NLTK | 3.10.x (`punkt_tab`; the old pickled `punkt` is refused, CVE-2024-39705) | Apache-2.0 |
| rank-bm25 | 0.2.2 | Apache-2.0 |
| `BAAI/bge-small-en-v1.5` (optional) | — | MIT; 33.4M parameters; 512 tokens |
| llama.cpp / llama-cpp-python | — | MIT |
| scikit-learn | — | BSD |
| PyTorch | — | BSD-style |
| Transformers | — | Apache-2.0 |

## 6. Configurations

| | Primary configuration | Lightweight fallback configuration |
|---|---|---|
| Verifier(s) | V1 DeBERTa-v3-large NLI (bf16) + V2 MiniCheck-Flan-T5-L (bf16) | DeBERTa-v3-base NLI (fp16/bf16) only |
| Claim splitter | Qwen3-4B-Instruct-2507 Q4_K_M (local for small subsets; Colab T4 for bulk) | SmolLM3-3B Q4_K_M, or Qwen3-1.7B Q8_0 |
| Peak GPU use (theoretical) | Each model loaded **separately** (sequential passes): about 0.9 GB (V1), about 1.6 GB (V2), about 3.1 GB (splitter), each plus activations | Under 2.5 GB |
| Expected quality | Higher (strongest available verifiers) | Lower; acceptable for the minimum viable study |
