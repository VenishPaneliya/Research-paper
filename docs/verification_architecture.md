# Frozen Verification Architecture

**Stage 4 deliverable.** The checkpoint facts are verified in [notes/stage4_checkpoint_and_io_verification.md](notes/stage4_checkpoint_and_io_verification.md) and [notes/stage3_verifier_models.md](notes/stage3_verifier_models.md). **No weights have been downloaded and no inference has been run.**

## 1. Pinned backbones

| | V1 (primary, 3-way NLI) | V2 (replication, grounded checker) |
|---|---|---|
| Checkpoint | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | `lytang/MiniCheck-Flan-T5-Large` |
| Revision | `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` | `96eafd01cee2d16cf81aaa2fb226b14f422a37b3` |
| Weights file | `model.safetensors`, 870,182,606 B | `pytorch_model.bin`, 3,132,786,242 B (fp32; no safetensors) |
| Licence | MIT | MIT (model); MiniCheck code Apache-2.0 @ `b58b9fa6…` |
| Parameters | 435,064,835 | about 783M |
| Labels | `id2label` = {0: entailment, 1: neutral, 2: contradiction} | 2-way support |
| Max positions | 512 | `n_positions` 512 in config; the official code runs `max_model_len=2048` (T5 has relative positions) |
| Official precision | — (F16 weights stored) | **fp32** (the official flan-t5 path sets no dtype) |
| Fallback | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` @ `6f5cf0a2…` (184M). **Pass `max_length=512` explicitly**, because its `model_max_length` is an unset placeholder. | `yaxili96/FactCG-DeBERTa-v3-Large` (optional third backbone) |

## 2. Adapters (verifier-specific; probability distributions are **not** assumed equivalent)

### V1 adapter: `NLIAdapter`

- **Input:** `tokenizer(premise, hypothesis, truncation="only_first", max_length=512)`. This gives `[CLS] premise [SEP] hypothesis [SEP]`, the order shown on the model card.
- Truncation of the premise should never happen, because $T_c+T_h\le 499$. If it does, it is logged as a pipeline bug (gate G6).
- **Output:** `softmax(logits)` mapped **by `id2label` name** to $(P_E,P_N,P_X)$. A load-time assertion checks the label names.
- **Interpretation:**
  - E = the context entails the hypothesis (supported).
  - X = the context contradicts it.
  - N = insufficient evidence.
  - **Non-entailment is never collapsed into contradiction.** N and X stay separate channels.
- **Tokenizer:** the repo's `tokenizer.json` (fast). The fast DeBERTa-v3 tokenizer lacks SentencePiece **byte fallback**, so rare characters become `[UNK]`. The rate of `[UNK]` tokens is logged. Gate G6 requires it to be ≤ 0.1% of tokens; otherwise switch to the slow tokenizer (`use_fast=False`, which needs `sentencepiece` and `protobuf`), with the switch documented.
- **Precision:** bf16 autocast on the RTX 2050 (compute capability 8.6), if `torch.cuda.is_bf16_supported()`. Gate G10 checks agreement with fp32 on 500 pairs.

### V2 adapter: `MiniCheckAdapter` (re-implements the official inference exactly)

- **Input string:** `"predict: " + chunk + "</s>" + hypothesis`. This is the official `'predict: ' + tokenizer.eos_token.join([doc, claim])`. It is **not** a premise/hypothesis pair.
- **Score:**
  1. One decoder step with `decoder_input_ids=[[0]]`.
  2. $P_{\text{sup}}=\mathrm{softmax}(\text{logits}[:, [3, 209]])[:,1]$. Token 3 means "no support" and 209 means "support", following the official code comment.
- **Chunks:** **our shared chunks** (§3 of [evidence_processing_architecture.md](evidence_processing_architecture.md)), **not** MiniCheck's default (500 whitespace words, NLTK, no overlap). This keeps evidence identical across verifiers. **Ablation E13-native:** V2 with its official chunking, to show that the change does not handicap it.
- **Multi-sentence hypotheses:** the official docstring asks users to split multi-sentence claims. Response windows are multi-sentence, which is a deliberate use outside the documented regime. This is recorded as a limitation, and E13 compares V2's response-level scores with the minimum of its sentence-level scores.
- **Precision:**
  - Official is fp32. fp32 weights are about 3.13 GB, which, **with activations and the CUDA context, is not expected to fit in 4 GB**.
  - Plan: **bf16 locally only if gate G10 passes.** The pass condition is agreement with fp32 on 500 dev pairs, with fp32 run on Colab or CPU: absolute probability difference ≤ 0.02 for at least 99% of pairs, and label flips at 0.5 for at most 1%.
  - Otherwise run V2 in **fp32 on Colab** (T4, 16 GB).
  - **fp16 is never used**, because T5 overflows in fp16.
- **No contradiction channel:** for V2 the features use only $e$ and $u$ ([tensor_and_feature_specification.md](tensor_and_feature_specification.md) §6).

## 3. Pair types processed

| Pair type | Premise | Hypothesis | V1 | V2 | Used for |
|---|---|---|---|---|---|
| Context–response | Chunk $c_k$ | Window $W_w$ | ✓ | ✓ | $\mathbf r$ (Eq. 9) |
| Context–sentence | $c_k$ | $s_i$ | ✓ | ✓ | $\mathbf p_i$ |
| Context–claim | $c_k$ | $a_{ij}$ | ✓ | ✓ | $\mathbf q_{ij}$ |
| Sentence–claim (faithfulness) | $P_i$ | $a_{ij}$ | ✓ | — | $\phi,\phi^x$ (Eq. 12) |
| Claims–sentence (coverage) | Concatenated $A_i$ | $s_i$ | ✓ | — | $\kappa,\kappa^x$ (Eq. 13) |

Decomposition quality always uses **V1**, including in the V2 runs. This is a shared component and is disclosed.

## 4. Batching, precision and caching

| Setting | V1 | V2 |
|---|---|---|
| Batch construction | Sort pairs by total token length; bucket; fixed batch size | Same |
| Batch size (long pairs ≤ 512 tokens) | 16 (start; reduced if out of memory) | 8 (bf16) |
| Batch size (short pairs ≤ 128 tokens) | 64 | — |
| Inference | `torch.inference_mode()`, `model.eval()` | Same |
| Output stored | Full $(P_E,P_N,P_X)$ per (pair, chunk) as float32 | $P_{\text{sup}}$ per (pair, chunk) |

**Determinism note.** GPU inference in bf16 is not guaranteed bit-identical across hardware. The released cache is the reference. Gate G8 re-runs 1% of pairs and requires a maximum absolute difference of at most 1e-3 on the same machine.

**Cache files** (`cache/scores_{v1|v2}/v{N}/`):
- `pairs.parquet`: `pair_id, pair_type, response_id, sent_idx, claim_idx, window_idx, chunk_idx, premise_sha256, hypothesis_sha256`.
- `probs.parquet`: `pair_id, pE, pN, pX` (V1) or `pair_id, psup` (V2).
- Header: model revision, dtype, tokenizer mode, `transformers` and `torch` versions, chunking version, claims-cache version.

**Cache key:** `sha256(premise ‖ hypothesis ‖ model_revision ‖ dtype ‖ tokenizer_mode ‖ adapter_version)`.

## 5. Same evidence for all fusion methods

All fusion models, fixed rules and controls read **the same cached `probs.parquet`** through one feature builder. The features file records the score-cache hash, and the evaluation script refuses to compare methods whose feature files cite different score caches (gate G9).

## 6. Failure cases

| Failure | Effect | Handling |
|---|---|---|
| Hypothesis exceeds $T_h$ (a long sentence or claim) | Premise budget squeezed | Truncation of the hypothesis is forbidden. The over-long sentence is windowed like a response; the flag is stored. |
| NLI weakness on numbers and negation | Wrong $e$ or $x$ | Diagnosed with the T8 categories; V2 replication |
| Distribution shift (JSON-like D2T text) | Miscalibrated scores | Linearization; per-task reporting |
| MiniCheck outside its regime (multi-sentence windows) | Noisier $r$ for V2 | Documented; E13 comparison |
