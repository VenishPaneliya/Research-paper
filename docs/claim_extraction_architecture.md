# Sentence Segmentation and Claim Extraction Architecture

**Stage 4 deliverable.** Model and runtime facts come from [notes/stage4_checkpoint_and_io_verification.md](notes/stage4_checkpoint_and_io_verification.md) and [notes/stage3_claim_splitter_tools.md](notes/stage3_claim_splitter_tools.md). **Nothing has been run.** Feasibility is decided by the Stage 5 gates ([stage5_validation_gates.md](stage5_validation_gates.md)).

## 1. Pinned components

| Component | Identifier | Revision / hash | Licence |
|---|---|---|---|
| Segmenter | spaCy 3.8.x + `en_core_web_sm` 3.8.0 (parser-based sentence boundaries; `senter` not enabled) | Wheel sha256 `1932429d…fb85` (full hash in notes) | MIT |
| Extractor weights (official) | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 |
| Extractor (local, quantized) | `unsloth/Qwen3-4B-Instruct-2507-GGUF`, file `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (2,497,281,120 B) | Repo `a06e946b…74c9`; file sha256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` | Apache-2.0 (base) |
| Cross-check GGUF | `bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF` Q4_K_M | sha256 `2fde00ce…464e` | — |
| Fallback | `ggml-org/SmolLM3-3B-GGUF`, `SmolLM3-Q4_K_M.gguf` | sha256 `8334b850…863e`; base revision `fcdab600…` | Apache-2.0 |
| Runtime (local) | `llama-cpp-python` 0.3.38 | — | MIT |
| Runtime (Colab, bulk) | Transformers or vLLM with the official safetensors (fp16 on T4) | Pinned in Stage 5 | — |
| Prompt basis | VeriScore extraction templates (Song et al., Findings of EMNLP 2024), repo `Yixiao-Song/VeriScore` @ `8714bca2…`, **Apache-2.0**. Adapted with attribution. | — | Apache-2.0 |

**Single-implementation rule (from Stage 3).** One (weights, quantization, runtime, prompt version) tuple produces **all** claims used in an experiment.
- Minimum viable configuration: local GGUF.
- Recommended configuration: Colab with the official weights.

Mixing the two is forbidden.

## 2. Sentence segmentation rules (σ)

1. **Normalize:** convert CRLF to LF; keep everything else unchanged. Character offsets refer to the original response.
2. **Hard breaks:** split the text into blocks on `\n+` first. Lists and Data2txt outputs often rely on newlines.
3. **Parse:** run spaCy within each block and use `doc.sents`.
4. **Abbreviations:** spaCy tokenizer exceptions, plus a pinned custom list (`St.`, `Ave.`, `Dr.`, `Mr.`, `Mrs.`, `Ms.`, `No.`, `approx.`, `e.g.`, `i.e.`, `etc.`, `vs.`, `Inc.`, `Ltd.`, `Co.`, `U.S.`, `a.m.`, `p.m.`). A sentence boundary immediately after one of these is merged back.
5. **Fragments:** a span with fewer than 3 alphabetic tokens **and** no VERB/AUX (e.g., the list marker "1.", "-", "Hours:") is merged with the *following* sentence in the same block. If it is the last span in the block, it is merged with the *previous* one.
6. **Incomplete sentences** (no final punctuation, e.g., a truncated generation) are kept as sentences and flagged `incomplete=1`.
7. **Output:** a list of `(sent_idx, start, end, text, flags)`.
8. **The same σ segments the linearized context**, for chunking.
9. **Invariant:** the concatenation of all sentence spans plus the whitespace between them reproduces the response exactly. This is unit-tested.

## 3. Coreference and contextual dependency

- The extractor sees the target sentence **marked `<SOS>…<EOS>` inside a context window**, following VeriScore:
  - up to 3 preceding sentences and 1 following sentence;
  - plus the first sentence of the response if the response has more than 5 sentences;
  - plus the question $Q$ for QA (VeriScore's QA template).
- Instructions require claims to be **decontextualized**: pronouns are replaced by their referents from the window.
- **Faithfulness is checked against a narrower permitted context** $P_i$ (Eq. 4). Resolutions drawn from far away are therefore *visible* as lower φ. The validation step V3 in [decomposition_quality_architecture.md](decomposition_quality_architecture.md) decides whether to widen $P_i$, using dev data only.

## 4. Prompt

`prompts/claim_extraction_v1.txt`, version 1. The final wording is frozen in Stage 5 after the dev pilot. Any change bumps the version and invalidates the cache.

**System message:** none, in keeping with the Qwen 2507 card. The template is ChatML, rendered **explicitly** by our code from a pinned template string rather than taken from the GGUF's embedded template, which differs from the upstream one.

**User message** (structure adapted from VeriScore; the few-shot examples are VeriScore's, used under Apache-2.0 and listed in the prompt file with attribution):

```
You will extract fine-grained, verifiable facts from ONE sentence.
The sentence to process is marked between <SOS> and <EOS> in the text below.

Rules:
1. Each fact must be a single, self-contained declarative sentence.
2. Replace pronouns and vague references with the specific entity they refer to, using only the text shown.
3. Do NOT add any information that is not stated in the marked sentence (except resolving references).
4. Preserve exactly: numbers, dates, times, units, names, negations ("not", "never"),
   modality and hedges ("may", "might", "could", "reportedly", "about", "approximately"),
   quantifiers ("all", "some", "most", "only"), comparisons, conditions ("if", "unless") and causal words ("because", "so").
   A fact must never be more certain, more general or more specific than the sentence.
5. Keep a comparison or causal relation inside ONE fact; do not split it into separate facts.
6. Skip opinions, instructions, greetings and meta-statements (e.g., "Here is a summary").
7. If the marked sentence contains no verifiable fact, output exactly: No verifiable claim.
Output each fact on its own line starting with "- ".

{QA only: Question: {Q}}
Text: {window with <SOS>sentence<EOS>}
Sentence to be focused on: {sentence}
Facts:
```

The few-shot demonstrations precede this block: 14 for non-QA and 10 for QA, as in VeriScore. Rules 4 and 5 are our additions, targeting the decomposition errors D4 and D6.

## 5. Decoding (deterministic)

| Parameter | Local (llama-cpp-python) | Colab (bulk) |
|---|---|---|
| Sampling | `temperature=0.0`, which gives pure greedy argmax. **The library defaults are not greedy, so this is always set explicitly.** | `do_sample=False` (greedy) |
| Repetition guard | `repeat_penalty=1.05` | `repetition_penalty=1.05` |
| `max_tokens` | **384** per sentence | Same |
| Output constraint | A **GBNF grammar** enforcing `("- " line "\n")+ | "No verifiable claim."`. It is passed as `grammar=LlamaGrammar(...)`, **not** `response_format`, which does not apply a grammar. | A logits processor with the same grammar (e.g., outlines/xgrammar), or plain decoding plus the strict parser in §6 |
| Context | `n_ctx=4096`; KV cache type F16 (or Q8_0 if VRAM requires) | — |
| Offload | `n_gpu_layers=-1` (all layers). Reduced if the G1 gate fails. | — |
| Other | `seed=0`, `cache_prompt=False`, one slot, `flash_attn=False` | Batch size logged |
| Stop | EOS tokens 151645 and 151643 | Same |

**Deviation from the model card.** The card recommends temperature 0.7, top_p 0.8 and top_k 20. We use greedy decoding for reproducibility. The dev pilot (gate G3) checks quality under greedy decoding.

## 6. Output validation and normalization

A claim moves through the statuses below.

| Status | Rule | Action |
|---|---|---|
| `valid` | It is a parsed line, after stripping **only** the leading "- " (not VeriScore's global replace) | Kept |
| `no_claim` | The output is exactly "No verifiable claim." | $k_i=0$, recorded as `no_claim` |
| `duplicate` | Normalized (lowercase, punctuation-stripped, whitespace-collapsed) equality with an earlier claim of the same sentence | Dropped from claim lists, but stored |
| `empty_or_trivial` | Fewer than 3 alphabetic tokens, or identical to "No verifiable claim." inside a list | Dropped and stored |
| `too_long` | More than 60 words | Kept and flagged. φ and κ judge it; the D5 analysis uses the flag. |
| `copy_of_sentence` | Normalized equal to the whole sentence while the sentence has 2 or more clauses | Kept and flagged (under-splitting) |
| `novel_content` | Contains a content lemma, number or proper noun that is absent from both $s_i$ and the extraction window | **Kept and flagged, never silently dropped**. φ will usually be low. |
| `truncated` | Generation hit `max_tokens` | Complete lines are kept; the sentence is flagged |
| `extraction_failed` | Output unparseable (only possible without a grammar) | Retried once with prompt `v1-strict` (an extra format reminder; deterministic, so the retry differs only through the prompt). If it fails again, $k_i=0$ and the status is recorded. |

**Principle: no silent errors.**
- Every generation, raw output, parse result and status is cached.
- The fusion features see only `valid`, `too_long`, `copy_of_sentence`, `novel_content` and `truncated` claims.
- The share of each status is reported per task.

## 7. How meaning-critical content is protected

| Content | Prevention (prompt) | Detection (post hoc) |
|---|---|---|
| Modality, hedges | Rule 4 | $\mu$ lexicon flag (Eq. 15); φ |
| Negation | Rule 4 | $\mu$; $\phi^x$; $\kappa^x$ |
| Numbers, dates, times | Rule 4 | $c^{num}$ (Eq. 14); $\phi^x$ |
| Temporal qualifiers ("in 2011", "until") | Rule 4 | $c^{lex}$; φ |
| Comparisons, causal relations | Rule 5 | $\kappa$ (weak here; see the coverage limitations); human D6 |
| Invented content | Rule 3 | `novel_content`; φ low |

**Detection is not correction.** We never edit claims automatically, because silent "repairs" would be untraceable. Errors surface as features and as statuses.

## 8. Cache format and invalidation

`cache/claims/v{N}/claims.parquet`:

| Column | Content |
|---|---|
| `response_id`, `sent_idx`, `claim_idx` | Identifiers |
| `claim_text`, `status`, `flags` | Parsed claim |
| `raw_output_sha256`, `raw_output` | Stored in a separate `raw.parquet` |
| `prompt_version`, `prompt_sha256`, `model_id`, `model_revision`, `gguf_sha256`, `runtime`, `runtime_version`, `decode_params_json` | Provenance |
| `segmenter_version`, `window_spec`, `created_utc` | Provenance |

**Cache key:**

`sha256(response_text ‖ sent_idx ‖ window_text ‖ prompt_sha256 ‖ model_revision ‖ gguf_sha256 ‖ decode_params_json ‖ segmenter_version)`

**Invalidation:** a change to **any** key component creates a new version directory `v{N+1}`. Existing caches are never overwritten. Downstream caches record the claims-cache version they were built from (lineage).

## 9. Fallback ladder

| Step | Fallback |
|---|---|
| 1 | Qwen3-4B Q4_K_M local fails to fit in VRAM (G1) → partial offload (`n_gpu_layers` reduced) |
| 2 | Too slow (G2) → Colab with the official weights for **all** data |
| 3 | Quality fails G3 (more than 50% of dev-pilot sentences with D1–D5 errors) → the Colab comparator `principled-intelligence/claim-extractor-4B-q-2605` is evaluated on the same dev pilot. If it is better, it is adopted for all data. |
| 4 | Still failing → report decomposition as a major limitation. **The fallback paper framing is unaffected**, because it studies exactly these errors. |
