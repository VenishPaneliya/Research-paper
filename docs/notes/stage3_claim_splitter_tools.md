# Stage 3: claim-splitter models and supporting tools (verification notes)

- **Verified on:** 2026-12-16.
- **Scope:** atomic claim extraction. Each sentence of an LLM response is decomposed into decontextualized atomic claims, with the full response given as context for coreference. Decoding is greedy, and outputs are produced once and cached.
- **Constraints:** RTX 2050 laptop GPU with 4 GB VRAM; Colab T4 (16 GB) when needed; no paid APIs; licenses must be permissive; reproducibility comes first.
- **Sources:** HF model API (`https://huggingface.co/api/models/<id>?blobs=true`), raw `config.json` and README files on HF, official GitHub repos, arXiv abstracts (export API) and arXiv HTML full texts, PyPI JSON, and official docs (vLLM, PyTorch, llama.cpp). No weights were downloaded.
- **Conventions:**
  - Every number below was read from one of these sources.
  - "UNVERIFIED" marks anything I could not confirm.
  - "Theoretical" marks values I calculated myself.
  - File sizes are bytes from the HF API, shown in GB (10^9 bytes).

---

## 0. Recommendation (TL;DR)

| Role | Model (exact HF ID) | License | Runtime / file | Why |
|---|---|---|---|---|
| **PRIMARY** (local, 4 GB) | `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | llama.cpp / llama-cpp-python, Q4_K_M GGUF, 2.497 GB (community GGUF: `unsloth/Qwen3-4B-Instruct-2507-GGUF` or `bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF`; Qwen does not publish an official GGUF of the 2507 release) | Best small model (1.7B–4B) for claim extraction in CoRefact (arXiv 2612.15725). With the VeriScore prompt it scores F1 0.409; with the CoRefact method, 0.472. The model has no thinking mode, so greedy decoding is not contra-indicated by the card. |
| **FALLBACK** (smaller/faster) | `HuggingFaceTB/SmolLM3-3B` (with thinking turned off) | Apache-2.0 | `ggml-org/SmolLM3-3B-GGUF`, Q4_K_M, 1.915 GB | Next best of the permissive ≤3B models in CoRefact: F1 0.263 (VeriScore) and 0.333 (CoRefact). Its KV cache is half the size of Qwen3-4B's. The minimal option is `Qwen/Qwen3-1.7B`, using the official Q8_0 GGUF (1.834 GB); its F1 is 0.173 (VeriScore) and 0.258 (CoRefact). |
| **COLAB-only STRONGER** (quality-check comparison) | `openai/gpt-oss-20b` | Apache-2.0 | `ggml-org/gpt-oss-20b-GGUF`, MXFP4, 12.110 GB, on a T4 with llama.cpp | The only medium-scale model in CoRefact that fits a 16 GB T4. With the VeriScore prompt it scores F1 0.440, above Qwen3-4B-Instruct's 0.409. The evidence is mixed: with the CoRefact method it scores only 0.314. It is a reasoning model (see §2.3). |
| Secondary Colab comparator (purpose-built) | `principled-intelligence/claim-extractor-4B-q-2605` | Apache-2.0 | HF transformers, fp16, safetensors total 9.32 GB | A purpose-built SLM for "atomic, decontextualized claims" (a fine-tune of Qwen3.5-4B). **No published quality numbers.** Useful as an independent comparison, not as primary. |
| Ablation baseline (non-LLM, seq2seq) | `chentong00/propositionizer-wiki-flan-t5-large` | Apache-2.0 | HF transformers, 783M params | A dedicated decomposer with a human error analysis. It works on a whole passage (Wikipedia-style input), has no target-sentence interface, and is limited to 512 positions. Suitable as a baseline only (§1.1). |

**Rejected or restricted:**
- `Babelscape/t5-base-summarization-claim-extractor`: CC-BY-NC-SA-4.0 and built for summaries only.
- `s-nlp/enoki-openie-encoder`: outputs triples, and no license is declared on HF or GitHub.
- `SYX/mistral_based_claim_extractor` (VeriScore): a 7B LoRA with no license in its card, which does not fit in 4 GB.
- `Qwen/Qwen2.5-3B-Instruct`: Qwen RESEARCH license, non-commercial only.
- `meta-llama/Llama-3.2-3B-Instruct`: gated Llama 3.2 Community License, and weak in CoRefact.
- Gemma 3: Gemma Terms of Use, gated.

**Why no dedicated small decomposer is primary:** none of them offers all four of the following:
1. a permissive license,
2. an interface of "target sentence plus full-response context",
3. published quality on LLM responses (not Wikipedia or summaries),
4. 4 GB feasibility.

The prompt-based route with a small instruction model has direct, recent, multi-method evidence (CoRefact) and runs fully offline.

**Determinism plan:**
- Use llama.cpp with a pinned commit or version, a pinned GGUF file hash, greedy decoding (`temperature=0`, `top_k=1`), and `n_threads` and `n_batch` fixed.
- Run one request at a time, with no parallel slots and prompt caching (`cache_prompt`) turned off.
- Cache the raw outputs as JSONL together with the model hash and the prompt hash.
- Bit-exactness across GPUs and versions is not guaranteed (§3.3).

---

## 1. A. Dedicated small decomposers

### 1.1 `chentong00/propositionizer-wiki-flan-t5-large` (Dense X Retrieval)
- **License:** `apache-2.0` (card YAML: `license: apache-2.0`).
- **Params:** 783,150,080, stored as F32 (HF safetensors metadata). Weights are one `model.safetensors` file of 3,132,668,808 bytes (3.133 GB).
- **Architecture** (config.json): `T5ForConditionalGeneration`, `n_positions: 512`, `d_model: 1024`, `num_layers: 24`, `torch_dtype: float32`.
- **Input format** (card, verbatim): "The prompt to the model is formatted like: `Title: {title}. Section: {section}. Content: {content}`. The output of the model is a list of propositions in JSON format."
- **Training** (paper §3, verbatim): "We start with a set of 42k passages and use GPT-4 to generate the seed set of paragraph-to-proposition pairs. Next, we use the seed set to finetune a Flan-T5-large model".
- **Quality evidence** (paper Table 2, manual analysis of 50 Wikipedia passages, verbatim): "Not Faithful 0.7% (3/408) [GPT-4] 1.3% (6/445) [Propositionizer]; Not Minimal 2.9% (12/408) / 2.0% (9/445); Not Stand-alone 4.9% (20/408) / 3.1% (14/445)".
- **Paper:** Chen et al., "Dense X Retrieval: What Retrieval Granularity Should We Use?", arXiv 2312.06648. The arXiv entry has no venue comment. EMNLP 2024 is the task's claim and is UNVERIFIED here.
- **Fit for our task:**
  - Good on: license, size (fp16 ≈ 1.57 GB, theoretical), and determinism (seq2seq greedy decoding works with plain HF).
  - Weak on: the input is passage-level, so it cannot be told "decompose only sentence k, using the rest as context". Its domain is Wikipedia, so it has not been evaluated on LLM responses or RAGTruth. The model has 512 positions; T5 uses relative position buckets, but the input length it was trained on is UNVERIFIED.
  - Sentence-level use would need either running the model per sentence (losing context) or aligning the output propositions back to sentences (another source of error in a paper about cross-granularity).
  - **Use only as an ablation baseline.**
- Community GGUF ports exist (`alan314159/...-Q8_0-GGUF`, `nvhf/...-Q6_K-GGUF`). They are not official, so they are not recommended.

### 1.2 `Babelscape/t5-base-summarization-claim-extractor` (FENICE)
- **License:** `cc-by-nc-sa-4.0` (card YAML). It is non-commercial, and ShareAlike applies to derivatives.
- **Params:** 222,903,552 (F32). The `model.safetensors` file is 891,644,712 bytes. Base model: `google/flan-t5-base`. config.json: `n_positions: 512`.
- **Card performance table (verbatim)**, on ROSE:

  | Extractor | easinessP | easinessR | easinessF1 |
  |---|---|---|---|
  | GPT-3.5 | 80.1 | 70.9 | 74.9 |
  | t5-base-summarization-claim-extractor | 79.2 | 68.8 | 73.4 |

- **Card limitation (verbatim):** "The model is specifically designed for extracting claims from summaries and may not perform well on other types of texts."
- **Output:** one string; the card says, verbatim, "**Kindly remember to split the string into sentences**".
- **Paper:** Scirè, Ghonim and Navigli, FENICE, Findings of ACL 2024 (arXiv 2403.02270; arXiv comment: "ACL 2024 camera ready").
- **GitHub `Babelscape/FENICE`:** the API reports the license as `NOASSERTION`.
- **Verdict:** reject as primary because of the license and the domain. It could serve as a summary-domain baseline only if the NC terms are acceptable.

### 1.3 VeriScore fine-tuned extractors (Song, Kim and Iyyer, 2024)
- **Repo:** `Yixiao-Song/VeriScore`, license Apache-2.0 (GitHub API). The README links the extractor `SYX/mistral_based_claim_extractor` and the verifier `SYX/llama3_based_claim_verifier`.
- **`SYX/mistral_based_claim_extractor`** (HF API):
  - It is a PEFT LoRA adapter on `unsloth/mistral-7b-instruct-v0.2-bnb-4bit`; `adapter_model.safetensors` is 335,604,696 bytes.
  - The card YAML has **no license field** (UNVERIFIED license).
  - The base model is 7B, so it does not fit 4 GB in practice. It would be Colab-only.
- **Paper evidence** (arXiv 2406.19276, §4.1, verbatim): "For claim extraction, the fine-tuned Mistral on GPT-4 data achieves the most competitive performance. The model sees the whole prompt and model response and extract claims sentence by sentence. In a quality comparison of 300 pairs of Mistral and GPT-4 extracted claims in Appendix F, the exact match rate is 43.7% and RougeL is 0.801."
- **Appendix F (verbatim):** "Occasionally, Mistral puts multiple pieces of information into one claim while GPT-4 breaks the information down into multiple claims."
- **Interface:** the input marks the target sentence with `<SOS>`/`<EOS>` inside the full response. This is the same interface we need, so **the VeriScore prompt format is our recommended prompt template** for the instruction LLMs.
- **Verdict:** use the VeriScore *prompting format*, not the 7B checkpoint.

### 1.4 `s-nlp/enoki-openie-encoder` (Enoki)
- **Params:** 395,098,170 (F32). `model.safetensors` is 1,580,411,472 bytes. Base: `answerdotai/ModernBERT-large`. Created 2026-09-02.
- **License:** **none declared.** There is no `license` in the HF card metadata, and the GitHub API for `s-nlp/Enoki` returns license `None`. Only the arXiv paper page lists "License: CC BY 4.0", and that covers the paper, not the weights.
- **Output:** triples, not claims. Card (verbatim): "converts sentences into text-anchored `(subject, relation, object)` triples"; "The default maximum sequence length is 128 tokens"; "Pass one sentence per input item"; "Loading requires `trust_remote_code=True`".
- **Paper evidence** (arXiv 2609.00581, §5.2, verbatim): "deterministic or encoder-based extraction cannot fully match LLM decomposition, but it preserves the main benefit of explicit verification at substantially lower inference cost."
- **Verdict:** this is a different unit (relational triples) and it has no license. Treat it only as related work and a possible span-anchoring comparison; Enoki is already a "multi-level" competitor (see the Stage 2 notes).

### 1.5 Other 2025–2026 open claim-extraction models found on HF
I searched the HF API for `claim`, `claim-extract`, `atomic`, `decompos`, `proposition` and `fact-extract`.

| ID | Base | License (HF metadata) | Size | Evidence | Note |
|---|---|---|---|---|---|
| `principled-intelligence/claim-extractor-4B-q-2605` (created 2026-05-14) | `unsloth/Qwen3.5-4B` | apache-2.0 | 4,659,865,088 params; 2 safetensors totalling 9.32 GB | **None published.** Neither the card nor the vendor blog gives benchmark numbers. The blog says the models are distilled from "a stronger internal teacher". | Card: "turning AI conversations into **atomic, decontextualized claims**"; "Claims and intents are extracted **from the last message**; earlier turns are used as context". The output has subtypes Factoid, Capability, User Assertion and Unverifiable. The card also says: "The current open release **does not populate evidences yet**". It runs through `orbitals` (PyPI 0.6.1, Apache-2.0) on vLLM or HF; its default sampling is "tuned", not greedy. No GGUF from the authors. |
| `principled-intelligence/claim-extractor-2B-q-2605` | `unsloth/Qwen3.5-2B` | apache-2.0 | 2,274,069,824 params; 4.548 GB | None published | Same as the 4B. |
| `llm-uncertainty-head/Qwen3-0.6B-claim-extractor` | (card empty) | none | 596,049,920 params | none | The card is the auto-generated template. Not usable without documentation. |
| `agentlans/Qwen3-0.6B-proposition-extractor` | n/a | n/a | n/a | none | Not inspected further. Single author, no paper found. |
| Others (`Luimas/claim-extractor-qwen3b`, `bendavidsteel/Qwen3-*-claim-extraction-*`, `dongyru/Mistral-7B-Claim-Extractor`, NewsScope Llama-3.1-8B LoRA) | n/a | n/a | n/a | n/a | Either undocumented, domain-specific (stance, news schema) or 8B. Not suitable. |

DecMetrics (arXiv 2509.04483) trains T5-based "DecModel" decomposers of 0.08B, 0.25B and 0.78B parameters; its repo is `huang22/DecMetrics` and the GitHub license is `None`. I did not find released DecModel weights on HF (UNVERIFIED; I did not search exhaustively). See §4.

---

## 2. B. Small open-weight instruction LLMs

All values come from the HF API or raw config.json unless noted.
- **Weights at 4-bit (theoretical)** = params × 0.5 bytes.
- **KV per token (fp16)** = 2 × layers × kv_heads × head_dim × 2 bytes (theoretical).
- Real VRAM also includes CUDA context, compute buffers and the display share on a laptop. These are UNVERIFIED; budget roughly 0.3–0.6 GB.

### 2.1 Main table

| Model ID | License (verbatim tag / file) | Params (HF) | Native ctx (config) | Official quantized (size) | 4-bit weights, theoretical | KV @4096 tok fp16, theoretical | Claim-decomposition evidence |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` | `apache-2.0` | 4,022,468,096 | `max_position_embeddings: 262144` (card: "262,144 natively") | Official: FP8 only (`-FP8`, 5.190 GB). **No official GGUF/AWQ** (`Qwen/Qwen3-4B-Instruct-2507-GGUF` is not found). Community: unsloth Q4_K_M 2.497 GB, Q4_0 2.376 GB | 2.01 GB | 0.604 GB (36 L, 8 KV heads, head_dim 128) | **CoRefact Table 2/4 (as "Qwen3-4B-Instruct"):** VeriScore-prompt F1 0.409; CoRefact F1 0.472; Claimify 0.362/0.363; FActScore 0.117; best of all ≤4B models |
| `Qwen/Qwen3-4B` (hybrid thinking) | `apache-2.0` | 4,022,468,096 | 40960 (card says 32,768 native for 1.7B; 4B not checked) | Official `Qwen/Qwen3-4B-GGUF`: Q4_K_M 2.497 GB, Q5_K_M 2.890, Q6_K 3.306, Q8_0 4.280. Official `Qwen/Qwen3-4B-AWQ`: 2.666 GB | 2.01 GB | 0.604 GB | Not evaluated by CoRefact as a separate model. Thinking is on by default, and the card warns against greedy decoding in thinking mode (below). |
| `Qwen/Qwen3-1.7B` | `apache-2.0` | 2,031,739,904 | 40960 (card: "Context Length: 32,768") | Official `Qwen/Qwen3-1.7B-GGUF`: **Q8_0 only**, 1.834 GB | 1.02 GB | 0.470 GB | CoRefact: VeriScore 0.173; CoRefact 0.258; Claimify 0.201 |
| `Qwen/Qwen2.5-3B-Instruct` | **`other` / `qwen-research`**. LICENSE (verbatim): "Qwen RESEARCH LICENSE AGREEMENT … FOR NON-COMMERCIAL PURPOSES ONLY. If you are commercially using the Materials, you shall request a license from us." | 3,085,938,688 | 32768 | Official GGUF Q4_K_M 2.105 GB; official AWQ 2.687 GB | 1.54 GB | 0.151 GB (2 KV heads) | CoRefact ("Qwen2.5-3B"): VeriScore 0.283; CoRefact 0.350 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | 1,543,714,304 | 32768 | Official GGUF Q4_K_M 1.117 GB, Q8_0 1.895 GB | 0.77 GB | 0.117 GB | CoRefact ("Qwen2.5-1.5B"): VeriScore 0.144; CoRefact 0.180 |
| `meta-llama/Llama-3.2-3B-Instruct` | `llama3.2`, gated (`manual`). LICENSE (verbatim): "LLAMA 3.2 COMMUNITY LICENSE AGREEMENT … prominently display “Built with Llama” …"; >700M MAU clause | 3,212,749,824 | config is gated, UNVERIFIED (GGUF metadata: 131072) | Meta: `…-QLORA_INT4_EO8` (ExecuTorch format). Community GGUF: `hugging-quants` Q4_K_M 2.019 GB; `bartowski` Q4_K_M 2.019 GB | 1.61 GB | UNVERIFIED (config gated) | CoRefact: VeriScore 0.219; CoRefact 0.191; FActScore 0.015. DecMetrics Table 3: COMP 24.37%, CORR 10.81% |
| `microsoft/Phi-4-mini-instruct` | `mit` (card: "The model is licensed under the MIT license") | 3,836,021,760 | 131072 (card: "128K") | Microsoft: ONNX only (`-onnx`). **No official GGUF** (`microsoft/Phi-4-mini-instruct-gguf` is not found). Community: unsloth/bartowski Q4_K_M 2.492 GB | 1.92 GB | 0.537 GB | None found |
| `google/gemma-3-4b-it` | `gemma` (Gemma Terms of Use), gated `manual`. Multimodal (`image-text-to-text`) | 4,300,079,472 | GGUF metadata: 131072 | Official QAT `google/gemma-3-4b-it-qat-q4_0-gguf`: 3.155 GB plus mmproj 0.851 GB | 2.15 GB | UNVERIFIED (gated config) | None found. With 3.16 GB of weights alone it is too tight for 4 GB. |
| `google/gemma-3n-E2B-it` / `E4B-it` | `gemma`, gated | 5,439,438,272 / 7,849,978,192 (incl. multimodal and per-layer embeddings) | UNVERIFIED | none checked | n/a | n/a | None. Superseded by Gemma 4. |
| `google/gemma-4-E2B-it` (2026-03) | **`apache-2.0`**, link https://ai.google.dev/gemma/docs/gemma_4_license; not gated | 5,123,178,051 (card: "2.3B effective (5.1B with embeddings)") | card: 128K | Official `google/gemma-4-E2B-it-qat-q4_0-gguf`: 3.350 GB plus mmproj 0.987 GB | n/a (PLE) | UNVERIFIED | None found. Its 3.35 GB of weights makes 4 GB borderline. |
| `google/gemma-4-E4B-it` | `apache-2.0` | 7,996,156,490 ("4.5B effective (8B with embeddings)") | 128K | Official QAT q4_0 GGUF: 5.155 GB | n/a | n/a | Does not fit 4 GB. |
| `HuggingFaceTB/SmolLM3-3B` | `apache-2.0` | 3,075,098,624 | 65536 | `ggml-org/SmolLM3-3B-GGUF` (llama.cpp org; HF's own `-GGUF` repo was not found): Q4_K_M 1.915 GB, Q8_0 3.276 GB | 1.54 GB | 0.302 GB (4 KV heads) | CoRefact: VeriScore 0.263; CoRefact 0.333; Claimify 0.163–0.165 |
| `Qwen/Qwen3.5-4B` (2026-02-27) | `apache-2.0` | 4,659,865,088 (includes vision; `Qwen3_5ForConditionalGeneration`) | text 262144 | **No official small-size GGUF/AWQ/GPTQ.** Qwen published GPTQ-Int4 only for 27B and larger. Community `unsloth/Qwen3.5-4B-GGUF` Q4_K_M 2.741 GB (plus optional mmproj ~0.67 GB) | 2.33 GB | 0.134 GB for the 8 full-attention layers, plus a fixed linear-attention state (UNVERIFIED) | None found (not in CoRefact) |
| `Qwen/Qwen3.5-2B` | `apache-2.0` | 2,274,069,824 | 262144 | Community unsloth Q4_K_M 1.281 GB | 1.14 GB | 0.050 GB, plus linear state | None found |
| `Qwen/Qwen3.5-0.8B` | `apache-2.0` | 873,438,784 | 262144 | n/a | 0.44 GB | n/a | None |

Larger Qwen releases also exist (`Qwen3.6-27B`, `Qwen3.6-35B-A3B`); they are out of scope at this size.

### 2.2 Decoding notes from the official cards (relevant to greedy decoding)
- **Qwen3-4B-Instruct-2507:**
  - Card (verbatim): "This model supports only non-thinking mode and does not generate `<think></think>` blocks in its output."
  - Recommended sampling (verbatim): "`Temperature=0.7`, `TopP=0.8`, `TopK=20`, and `MinP=0`".
  - Greedy decoding is our protocol choice; the card does not recommend it. Guard against repetition loops with `max_tokens`, a stop on a JSON close, and a check for duplicate lines.
- **Qwen3-1.7B / Qwen3-4B (hybrid):** "For thinking mode, use `Temperature=0.6`, `TopP=0.95`, `TopK=20`, and `MinP=0` … **DO NOT use greedy decoding**, as it can lead to performance degradation and endless repetitions." If used, these models must run with `enable_thinking=False`.
- **Qwen3.5:** "Qwen3.5 models operate in thinking mode by default". Non-thinking presets use `presence_penalty=1.5`, which differs from greedy decoding.
- **SmolLM3:** "We recommend setting `temperature=0.6` and `top_p=0.95`". Thinking is turned off with `enable_thinking=False` or `/no_think`.
- **Phi-4-mini:** the card's own examples use `temperature=0.0`.
- **Gemma 4:** "configurable thinking modes"; turn thinking off with `enable_thinking=False`.

### 2.3 Colab-scale candidates (T4, 16 GB, compute capability 7.5, no bf16)
| ID | License | Size | Evidence |
|---|---|---|---|
| `openai/gpt-oss-20b` | apache-2.0 | 20,914,757,184 params; safetensors 13.76 GB; `ggml-org/gpt-oss-20b-GGUF` MXFP4 12.110 GB | CoRefact: VeriScore 0.440, Claimify 0.393, CoRefact 0.314, FC-GPT 0.318. CoRefact states: "Reasoning modes are disabled for all methods". How this is done for gpt-oss is UNVERIFIED. Running MXFP4 on a T4 under llama.cpp is UNVERIFIED. |
| `Qwen/Qwen3-8B-AWQ` (official) | apache-2.0 | 6.099 GB; 8,190,735,360 params; ctx 40960 | Not in CoRefact |
| `google/gemma-4-12B-it-qat-q4_0-gguf` (official) | apache-2.0 | 6.976 GB plus mmproj 0.175 GB; ctx 262144 | Not in CoRefact (CoRefact used Gemma-4-31B: VeriScore 0.510, CoRefact 0.547; this does not fit a T4) |
| `principled-intelligence/claim-extractor-4B-q-2605` | apache-2.0 | 9.32 GB bf16 (fp16 on a T4; overflow risk UNVERIFIED) | No published numbers |

---

## 3. C. Supporting tools

### 3.1 Sentence segmenters (PyPI JSON, 2026-12-16)
| Tool | Version (upload date) | License | Notes |
|---|---|---|---|
| spaCy | 3.8.21 (2026-12-09); requires Python >=3.10,<3.16 | MIT | `en_core_web_sm`: spacy-models `compatibility.json` lists `3.8.0` for spaCy 3.8. The HF mirror `spacy/en_core_web_sm` is 3.7.1, MIT; its meta lists the sources OntoNotes 5 ("commercial (licensed by Explosion)") and WordNet 3.0. The rule-based `sentencizer` needs no model. Gives character offsets through `Span.start_char`. |
| pySBD | 0.3.4 (2021-02-11; repo last pushed 2024-08-20) | MIT | Rule-based and deterministic, with `char_span=True`. **No release since 2021** (maintenance risk). |
| NLTK | 3.10.4 (2026-10-21) | Apache-2.0 | `punkt_tab` is in nltk_data. The NLTK ChangeLog (verbatim): "`nltk.data.load()` refuses the pickle packages retired for CVE-2024-39705 (`punkt`, …) … (for example `nltk.download('punkt_tab')`, then `nltk.tokenize.PunktTokenizer('english')`)". Claimify splits text with NLTK (per CoRefact §2). |

**Suggestion:** use one segmenter for every granularity, with pinned versions and character offsets. Offsets are needed to map claims and sentences onto RAGTruth spans. Either spaCy with the rule-based `sentencizer` or NLTK `punkt_tab` works; both are deterministic and permissive. Markdown lists and tables in responses break sentence splitters (see the CoRefact §4 finding), so pre-split on newlines and list bullets first.

### 3.2 Evidence selection
| Tool | License | Params / version | Max length |
|---|---|---|---|
| `rank-bm25` (PyPI) | "Apache2.0" (PyPI); GitHub `dorianbrown/rank_bm25` Apache-2.0 | 0.2.2 (2022-02-16); no newer release | n/a (lexical) |
| `BAAI/bge-small-en-v1.5` | mit | 33,360,512 params; `model.safetensors` 133,466,304 bytes | `max_position_embeddings: 512`; `sentence_bert_config.json` `max_seq_length: 512` |
| `sentence-transformers/all-MiniLM-L6-v2` | apache-2.0 | 22,713,728 params; 90,868,376 bytes | position embeddings 512, but `sentence_bert_config.json` **`max_seq_length: 256`** (longer input is truncated) |
| `sentence-transformers` | Apache-2.0 | 6.3.0 (2026-11-11) | n/a |

### 3.3 Inference runtimes and determinism
| Runtime | Version / license | 4 GB fit | Determinism notes (sourced) |
|---|---|---|---|
| llama.cpp | GitHub MIT; master pushed 2026-12-15. `src/llama-arch.cpp` contains `qwen3`, `qwen35`, `smollm3`, `phi3`, `gemma4`, `t5` | Best fit: GGUF Q4_K_M, partial offload with `-ngl`, quantized KV (`--cache-type-k/v q8_0`) | Server README (verbatim): "Because (depending on the backend) the logits are **not** guaranteed to be bit-for-bit identical for different batch sizes (prompt processing vs. token generation) enabling this option [`cache_prompt`] can cause nondeterministic res[ults]". Turn off `cache_prompt` and use one slot. |
| llama-cpp-python | 0.3.38 (2026-11-23), MIT | Same as llama.cpp; Windows wheels and CUDA build needed (UNVERIFIED for RTX 2050) | Same as llama.cpp. Pin the wheel, because it bundles a llama.cpp commit. |
| vLLM | 0.35.0 (2026-12-08), Apache-2.0, Python >=3.11 | Not for local use: docs require Linux, with Windows only via WSL or community forks. **Colab T4 is supported**: the docs list "compute capability 7.5 or higher (e.g., T4 …)". | Docs (summary of the reproducibility page): vLLM "does not guarantee the reproducibility of the results by default"; offline mode needs `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and results hold only on the same hardware and the same vLLM version. **Batch invariance** (`VLLM_BATCH_INVARIANT=1`) is "currently in beta" and needs "NVIDIA GPUs with compute capability 8.0 or higher", so it is **not available on a T4 (7.5)**. |
| HF transformers + bitsandbytes 4-bit (NF4) | transformers 5.27.1 (2026-12-11, Apache-2.0); bitsandbytes 0.51.0 (2026-12-11, MIT) | Possible for ≤4B, but a slower decode than llama.cpp (UNVERIFIED speed figures) | PyTorch notes (verbatim): "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds." Use `torch.use_deterministic_algorithms(True)`. Padding in batched generation changes numerics, so use batch size 1. |
| PyTorch | 2.15.0 (2026-10-28) | n/a | as above |
| orbitals (for the principled-intelligence models) | 0.6.1 (2026-10-02), Apache-2.0 | vLLM or HF backends | The README says the sampling defaults are "tuned for claim extraction", so override them for greedy decoding. Its vLLM defaults turn on prefix caching and MTP speculative decoding, which are extra sources of nondeterminism. |

**General rule:** greedy decoding is deterministic only *given* identical logits. Logits can change with batch composition, kernels, the GPU model and library versions. So:
- generate once,
- cache the outputs together with hashes and a version manifest,
- treat the cache as the artifact of record (this matches the "cached once" protocol).

---

## 4. D. Published evaluations of claim decomposition with small open models (verbatim)

1. **CoRefact** (Goel, Saxena, Sarmah and Pasquali; arXiv 2612.15725, v1, submitted 2026-12-09; no venue listed). *This is the most directly relevant paper.*
   - Abstract (verbatim): "we compare CoRefact with seven extraction methods (FActScore, SAFE, Claimify, AFaCTA, Factcheck-GPT, VeriScore and DnD) on open models from 0.6B to 550B parameters. At every model scale, CoRefact is competitive with the strongest baselines in extraction quality while using substantially fewer tokens."
   - Setup (verbatim): "the Small models are Domyn-Edge-4B, Qwen3-4B-Instruct, SmolLM3-3B and Qwen3-1.7B"; "CoRefact decodes greedily (temperature 0.0) and the baselines use temperature 0.1."; "Each configuration was run once. We report no confidence intervals".
   - Benchmark: CoRefact Bench, 130 responses and 3,583 gold claims. 46.2% come from table rows; "a strict one-to-one matching judge" (DeepSeek-V4.1-Flash).
   - Results (verbatim): "on Small models 0.351 against 0.280" (CoRefact against the VeriScore average F1). "On prose, CoRefact is close to VeriScore: … ahead on Small (0.319 vs. 0.301)."
   - Small-model failure mode (verbatim): "Claimify's multi-stage design is costly and fragile on small models. On LFM2-1.2B, R1-Distill-Qwen-1.5B and Qwen3-0.6B it consumes about 180–275k prompt tokens and 100–150 calls per response, yet produces almost no claims (F1 at most 0.001)."
   - Per-model F1, Table 4 (columns: FActScore / SAFE / Claimify / AFaCTA / FC-GPT / VeriScore / DnD / CoRefact):
     - Qwen3-4B-Instruct: 0.117 / 0.175 / 0.363 / 0.032 / 0.303 / **0.409** / 0.073 / **0.472**
     - SmolLM3-3B: 0.107 / 0.113 / 0.163 / 0.031 / 0.071 / 0.263 / 0.099 / 0.333
     - Qwen2.5-3B: 0.088 / 0.070 / 0.059 / 0.022 / 0.132 / 0.283 / 0.131 / 0.350
     - Llama-3.2-3B: 0.015 / 0.050 / 0.020 / 0.000 / 0.022 / 0.219 / 0.097 / 0.191
     - Granite-4.0-micro: 0.081 / 0.129 / 0.238 / 0.032 / 0.143 / 0.277 / 0.168 / 0.326
     - Qwen3-1.7B: 0.112 / 0.093 / 0.201 / 0.030 / 0.085 / 0.173 / 0.115 / 0.258
     - Qwen2.5-1.5B: 0.074 / 0.088 / 0.003 / 0.032 / 0.073 / 0.144 / 0.056 / 0.180
     - Qwen3-0.6B: 0.054 / 0.049 / 0.000 / 0.030 / 0.042 / 0.038 / 0.075 / 0.057
     - gpt-oss-20b: 0.110 / 0.172 / 0.393 / 0.027 / 0.318 / 0.440 / 0.270 / 0.314
     - Gemma-4-31B: 0.114 / 0.247 / 0.493 / 0.032 / 0.458 / 0.510 / 0.276 / 0.547
   - Caveats:
     - The paper does not give exact HF IDs. "Qwen3-4B-Instruct" is presumably `Qwen3-4B-Instruct-2507`, but this is UNVERIFIED.
     - The benchmark is table-heavy and finance-heavy. RAGTruth responses are mostly prose, so the prose-recall numbers matter more for us.
     - It is a v1 preprint posted 7 days ago.
     - I found no statement that code is released.
2. **VeriScore** (Song, Kim and Iyyer; arXiv 2406.19276). Abstract (verbatim): "VERISCORE can be effectively implemented with either closed or fine-tuned open-weight language models". For the 7B extractor results, see §1.3.
3. **DecMetrics** (Minghui Huang; arXiv 2509.04483, v1, 2025-08-31; arXiv preprint with no venue).
   - Abstract (verbatim): "we develop a lightweight claim decomposition model, optimizing its performance through the integration of these metrics as a reward function."
   - Table 3 (verbatim values, on the Claim2Atom test set; columns COMP. / CORR. / SEM.):
     - Qwen3-32B: 95.67% / 94.77% / 0.3240
     - Mistral-NeMo-12B-Instruct: 80.08% / 80.14% / 0.4420
     - Llama-3.2-3B-Instruct: 24.37% / 10.81% / 2.6175
     - DecModel large (0.78B): 93.70% / 98.96% / 0.2823
     - DecModel base (0.25B): 92.67% / 99.70% / 0.2620
     - DecModel small (0.08B): 91.37% / 98.90% / 0.2343
   - The DecModels are T5-based ("T5-small with 80 million parameters, T5-base with 250 million parameters, and T5-large with 780 million parameters"). The input is *claims* (claim-level fact-checking), not LLM responses with context. Weight release is UNVERIFIED.
4. **Decomposition Dilemmas** (Hu, Long and Wang; arXiv 2411.02400; arXiv comment "NAACL 2025 Main").
   - Abstract (verbatim): "we introduce a categorization of decomposition errors and reveal a trade-off between accuracy gains and the noise introduced through decomposition."
   - Default decomposer (verbatim): "Unless otherwise specified, GPT-4o-mini is used for decomposition by default."
   - Appendix B.2 (verbatim): "We also include results using Llama-3.1-8B as the decomposer. Overall, similar trends were observed … Interestingly, on certain datasets like CLAIMDECOMP, Llama-3.1-8B performed on par with, or even outperformed, GPT-4o-mini."
   - §3 (verbatim): "decomposition generally benefits weaker verifiers, while it tends to negatively affect stronger verification systems." This matters for our fusion design.
5. **Claimify** (Metropolitansky and Larson; arXiv 2502.10855; arXiv comment "ACL 2025 Main Conference"). The extractor LLMs evaluated are large only: "mistral-large-2411 = 5.4%, gpt-4o-2024-08-06 = 3.2%, DeepSeek-V3 = 2.4%" ("Cannot be disambiguated" rates). There is **no small-model evaluation** in the paper. CoRefact shows that Claimify collapses on small models (item 1).
6. **"A Closer Look at Claim Decomposition"** (Wanner et al.; arXiv 2403.11903). Abstract (verbatim): FActScore "is sensitive to the decomposition method used". It introduces DecompScore. The models used are LLM-based; this paper was not checked for small open models.
7. **DnDScore** (Wanner, Van Durme and Dredze; arXiv 2412.13175). Abstract (verbatim): "we find that the choice of strategy matters in the resulting factuality scores."
8. **Claim Extraction for Fact-Checking: Data, Models, and Automated Metrics** (Ullrich, Mlynář and Drchal; arXiv 2502.04955). Abstract (verbatim): "comparing LLMs, small summarization models finetuned for the task, and a previous NER-centric baseline QACG"; it releases FEVERFact (17K claims from 4K Wikipedia sentences). Its small-model numbers were not extracted (UNVERIFIED).
9. **Enoki** (arXiv 2609.00581). It compares LLM, encoder and rule-based extraction for hallucination detection, not claim quality; see the §1.4 quote.
10. **FActScore with open models:** FActScore (arXiv 2305.14251) uses retrieval plus "a strong language model" for *estimation*. I did not check whether its released code uses an open decomposer; this is UNVERIFIED and not needed here.

---

## 5. Concrete protocol implied by the evidence
1. **Segmentation:** split on newlines and list markers, then split sentences with a pinned spaCy `sentencizer` or NLTK `punkt_tab`. Keep character offsets.
2. **Prompt:** use the VeriScore-style per-sentence extraction prompt: the full response, with the target sentence marked `<SOS>…<EOS>`, plus the question. Extract claims "from the marked sentence only", using the context to resolve references. This was the strongest single-pass baseline on small models in CoRefact, and it is applied per sentence, which gives us the sentence→claim mapping the cross-granularity design needs.
   - Optional ablation: the CoRefact-style "resolve coreferences once, then extract" approach. CoRefact's prompts are not verified as released.
3. **Model:** `Qwen3-4B-Instruct-2507`, Q4_K_M GGUF (record the SHA256 from the HF `lfs.sha256` field), llama.cpp with a pinned build.
   - Settings: `temperature=0`, `top_k=1`, `n_ctx=4096`, `cache_prompt=false`, a single slot, KV cache q8_0 if VRAM is short.
   - Estimated VRAM (theoretical): 2.50 GB of weights + 0.60 GB fp16 KV at 4096 tokens (0.30 GB with q8_0 KV) + buffers (UNVERIFIED).
   - If it does not fit, offload a few layers to the CPU. This changes speed, not outputs, assuming the same backend kernels (UNVERIFIED).
4. **Fallback:** SmolLM3-3B Q4_K_M (1.915 GB) with `enable_thinking=False` or `/no_think`.
5. **Quality check (Colab):** run the same prompts with `gpt-oss-20b` (MXFP4 GGUF on a T4) on the ~300 human-annotated RAGTruth responses, and report agreement with human claims for both extractors. Optionally add `principled-intelligence/claim-extractor-4B-q-2605` (HF backend, greedy override) as a purpose-built comparator.
6. **Cache:** write JSONL with `{response_id, sentence_id, char_span, claims[], model_id, gguf_sha256, runtime_version, prompt_sha256}`.

## 6. Open items (UNVERIFIED)
- Real VRAM of Qwen3-4B Q4_K_M on an RTX 2050 under Windows, including display memory. Measure it with `nvidia-smi` once.
- Whether "Qwen3-4B-Instruct" in CoRefact is the 2507 release.
- Whether gpt-oss-20b's MXFP4 GGUF runs on a T4 under llama.cpp, and how its reasoning can be minimized.
- The license of the VeriScore `SYX/*` checkpoints, and the Enoki weights license.
- Whether DecMetrics' DecModel weights are public.
- The EMNLP 2024 venue for Dense X Retrieval (not shown on arXiv).
