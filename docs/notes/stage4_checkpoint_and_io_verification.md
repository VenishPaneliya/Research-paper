# Stage 4: checkpoint and I/O verification

Verified on 2026-12-16 against official sources only: the Hugging Face Hub API, raw HF files, raw GitHub source at pinned commits, PyPI JSON, and GitHub release metadata. No model weights were downloaded. The only binary fetched was the 2.4 MB DeBERTa-v3 `spm.model` tokenizer file, to read its `byte_fallback` flag. Its sha256 matched the LFS hash.

Labels: **VERIFIED** means read directly from the cited file or API. **INFERRED** means derived from verified code but not executed. **UNVERIFIED** means not checked.

---

## 1. Checkpoints: revision SHAs, files, config facts

How to pin a model: `from_pretrained(..., revision="<sha>")`, or `hf_hub_download(..., revision="<sha>")` for a single file.

### 1a. MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (primary NLI model)

- API: https://huggingface.co/api/models/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli?blobs=true
- **Revision sha: `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7`**. Last modified 2024-04-11. License MIT (card). VERIFIED.

| file | bytes | LFS sha256 |
|---|---|---|
| model.safetensors | 870,182,606 | c03cd208bf920b4fbbb182a0535859a566e8acc3477d2b536bf87b769978524b |
| pytorch_model.bin | 870,262,315 | 37a7caf315cfaa5ec22cc5d9a0e5f463ad2c3706d5601532aa32863a58ebccdd |
| onnx/model.onnx | 1,741,989,393 | 9f304954c0c3ed1eda620eecd8747f3f79f98e47d7593baf3160b0fef5e3bfbd |
| onnx/model_quantized.onnx | 642,587,601 | 2eb57451c9d94a868c3468182177ce75f20ca80cfa41f851af1d7e7e4dc57228 |
| spm.model | 2,464,616 | c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd |
| tokenizer.json | 8,648,889 | (not LFS) |
| config.json | 1,056 | |
| tokenizer_config.json | 395 | |
| special_tokens_map.json | 156 | |
| added_tokens.json | 18 | |

Facts from config.json (https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli/raw/main/config.json), VERIFIED:
- `id2label = {"0": "entailment", "1": "neutral", "2": "contradiction"}`. **Entailment is index 0, contradiction is index 2.**
- `max_position_embeddings: 512`, `model_type: deberta-v2`, `DebertaV2ForSequenceClassification`, 24 layers, hidden size 1024, `vocab_size: 128100`, `type_vocab_size: 0`, `torch_dtype: float16`.
- tokenizer_config.json: `"model_max_length": 512`, `"tokenizer_class": "DebertaV2Tokenizer"`, `"vocab_type": "spm"`.

Usage snippet from the model card (README.md), VERIFIED:
```python
premise = "I first thought that I liked the movie, but upon second thought it was actually disappointing."
hypothesis = "The movie was not good."
input = tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
output = model(input["input_ids"].to(device))
prediction = torch.softmax(output["logits"][0], -1).tolist()
label_names = ["entailment", "neutral", "contradiction"]
```
- The call order is **`tokenizer(premise, hypothesis)`**: the premise (the evidence) is the first segment and the hypothesis (the claim) is the second.
- The shipped tokenizer.json uses this pair template: `[CLS] A [SEP] B [SEP]`.
- `truncation=True` uses the default `longest_first` strategy. That strategy can cut the hypothesis as well as the premise. To truncate only the evidence, use `truncation="only_first"` (INFERRED from transformers semantics).

### 1b. lytang/MiniCheck-Flan-T5-Large

- API: https://huggingface.co/api/models/lytang/MiniCheck-Flan-T5-Large?blobs=true
- **Revision sha: `96eafd01cee2d16cf81aaa2fb226b14f422a37b3`**. Last modified 2024-12-20. License MIT. VERIFIED.

| file | bytes | LFS sha256 |
|---|---|---|
| pytorch_model.bin | 3,132,786,242 | 41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0 |
| spiece.model | 791,656 | d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86 |
| tokenizer.json | 2,422,290 | (not LFS) |
| config.json | 826 | |
| generation_config.json | 112 | |
| tokenizer_config.json | 20,917 | |
| special_tokens_map.json | 2,239 | |
| added_tokens.json | 2,634 | |

The repo also contains handler.py, minicheck_web/*, and web_retrieval.py.

- **There is no safetensors file, only `pytorch_model.bin`.** With torch >= 2.6, transformers loads it with `weights_only=True`. This is a pickle-format load.
- config.json, VERIFIED: `T5ForConditionalGeneration`, d_model 1024, 24+24 layers, `n_positions: 512`, `vocab_size: 32128`, `torch_dtype: float32`, `decoder_start_token_id: 0`, `eos_token_id: 1`.
- tokenizer_config.json, VERIFIED: `T5Tokenizer`, `model_max_length: 512`, `max_length: 256`, `truncation_side: right`.
- T5 uses relative position attention, so the official code runs it at `max_model_len=2048` even though `n_positions` is 512 (see section 2).
- Label tokens, read from the vocab in the shipped tokenizer.json:
  - id **3 = `"▁"`**, which the code labels "no support".
  - id **209 = `"▁1"`**, which the code labels "support".

### 1c. MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (fallback NLI model)

- API: https://huggingface.co/api/models/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli?blobs=true
- **Revision sha: `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`**. Last modified 2024-04-11. License MIT. VERIFIED.

| file | bytes | LFS sha256 |
|---|---|---|
| model.safetensors | 368,877,646 | 06d6fd89edd4f97816831626daafbdb0b029cf63bae8edc0bccab1d64e2e7707 |
| pytorch_model.bin | 368,935,915 | 2a2d9e8fc302d1a04f0325c4b0d37aa504f64971667078ad04dfbb7120006d2f |
| spm.model | 2,464,616 | c679fbf9…86fd (same as the large model) |
| tokenizer.json | 8,656,646 | |

Facts from config and tokenizer files, VERIFIED:
- `id2label` is the same as the large model: 0 = entailment, 1 = neutral, 2 = contradiction.
- `max_position_embeddings: 512`, 12 layers, hidden size 768.
- **tokenizer_config `model_max_length: 1000000000000000019884624838656`.** This is the unset sentinel value. Pass `max_length=512` explicitly, or truncation will not cap the input at 512 tokens.
- Card usage is `tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")`, the same as the large model.
- The card says: "make sure to install sentencepiece to avoid tokenizer errors. Run: `pip install transformers[sentencepiece]`".

### 1d. Qwen/Qwen3-4B-Instruct-2507 (generator, full precision reference)

- API: https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507?blobs=true. Also checked https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/revision/main.
- **Revision sha: `cdbee75f17c01a7cc42f958dc650907174af0554`**. Last commit 2025-09-17, titled "Update tokenizer_config.json". License apache-2.0. VERIFIED.

| file | bytes | LFS sha256 |
|---|---|---|
| model-00001-of-00003.safetensors | 3,957,900,840 | 75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6 |
| model-00002-of-00003.safetensors | 3,987,450,520 | 0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1 |
| model-00003-of-00003.safetensors | 99,630,640 | 7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d |
| tokenizer.json | 11,422,654 | aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4 |
| config.json / generation_config.json / tokenizer_config.json | 727 / 238 / 9,377 | |

generation_config.json, verbatim (VERIFIED):
```json
{"bos_token_id": 151643, "do_sample": true, "eos_token_id": [151645, 151643],
 "pad_token_id": 151643, "temperature": 0.7, "top_k": 20, "top_p": 0.8,
 "transformers_version": "4.51.0"}
```
- **`do_sample: true` is the default.** For greedy decoding, set `do_sample=False` explicitly. In llama.cpp, set `temperature=0`.

config.json, VERIFIED:
- `max_position_embeddings: 262144`, `rope_theta: 5000000`, `rope_scaling: null`.
- 36 layers, hidden size 2560, 32 query heads, 8 KV heads, `head_dim` 128, `tie_word_embeddings: true`, `torch_dtype: bfloat16`, `vocab_size: 151936`.
- tokenizer_config: `model_max_length: 1010000`, `eos_token: <|im_end|>`, `pad_token: <|endoftext|>`, `add_bos_token: false`.

Chat template (tokenizer_config.json, current revision), VERIFIED:
- Plain ChatML with **no default system prompt**. A system turn is emitted only if `messages[0].role == 'system'`.
- The generation prompt is `<|im_start|>assistant\n`, with no `<think>` block.
- The current template has **no `<think>` or `reasoning_content` handling at all**.
- Rendered single-turn prompt: `<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n`.

README, VERIFIED:
- "This model supports only non-thinking mode and does not generate `<think></think>` blocks in its output. Meanwhile, specifying `enable_thinking=False` is no longer required."
- Context length: "262,144 natively".
- Best Practices: "`Temperature=0.7`, `TopP=0.8`, `TopK=20`, and `MinP=0`". `presence_penalty` 0–2 is optional, to reduce repetition.
- Recommended output length: 16,384 tokens.
- OOM advice: reduce context to, for example, 32,768.

### 1e. Q4_K_M GGUF of Qwen3-4B-Instruct-2507

There is no official Qwen GGUF repo. https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507-GGUF returns HTTP 401, which the Hub returns for repos that do not exist.

| | unsloth/Qwen3-4B-Instruct-2507-GGUF | bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF |
|---|---|---|
| repo sha | **`a06e946bb6b655725eafa393f4a9745d460374c9`** (2025-08-20) | **`ae44f08e1392f39c0e474af10c3ff8355c8b6688`** (2025-08-06) |
| filename | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | `Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| bytes | 2,497,281,120 | 2,497,280,736 |
| LFS sha256 | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` | `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e` |
| quant method | "Unsloth Dynamic 2.0" (README); repo has `imatrix_unsloth.gguf_file` | imatrix, llama.cpp release b6096 (README) |
| downloads / likes (API, 2026-12-16) | 1,590,091 / 236 | 215,329 / 30 |
| GGUF metadata context_length | 262144 | 262144 |
| license | apache-2.0 | (none in card metadata; base model is apache-2.0) |

Recommendation: use **unsloth** as the primary GGUF. It is far more widely used and has an explicit license field. Use bartowski as a cross-check. Both are imatrix quants of the same size. No public quality comparison between these two specific Q4_K_M files was found, so the choice is a judgement call (UNVERIFIED claim of superiority).

Caveats, VERIFIED by diffing the GGUF metadata `chat_template` against the official template:
1. **Both GGUFs embed the older chat template.** They were built before the official 2025-09-17 tokenizer_config update. The embedded template still contains `<think>`/`reasoning_content` handling for assistant turns in history.
   - For single-turn `[system?, user]` + `add_generation_prompt` inputs, the rendered prompt is identical to the official template (INFERRED from the diff: only the assistant-history branch differs).
   - For reproducibility, render the ChatML prompt yourself, or use `chat_format="chatml"`.
2. unsloth's `params` file, https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/raw/main/params, sets `temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, repeat_penalty 1.0` and stop tokens `<|im_start|>`, `<|im_end|>`.
   - **These sampling values differ from Qwen's official 0.7 / 0.8 / 20 / 0.**
   - This only matters for Ollama-style consumers. llama-cpp-python does not read this file.

### 1f. HuggingFaceTB/SmolLM3-3B and ggml-org/SmolLM3-3B-GGUF

HuggingFaceTB/SmolLM3-3B (https://huggingface.co/api/models/HuggingFaceTB/SmolLM3-3B?blobs=true):
- **Revision sha: `fcdab600285a1a9288ed2b08a38e2499bb9cca79`**, dated **2026-12-15**: "Keep the generation prompt out of the `{% generation %}` markers (#60)". This is a chat-template-only change made yesterday.
- The previous sha was `a07cc9a04f16…` (2025-09-10). Pin the sha.
- License apache-2.0. VERIFIED.

| file | bytes | LFS sha256 |
|---|---|---|
| model-00001-of-00002.safetensors | 4,966,315,264 | e5eed4113a925264c33e3cdf76cd9f547c06a207ef2270914a7274a2bf685ffd |
| model-00002-of-00002.safetensors | 1,183,919,744 | 6c3ad90646457295723e4da5ee8afac47006e20407b122df5174693dd8d68a43 |
| tokenizer.json | 17,208,819 | 7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005 |
| chat_template.jinja | 5,572 | |

Config and generation facts, VERIFIED:
- config: `max_position_embeddings: 65536`, `rope_theta: 5e6`, `no_rope_layer_interval: 4`, 36 layers, `vocab_size: 128256`, bf16.
- generation_config: `temperature 0.6, top_p 0.95, do_sample true`, `eos_token_id 128012`.
- tokenizer_config: `model_max_length: 131072`, `eos_token: <|im_end|>`.
- README: "Trained on 64k context and supports up to **128k tokens** using YARN extrapolation". It recommends `temperature=0.6` and `top_p=0.95`.

Chat template, VERIFIED:
- Thinking is **on by default** (`enable_thinking` defaults to true).
- To turn thinking off, pass `enable_thinking=False`, or put `/no_think` in the system message. The system-message flag overrides the kwarg.
- In no-think mode, the generation prompt is `<|im_start|>assistant\n<think>\n\n</think>\n`.
- **Reproducibility hazard:** the default system header injects `"Today Date: " ~ strftime_now("%d %B %Y")`. **The prompt therefore changes daily.**
  - Including `/system_override` in the system message skips the metadata header.
  - llama-cpp-python's Jinja2ChatFormatter supplies `strftime_now`, so the date is injected there too.

ggml-org/SmolLM3-3B-GGUF (https://huggingface.co/api/models/ggml-org/SmolLM3-3B-GGUF?blobs=true), VERIFIED:
- **Repo sha: `4965cb60b150737b68a0408c36aeefb65078f894`** (2025-07-08).
- **`SmolLM3-Q4_K_M.gguf`**: 1,915,305,312 bytes, sha256 **`8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e`**.
- GGUF metadata: architecture `smollm3`, context_length 65536.
- The README says "To enable thinking, you need to specify `--jinja`".
- The GGUF was built 2025-07-08, so its embedded template predates the 2026-12-15 change. INFERRED; the embedded template text was not diffed.

---

## 2. MiniCheck official inference (flan-t5-large)

- Repo: https://github.com/Liyan06/MiniCheck, **commit `b58b9fa69acbd1015ec970fa65dd752413a053d2`** (2025-08-27). License Apache-2.0 (LICENSE file). VERIFIED.
- Files:
  - https://raw.githubusercontent.com/Liyan06/MiniCheck/b58b9fa69acbd1015ec970fa65dd752413a053d2/minicheck/inference.py
  - https://raw.githubusercontent.com/Liyan06/MiniCheck/b58b9fa69acbd1015ec970fa65dd752413a053d2/minicheck/minicheck.py
- The header says "Adapt code from https://github.com/yuh-zha/AlignScore". Dependencies: torch, transformers, datasets, nltk, pandas, numpy, openai.

**Input string format**, VERIFIED (inference.py L233, L240–246). It is **not** "premise: … hypothesis: …". The doc chunk and claim are joined with the T5 EOS token, and `predict: ` is prefixed:
```python
original_text = [self.tokenizer.eos_token.join([one_doc, one_claim]) for one_doc, one_claim in zip(doc, claim)]
...
model_inputs = self.tokenizer(
    ['predict: ' + text for text in mini_batch],
    max_length=self.max_model_len, truncation=True, padding=True, return_tensors="pt")
```
- The literal input is `"predict: " + doc_chunk + "</s>" + claim`. The tokenizer then appends its own `</s>`.
- Truncation is right-side, `longest_first`, from tokenizer_config.

**Support probability**, VERIFIED (L197–205, L216–218). The model runs a single decoder step from `decoder_input_ids = 0` (pad). A 2-way softmax is taken over the logits of token ids 3 and 209:
```python
decoder_input_ids = torch.zeros((mini_batch_input['input_ids'].size(0), 1), dtype=torch.long).to(self.model.device)
outputs = self.model(input_ids=..., attention_mask=..., decoder_input_ids=decoder_input_ids)
logits = outputs.logits.squeeze(1)
# 3 for no support and 209 for support
label_logits = logits[:, torch.tensor([3, 209])].cpu()
label_probs = torch.nn.functional.softmax(label_logits, dim=-1)
...
support_prob_per_chunk = label_probs[:, 1].cpu().numpy()
max_support_prob = label_probs[:, 1].max().item()
```
- `P(support) = softmax([logit_3, logit_209])[1]`. From the vocab: id 3 = `▁`, id 209 = `▁1`.
- The final label is `1 if prob > 0.5 else 0` (minicheck.py L151).

**Max input length**, VERIFIED (L43–44):
- `self.max_model_len=2048 if max_model_len is None else max_model_len`, measured in tokens.
- `self.max_output_length = 256`, which is unused in scoring.

**Chunking**, VERIFIED (L102–121, L139–143; minicheck.py L145–148). The document is **sentence-split** with NLTK `sent_tokenize` on each newline-separated block (`sent_tokenize_with_newlines`, L17–26). It requires the NLTK `punkt` (or `punkt_tab`) data, which is a dependency but not pinned (UNVERIFIED which one is used).

Sentences are then greedily packed into chunks of about `chunk_size` **whitespace words** for flan-t5. RoBERTa and DeBERTa count tokenizer tokens instead.
```python
# "For flan-t5, we split using the white space; For roberta and deberta, we split using the tokenization."
sentence_word_count = len(sentence.split())
if current_word_count + sentence_word_count > n:
    yield ' '.join(current_chunk)
```
- Default `chunk_size`: `self.model.chunk_size = 500 if self.model.model_name == 'flan-t5-large' else 400`. That is 500 words for flan-t5 and 400 tokens for RoBERTa and DeBERTa.
- There is no overlap between chunks.
- Post-processing: `chunk.replace(" \n ", '\n').strip()`, and empty chunks are dropped.
- **The claim is not split.** The docstring says users should split multi-sentence claims beforehand.

**Aggregation**: the **max** over chunks of P(support), from "Standard aggregation (max) over chunks of doc". VERIFIED.

**dtype**: for flan-t5, `AutoModelForSeq2SeqLM.from_pretrained(ckpt, cache_dir=cache_dir, device_map="auto")` is called with **no dtype argument**. It therefore loads in fp32 by default, and the checkpoint's `torch_dtype` is float32.
- The `compute_capability[0] >= 8 → torch.bfloat16`, else `float16`, logic exists only in `LLMCheck`, at L307–322. That class serves Bespoke-MiniCheck-7B and Granite-Guardian through vLLM.
- **So "bf16 when capability >= 8" does not apply to the flan-t5 path in the official code.** Running flan-t5 in bf16 would be our own deviation. Whether it changes scores was not checked (UNVERIFIED).

Batch size: `batch_size=16` default (minicheck.py L9).

---

## 3. VeriScore claim extraction

- Repo: https://github.com/Yixiao-Song/VeriScore, **commit `8714bca27b944b9659d6a966cdb92fb6fff8f72d`** (2025-12-17). **License: Apache-2.0** (GitHub API license field). VERIFIED.
- Files:
  - `prompt/extraction_non_qa_template.txt` (13,817 B). Byte-identical to `prompt/non_qa_template.txt`.
  - `prompt/extraction_qa_template.txt` (12,734 B). Byte-identical to `prompt/qa_template.txt`.
  - `prompt/extraction_alpaca_template.txt` (2,154 B). Used for the fine-tuned extractor.
  - `veriscore/claim_extractor.py`.
- Raw base URL: https://raw.githubusercontent.com/Yixiao-Song/VeriScore/8714bca27b944b9659d6a966cdb92fb6fff8f72d/

**Non-QA instruction**, shortened and VERIFIED:
> "You are trying to verify how factual a piece of text is. To do so, you need to break down a sentence and extract as many fine-grained facts mentioned in the sentence as possible. Each of these fine-grained facts should be verifiable against reliable external world knowledge (e.g., via Wikipedia). Any story, personal experiences, hypotheticals (e.g., "would be" or subjunctive), subjective statements (e.g., opinions), suggestions, advice, instructions, and other such content should not be included in the list. … Each fact should also be describing either one single event … or single state … with necessary time and location information. Quotations should be extracted verbatim with the source when available. Listed references should be ignored.
>
> Extract fine-grained facts from the sentence marked between <SOS> and <EOS>. You should focus on the named entities and numbers in the sentence … Other sentences are only context for you to recover pronouns, definite phrases … Each fact should be understandable on its own … all entities must be referred to by name but not pronoun. … Keep each fact to one sentence with zero or at most one embedded clause. You do not need to justify what you extract.
>
> If there is no verifiable fact in the sentence, please write "No verifiable claim."
>
> Here are some examples:"

The QA variant adds "Do not extract claims from the question. The question and other sentences are only context…" and "you need to always related the extracted claims to the question" (sic).

**Demo structure and counts**, VERIFIED by counting `Facts:` blocks and `<SOS>` markers:
- Non-QA: **14 demos**, 2 of which answer "No verifiable claim.". Format:
  `Text: {ctx} <SOS>{sent}<EOS> {ctx}\nSentence to be focused on: {sent}\nFacts:\n- fact\n- fact`
  The template ends with:
  `Extract *verifiable atomic* facts.\n\nText: {snippet}\nSentence to be focused on: {sentence}\nFacts:`
- QA: **10 demos**, 3 of which answer "No verifiable claim.". Format:
  `Question: …\nResponse: … <SOS>…<EOS> …\nSentence to be focused on: …\nFacts:\n- …`
  The template ends with:
  `Extract *verifiable atomic* fact.\n\n{snippet}\nSentence to be focused on: {sentence}\nFacts:`
  The QA snippet already contains the "Question:/Response:" prefix.

**Snippet construction** in claim_extractor.py (prompting path, L57–68 and L121–125), VERIFIED:
- Sentences come from spaCy `en_core_web_sm`, via `[x.text.strip() for x in self.spacy_nlp(text).sents]`.
- Non-QA: `context1 = sentences[i-3:i]`, `context2 = sentences[i+1:i+2]`, and `snippet = f"{context1} <SOS>{sent}<EOS> {context2}"`. If there are more than 5 sentences, the lead sentence is prepended.
- QA: `snippet = f"Question: {question}\nResponse: {context1} <SOS>{sent}<EOS> {context2}"`.
- One LLM call is made per sentence.
- Call settings: system message "You are a helpful assistant who can extract verifiable atomic claims from a piece of text. Each atomic fact should be verifiable against reliable external world knowledge (e.g., via Wikipedia)", with `max_tokens=1000, temperature=0`.

**Output parsing** (L194–201), VERIFIED:
```python
if not response or "No verifiable claim." in response:
    return None, prompt_tok_cnt, response_tok_cnt
else:
    claims = [x.strip().replace("- ", "") for x in response.split("\n")]
    claims = [regex.sub(r"^\d+\.?\s", "", x) for x in claims]
```
- Note: `.replace("- ", "")` removes **every** occurrence of "- ", not just the leading bullet. It can corrupt claims that contain " - ".
- A substring match on "No verifiable claim." discards the **whole** response.
- Lines starting with "Note:" and empty lines are dropped. Claims are deduplicated across the response.

**Fine-tuned path**: uses the Alpaca template (`### Instruction: … ### Input: {} ### Response: {}`) with unsloth 4-bit, `max_seq_length=1024`, `max_new_tokens=1000`.
- **The whole response** is the input, with only the target sentence wrapped in `<SOS>…<EOS>`.
- Output is split on `\n`, with no "- " stripping.

---

## 4. llama-cpp-python

- **Current version: 0.3.38**, uploaded to PyPI 2026-11-23. License MIT. requires_python >= 3.8. Source: https://pypi.org/pypi/llama-cpp-python/json. VERIFIED.
- GitHub main is at c4efd1b38fdf97a6c6c132ae5fa8c80f6bfbd400 (2026-12-06). The vendored llama.cpp at tag v0.3.38 is commit `f5e6915c28f10330885fcb9243a93ae98d3115ab`.
- Sources:
  - https://raw.githubusercontent.com/abetlen/llama-cpp-python/v0.3.38/llama_cpp/llama.py
  - https://raw.githubusercontent.com/abetlen/llama-cpp-python/v0.3.38/llama_cpp/llama_chat_format.py
  - https://raw.githubusercontent.com/abetlen/llama-cpp-python/v0.3.38/README.md

`Llama.__init__` parameters (llama.py L65–119, with docstrings at L151–192), VERIFIED:

| param | default | doc |
|---|---|---|
| `n_gpu_layers` | 0 | "-1, all layers are offloaded" |
| `seed` | `LLAMA_DEFAULT_SEED` (= 0xFFFFFFFF) | "RNG seed, -1 for random" |
| `n_ctx` | 512 | "0 = from model" |
| `n_batch` | 512 | |
| `flash_attn` | `False` (bool) | mapped to `LLAMA_FLASH_ATTN_TYPE_ENABLED` / `_DISABLED`; AUTO (-1) is not exposed through the bool |
| `type_k`, `type_v` | None | "KV cache data type for K/V (default: f16)". Integer ggml type: `GGML_TYPE_F16=1`, `GGML_TYPE_Q8_0=8`, `GGML_TYPE_Q4_0=2` (llama_cpp.py) |
| `offload_kqv` | True | |
| `logits_all` | False | "Must be True for completion to return logprobs" |
| `chat_format` / `chat_handler` | None | if None, uses the GGUF `tokenizer.chat_template` through Jinja2ChatFormatter |

**Greedy decoding** (sampler construction, L762–765), VERIFIED:
```python
if temp < 0.0:
    sampler.add_dist(self._seed)
elif temp == 0.0:
    sampler.add_greedy()
```
- `temperature=0.0` gives a pure greedy (argmax) sampler. top_k, top_p, and min_p are then not applied, and the seed is irrelevant.
- `top_k=1` with temp > 0 is also effectively greedy, but goes through the dist sampler.
- Defaults are not greedy:
  - `create_chat_completion`: temperature 0.2, top_p 0.95, top_k 40, min_p 0.05.
  - `create_completion`: temperature 0.8.
- **Set `temperature=0.0` explicitly.**
- Bitwise determinism across GPU, batch, or `n_batch` changes is not guaranteed by llama.cpp (UNVERIFIED for this build). Fix `n_ctx`, `n_batch`, `n_gpu_layers`, `flash_attn`, and `type_k`/`type_v` per run.

**JSON / grammar**, VERIFIED (README "JSON and JSON Schema Mode"; llama_chat_format.py L1017–1029, L672):
```python
response_format={"type": "json_object", "schema": {...}}
```
- `_grammar_for_response_format` returns `None` unless `response_format["type"] == "json_object"`. **The OpenAI-style `{"type": "json_schema", "json_schema": {...}}` is NOT handled by the high-level chat handler: no grammar is applied.**
- If schema-to-grammar conversion fails, it **silently falls back to generic JSON GBNF** (`fallback_to_json=True`).
- Alternative: pass `grammar=LlamaGrammar.from_json_schema(json.dumps(schema))` directly.
- Chat template rendering uses jinja2 `ImmutableSandboxedEnvironment`. It provides `strftime_now` and `raise_exception`, and forwards `**kwargs` to `render`. Whether `create_chat_completion` forwards `enable_thinking` to the template was not confirmed (UNVERIFIED). For SmolLM3, use `/no_think` in the system message.

---

## 5. spaCy en_core_web_sm 3.8.0

Source: https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0 (GitHub API). Published 2024-09-30. 3.8.0 is the latest en_core_web_sm tag; the previous tag is 3.7.1. VERIFIED.
- Wheel `en_core_web_sm-3.8.0-py3-none-any.whl`: 12,806,118 bytes, sha256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85`.
- tar.gz: 12,806,159 bytes, sha256 `14a2f31bc476af87019819ea8c9948fabdfd473a442edd6b1cba62bf0c2c0f55`.
- "Model size: 12 MB". **License: MIT.** Requires spaCy `>=3.8.0,<3.9.0`. The current spaCy on PyPI is 3.8.21.
- **Components:** tok2vec, tagger, parser, **senter**, attribute_ruler, lemmatizer, ner.
- **Default pipeline:** tok2vec, tagger, parser, attribute_ruler, lemmatizer, ner. **`senter` is shipped but disabled by default**, so `doc.sents` comes from the **dependency parser** by default.
- To use senter instead (faster, slightly different boundaries): `spacy.load("en_core_web_sm", exclude=["parser"]); nlp.enable_pipe("senter")`. INFERRED from standard spaCy usage, not re-checked in docs today.
- VeriScore uses the default (parser-based) segmentation via `spacy.load('en_core_web_sm')`.

---

## 6. DeBERTa-v3 tokenizer

- **It is SentencePiece-based.** `spm.model` (sha256 c679fbf9…86fd, identical in the base and large repos) parses as a SentencePiece ModelProto with:
  - `trainer_spec.model_type = 1` (**Unigram**),
  - `vocab_size = 128000`,
  - **`byte_fallback = true`**.
  VERIFIED by parsing the protobuf locally.
- Both MoritzLaurer repos **ship a pre-converted `tokenizer.json`**: Unigram, unk_id 3, 128,000 pieces, pair template `[CLS] A [SEP] B [SEP]`. The fast tokenizer therefore loads without a sentencepiece-to-fast conversion.
  - large: `byte_fallback` key absent.
  - base: `"byte_fallback": false`.
- **Known issue**, from transformers v4.57.1 `convert_slow_tokenizer.py` L563–569: when the fast tokenizer is converted from spm, transformers warns:
  > "The sentencepiece tokenizer that you are converting to a fast tokenizer uses the byte fallback option which is not implemented in the fast tokenizers. In practice this means that the fast version of the tokenizer can produce unknown tokens whereas the sentencepiece version would have converted these unknown tokens into a sequence of byte tokens."
  - Consequence: the fast tokenizer maps out-of-vocabulary characters to `[UNK]`, where the slow tokenizer would have produced byte pieces. The two tokenizers can differ on rare Unicode.
  - The NLI models were fine-tuned by the card author with some tokenizer; which one is UNVERIFIED.
- **transformers v5** (current PyPI 5.27.1): `models/deberta_v2/tokenization_deberta_v2.py` defines `DebertaV2Tokenizer(TokenizersBackend)`, "backed by HuggingFace's *tokenizers* library … Based on Unigram". It loads `tokenizer.json` when present. There is no separate slow `DebertaV2TokenizerFast` file in v5.
  - Converting from `spm.model` (for example, if tokenizer.json is missing) requires `sentencepiece` and `protobuf` (`SentencePieceExtractor`: `requires_backends(self, "sentencepiece")`, `requires_backends(self, "protobuf")`).
  - **tiktoken is not involved.**
- Practical rule: install `sentencepiece` and `protobuf` anyway, as the base card recommends. Load at a pinned revision so the shipped tokenizer.json is used. Log `tokenizer.is_fast` and the `[UNK]` rate on the evaluation data.
- DeBERTa config has `type_vocab_size: 0`, so `token_type_ids` from the tokenizer do not feed a segment embedding.

---

## Open items (UNVERIFIED)

- Whether running MiniCheck-Flan-T5 in bf16 changes scores relative to the official fp32 path.
- The NLTK punkt resource version used by MiniCheck.
- Bitwise determinism of llama.cpp greedy decoding across hardware and batch settings.
- Whether llama-cpp-python `create_chat_completion` forwards template kwargs such as `enable_thinking`.
- The ggml-org SmolLM3 GGUF embedded chat template text was not diffed.
- Q4_K_M quality comparison between unsloth and bartowski.
