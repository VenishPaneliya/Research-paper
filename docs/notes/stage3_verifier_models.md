# Stage 3: Verifier / NLI model verification

Checked on 2026-12-16. The sources are Hugging Face model cards (`/raw/main/README.md`), `config.json` and `tokenizer_config.json` (`/raw/main/...`), the HF API (`/api/models/<id>?blobs=true`, which gives the file list with byte sizes and the safetensors parameter count), the official GitHub repos (MiniCheck, FactCG, AlignScore), the arXiv HTML of the MiniCheck and FactCG papers, and the official LLM-AggreFact leaderboard (https://llm-aggrefact.github.io/, numbers read from the page's embedded data). No weights were downloaded.

Conventions used below:
- **Params**: "ST" means the parameter count reported by the HF API `safetensors.parameters`, which is exact. "bin/4" means the size of the fp32 `pytorch_model.bin` in bytes divided by 4. That is a derived figure and is approximate, because the file also holds a few buffers.
- **VRAM (fp16/bf16, weights only)**: params × 2 bytes. This is a theoretical floor. Activations, the CUDA context (about 0.3–0.5 GB) and batch size come on top. It has not been measured.
- **LLM-AggreFact numbers** are balanced accuracy (BAcc) taken from the official leaderboard data. The leaderboard shows an "Average" for some models. For the others I computed the mean over its 11 datasets. Where the leaderboard shows an average, it matched my computed mean (75.6, 75.0, 77.4, 76.5).
- **UNVERIFIED** marks anything I could not confirm from an official source.

---

## 0. Hardware: RTX 2050 (laptop), bf16 support

- **Checked on the actual machine** with `nvidia-smi --query-gpu=name,compute_cap,memory.total`. The result is `NVIDIA GeForce RTX 2050, 8.6, 4096 MiB` (driver 621.24).
- Compute capability **8.6**. NVIDIA's CUDA compute-capability page (https://developer.nvidia.com/cuda-gpus) lists CC 8.6 for the Ampere GeForce RTX 30-series and RTX A-series. The page does not list the RTX 2050 by name, but the device reports CC 8.6, so it is an Ampere-generation part despite the "20" name.
  - **UNVERIFIED from an NVIDIA page**: that the die is GA107. TechPowerUp's page title mentions GA107, but its body was behind a bot check. A CC 8.6 Ampere part is consistent with GA107.
- **bf16**: supported in hardware on CC ≥ 8.0. The official MiniCheck code uses exactly this rule: `minicheck/inference.py` picks `torch.bfloat16` when compute capability ≥ 8.0 and otherwise falls back to fp16 with the message "GPU compute capability < 8.0. Using float16". PyTorch is not installed in the base env, so `torch.cuda.is_bf16_supported()` has not been run yet. **Action:** run it in the project env.
- 4096 MiB total. Every encoder model below (≤ 0.8 B parameters) fits in bf16. No 7–8 B checker fits, even at 4 bits, once the KV cache is added.

---

## 1. Candidate table (verified specs)

| # | Checkpoint ID | License (HF tag, verbatim) | Params | Arch / max input | Output labels (config `id2label`) | Weights VRAM bf16 (theor.) |
|---|---|---|---|---|---|---|
| 1 | `lytang/MiniCheck-Flan-T5-Large` | `mit` | ≈783 M (bin/4: 3,132,786,242 B). The card says "0.8B" and the MiniCheck docstring says "770M". | T5ForConditionalGeneration, `n_positions` 512, tokenizer `model_max_length` 512. The official code uses `max_model_len=2048` (T5 relative positions) with 500-word doc chunks. | Generative. The card says "binary label - 1 for supported and 0 for unsupported". | ≈1.57 GB |
| 2 | `lytang/MiniCheck-RoBERTa-Large` | `mit` | ≈355 M (bin/4: 1,421,577,710 B) | RobertaForSequenceClassification, `max_position_embeddings` 514. Code uses max 512 and 400-token chunks. | `{0:'0', 1:'1'}`, where 1 = supported | ≈0.71 GB |
| 3 | `lytang/MiniCheck-DeBERTa-v3-Large` | `mit` | ≈435 M (bin/4: 1,740,386,738 B) | DebertaV2ForSequenceClassification, `max_position_embeddings` 512 (relative attention). Code uses max 2048 and 400-token chunks. | `{0:'0', 1:'1'}`, where 1 = supported | ≈0.87 GB |
| 4 | `bespokelabs/Bespoke-MiniCheck-7B` | **No HF license tag.** The card body says: "This work is licensed under CC BY-NC 4.0". | 7,737,757,696 (ST, BF16) | InternLM2ForCausalLM (`trust_remote_code`), `max_position_embeddings` 32768, 32k chunk | Generative yes/no → {0,1} | ≈15.5 GB. At 4 bits the weights alone are ≈3.9 GB, so it is **not feasible** on 4 GB. |
| 5 | `yzha/AlignScore` (files `AlignScore-base.ckpt`, `AlignScore-large.ckpt`) | `mit` | base 125 M, large 355 M (from the GitHub README; the .ckpt files are 1.97 GB and 4.90 GB because they are Lightning checkpoints) | RoBERTa-base / RoBERTa-large, 512. Uses about 350-token context chunks and splits the claim into sentences. | Three heads. The README says "`nli` and `bin` refer to the 3-way and binary classification head", plus a regression head. Default mode is `nli_sp`. | base ≈0.25 GB, large ≈0.71 GB |
| 6 | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | `mit` | 435,064,835 (ST; stored as F16) | DebertaV2ForSequenceClassification, `max_position_embeddings` 512, tokenizer `model_max_length` 512 | `{0:entailment, 1:neutral, 2:contradiction}` | ≈0.87 GB |
| 7 | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | `mit` | 184,424,451 (ST; F16) | DeBERTa-v3-base, 512 | `{0:entailment, 1:neutral, 2:contradiction}` | ≈0.37 GB |
| 8 | `cross-encoder/nli-deberta-v3-large` | `apache-2.0` | 435,064,835 (ST; F32) | DeBERTa-v3-large, 512 | `{0:contradiction, 1:entailment, 2:neutral}` (**different order**) | ≈0.87 GB |
| 9 | `cross-encoder/nli-deberta-v3-base` | `apache-2.0` | 184,424,451 (ST) | DeBERTa-v3-base, 512 | `{0:contradiction, 1:entailment, 2:neutral}` | ≈0.37 GB |
| 10 | `microsoft/deberta-large-mnli` | `mit` | ≈406 M (bin/4: 1,624,928,186 B) | DeBERTa v1 large, 512 | `{0:CONTRADICTION, 1:NEUTRAL, 2:ENTAILMENT}` | ≈0.81 GB |
| 11 | `tasksource/deberta-base-long-nli` | `apache-2.0` | 184,424,451 (ST) | DeBERTa-v3-base, `max_position_embeddings` **1280**. The card says "context length of 1280". | `{0:entailment, 1:neutral, 2:contradiction}` | ≈0.37 GB |
| 12 | `tasksource/ModernBERT-large-nli` | `apache-2.0` | 395,834,371 (ST) | ModernBertForSequenceClassification, `max_position_embeddings` **2048** in config (the ModernBERT base model supports 8192, but this checkpoint's config says 2048). `local_attention` 128. | `{0:entailment, 1:neutral, 2:contradiction}` | ≈0.79 GB |
| 13 | `tasksource/ModernBERT-base-nli` | `apache-2.0` | 149,607,171 (ST) | ModernBERT-base, config 2048 | `{0:entailment, 1:neutral, 2:contradiction}` | ≈0.30 GB |
| 14 | `dleemiller/ModernCE-large-nli` (new) | `mit` | 395,834,371 (ST) | ModernBERT-large, config 2048. The EttinX card's table says "8192". | `{0:contradiction, 1:entailment, 2:neutral}` | ≈0.79 GB |
| 15 | `dleemiller/EttinX-nli-s` (new, tiny) | `mit` | 68,408,835 (ST) | ModernBERT arch (Ettin-68m), `max_position_embeddings` 7999 | Generic `LABEL_0/1/2`. **Mapping to NLI classes not verified.** | ≈0.14 GB |
| 16 | `yaxili96/FactCG-DeBERTa-v3-Large` (NAACL 2025) | `mit` | 435,063,810 (ST, F32). There is also a 5.2 GB Lightning ckpt. | DeBERTa-v3-large, `max_position_embeddings` 512 (relative). The official code tokenizes with `max_length=2048` and uses 550-token chunks (paper §5.3). | Config has no `id2label`. Load with `num_labels=2`. The official code uses `softmax[:, 1]` as the support score. | ≈0.87 GB |
| 17 | `vectara/hallucination_evaluation_model` (HHEM-2.1-Open) | `apache-2.0` | 109,630,082 (ST, F32) | Custom `HHEMv2ForSequenceClassification` (`trust_remote_code`). The card YAML gives `base_model: google/flan-t5-base`. The card says "unlimited context length" (T5 relative positions); the tokenizer warns past 512. | `{0:hallucinated, 1:consistent}` | ≈0.22 GB |
| 18 | `KRLabsOrg/lettucedect-base-modernbert-en-v1` | `mit` | 149,606,402 (ST) | ModernBertForTokenClassification, 8192 | Token-level (supported/hallucinated) | ≈0.30 GB |
| 19 | `KRLabsOrg/lettucedect-large-modernbert-en-v1` | `mit` | 395,833,346 (ST) | ModernBERT-large token classifier, 8192 | Token-level | ≈0.79 GB |
| 20 | `KRLabsOrg/lettucedect-v2-mmbert-base` (new, 2026) | `apache-2.0` | 307,531,778 (ST) | mmBERT-base (ModernBERT arch), 8192. The card example uses `max_length=4096`. | `{0:supported, 1:hallucinated}` per token | ≈0.62 GB |
| 21 | `ibm-granite/granite-guardian-3.1-2b` | `apache-2.0` | 2,533,531,648 (ST, BF16) | GraniteForCausalLM, 131072 | Generative Yes/No (risk `groundedness`) | ≈5.07 GB (does not fit). 4-bit ≈1.3 GB (theoretical). |
| 22 | `ibm-granite/granite-guardian-3.2-3b-a800m` | `apache-2.0` | 3,298,793,472 total (ST, BF16). MoE; "a800m" in the name means about 800 M active (taken from the name, not checked in config). | GraniteMoeForCausalLM, 131072 | Generative Yes/No | ≈6.6 GB (does not fit). 4-bit ≈1.65 GB (theoretical). |
| — | `ibm-granite/granite-guardian-3.3-8b` (reference only) | `apache-2.0` | 8,170,864,640 (ST) | Granite 8B | Generative | ≈16.3 GB |

### fp16 numerical notes
- **T5 family (MiniCheck-Flan-T5-L, HHEM-2.1-Open, which is T5-based)**: fp16 overflow to inf is a known T5 problem. The official HF `modeling_t5.py` has an explicit fp16 workaround: `if hidden_states.dtype == torch.float16: clamp_value = torch.where(torch.isinf(hidden_states).any(), ...); hidden_states = torch.clamp(...)`. **Run these models in bf16 (supported on CC 8.6) or fp32, never fp16.** HHEM uses custom remote code, so whether that clamp applies to it is unverified. A third-party fp16 repack exists (`strangelab/hhem-2.1-open-fp16-storage`), but it is not official.
- **DeBERTa-v3**: MoritzLaurer trained with `fp16=True` (card) and ships F16 safetensors, so fp16 inference is expected to work. bf16 is still the safer default. Stability for long, chunked inputs is unverified, so do a quick parity check of fp32 against bf16 on about 200 pairs.
- **ModernBERT**: no fp16 issue is documented on the cards. The tasksource config sets `reference_compile: true`, so torch.compile may be attempted. On Windows, set `reference_compile=False` if it errors (unverified).

---

## 2. Training data (verbatim) and overlap risk with RAGTruth / LLM-AggreFact / FaithBench / TofuEval / ANAH

LLM-AggreFact has 11 datasets: AggreFact-CNN/XSum, TofuEval-MediaS/MeetB, WiCE, REVEAL, ClaimVerify, FactCheck-GPT, ExpertQA, LFQA, RAGTruth. The MiniCheck GitHub README confirms RAGTruth was added: "[2024/08] We includ one additional dataset RAGTruth ... to our benchmark." So **RAGTruth is a component of LLM-AggreFact**, and LLM-AggreFact-tuned thresholds touch RAGTruth.

| Model | Training data (verbatim / source) | Overlap risk |
|---|---|---|
| MiniCheck-FT5-L / -DeBERTa-L | Card: "fine tuned ... on the combination of 35K data: 21K ANLI data ... 14K synthetic data generated from scratch". Paper App. D: "In our C2D method, we choose around 400 claims from Wikipedia that have cited web articles Kamoi et al. (2023); Petroni et al. (2023) ... In our D2C method, we scraped around 300 Google News articles since November 2023". | **RAGTruth: none stated.** The card says LLM-AggreFact was "unseen by our models during training". Minor flag: the C2D seed claims cite Kamoi et al. (2023), the WiCE authors, so the source may be related to the WiCE subset. Instance-level overlap is **UNVERIFIED**. |
| MiniCheck-RoBERTa-L | Card: "fine tuned from the trained RoBERTA-Large model from AlignScore ... on 14K synthetic data". | Inherits AlignScore's 4.7 M mix (see AlignScore row). No RAGTruth. |
| Bespoke-MiniCheck-7B | Card: "21K ANLI examples ... 14K synthetically-generated examples ... the error types of the model in the benchmark data were not used, and the data sources were curated independent of the benchmark." | No RAGTruth stated. Low risk. Infeasible on this hardware anyway. |
| FactCG-DeBERTa-L | GitHub `train.sh`: stage 1 uses `anli_minicheck CG2C_hotpot_qa_rbt_mnli_failed CG2C_musique_minhop3_rbt_mnli_failed minicheck_c2d`; stage 2 uses `CG2C_doc minicheck_d2c`. Paper: "we use the same documents from its [MiniCheck's] D2C dataset to generate CG2C-Doc"; synthetic data generated with GPT-4o. | **No RAGTruth training data.** Caveats: (a) the paper says "we select the RAGTruth ... validation dataset from the LLM-AGGREFACT benchmark ... for analysis", i.e. it was used for design analysis, not for training. (b) Its "dynamic threshold" setting tunes thresholds on LLM-AggreFact validation sets. **Use the fixed threshold (0.5) or our own calibration on RAGTruth train only.** |
| AlignScore (base/large) | README: "trained on 4.7 million training examples from 7 well-established tasks (NLI, QA, paraphrasing, fact verification, information retrieval, semantic textual similarity and summarization)". | Predates RAGTruth (ACL 2023), so it cannot have trained on RAGTruth. The summarization-task data may share source *documents* (CNN/DM-type news) with AggreFact-CNN and RAGTruth-Summ. **UNVERIFIED.** |
| MoritzLaurer DeBERTa-v3-large-…-ling-wanli | Card: "fine-tuned on the MultiNLI, Fever-NLI, Adversarial-NLI (ANLI), LingNLI and WANLI datasets, which comprise 885 242 NLI hypothesis-premise pairs ... SNLI was explicitly excluded". | **Clean**: no hallucination-benchmark data. |
| MoritzLaurer DeBERTa-v3-base-mnli-fever-anli | Card: "trained on the MultiNLI, Fever-NLI and Adversarial-NLI (ANLI) datasets, which comprise 763 913 NLI hypothesis-premise pairs." | **Clean.** |
| cross-encoder/nli-deberta-v3-large / base | Card: "trained on the SNLI and MultiNLI datasets." | **Clean.** Weaker on ANLI: the ModernCE card's table gives ANLI r3 0.3758 for large, against 0.6400 for MoritzLaurer-large. |
| microsoft/deberta-large-mnli | MNLI fine-tune (per its name and card). | Clean. Old DeBERTa v1. |
| tasksource/deberta-base-long-nli | Card: "fine-tuned on tasksource for 250k steps. I oversampled long NLI tasks (ConTRoL, doc-nli)". The HF `datasets` list includes `tasksource/wice`, `tals/vitaminc`, `allenai/scifact_entailment`, `Dzeniks/hover`, `tasksource/doc-nli`, `truthful_qa`, `openai/summarize_from_feedback`. | **Overlap flag: WiCE** (an LLM-AggreFact subset; which split was used is unverified). doc-nli is built from news summarization data, so source documents may overlap with CNN/DM (UNVERIFIED). No RAGTruth. |
| tasksource/ModernBERT-large-nli / base | Card: "multi-task fine-tuned on tasksource NLI tasks, including MNLI, ANLI, SICK, WANLI, doc-nli, LingNLI, FOLIO, ..." The table also includes `hover-3way/nli`, `scifact_entailment`, `seahorse_summarization_evaluation`, `synthetic-retrieval-NLI/*`. | No RAGTruth, AggreFact, TofuEval, FaithBench or ANAH in the listed tasks. doc-nli and seahorse are a mild domain/source-doc flag (UNVERIFIED). |
| dleemiller/ModernCE-large-nli | Card: initialised "from ... `tasksource/ModernBERT-large-nli` ... trained it ... using the `sentence-transformers` AllNLI dataset". | Inherits tasksource. Otherwise clean. |
| HHEM-2.1-Open | **Training data not disclosed on the card.** The card reports evaluation on AggreFact-SOTA, RAGTruth-Summ and RAGTruth-QA. | **Overlap UNKNOWN, so treat it as risky.** Vectara is also behind FaithBench (UNVERIFIED here; check the FaithBench paper's authors). Do not use as a primary backbone. |
| LettuceDetect v1 (base/large) | Card: "**Training Dataset:** RagTruth". Reported results are on the RAGTruth test set (large: overall F1 79.22%). | **Trained on RAGTruth train.** Use only as a supervised reference system or upper bound, never as a "frozen zero-shot" backbone. |
| LettuceDetect v2 mmBERT-base | Card: datasets `KRLabsOrg/lettucedetect-code-hallucination`, `KRLabsOrg/lettucedetect-prose-hallucination`; "binary token classification on the unified code + prose benchmark". The test table includes `ragtruth` with n=2700. | Very likely includes RAGTruth train (the prose test split is RAGTruth). **Reference only.** |
| Granite Guardian 3.1-2b / 3.2-3b-a800m | Card: "trained on a combination of human annotated and synthetic data. Samples from hh-rlhf ... Additional synthetic data was used to supplement the training set to improve performance for ... hallucination". RAG risks are "evaluated on TRUE benchmarks." | No RAGTruth stated, but the hallucination synthetic data is undisclosed, so overlap is **UNKNOWN**. Also does not fit in 4 GB without 4-bit quantization. |

Note on RAGTruth sources: per the RAGTruth paper, QA comes from MS MARCO, data-to-text from Yelp and summarization from CNN/DM plus recent news. I recall this from the paper and did **not re-verify it this session**. Any model trained on CNN/DM-derived NLI (doc-nli, AlignScore summarization data) may have seen some RAGTruth-Summ *source articles*, but not RAGTruth responses or labels.

---

## 3. Reported LLM-AggreFact performance (official leaderboard, BAcc %)

Source: https://llm-aggrefact.github.io/ (embedded leaderboard data, read 2026-12-16).

| Model (leaderboard name) | Size | Avg (11 sets) | RAGTruth | TofuEval MediaS | TofuEval MeetB |
|---|---|---|---|---|---|
| Bespoke-Minicheck-7B | 7B | 77.4 | 84.0 | 76.0 | 78.3 |
| Granite Guardian 3.3 (8B) | 8B | 76.5 | 82.2 | 74.0 | 78.6 |
| **FactCG-DeBERTa-L** | 0.4B | **75.6** | **82.3** | 72.3 | 74.3 |
| **MiniCheck-Flan-T5-L** | 0.8B | **75.0** | 78.0 | 73.6 | 77.3 |
| MiniCheck-RoBERTa-L | 0.4B | 73.5 | 77.2 | 71.9 | 75.9 |
| MiniCheck-DeBERTa-L | 0.4B | 73.1 | 78.8 | 69.3 | 72.7 |
| HHEM-2.1-open | 0.1B | 71.8 | 69.9 | 67.2 | 71.0 |
| AlignScore | 0.4B | 70.5 | 71.7 | 69.2 | 72.6 |
| (ref) gpt-4o-2024-05-13 | – | 75.9 | 84.3 | 71.4 | 79.8 |

Not on the leaderboard: plain NLI models (MoritzLaurer, cross-encoder, tasksource, ModernCE), LettuceDetect and Granite Guardian 2B/3B.

Card-reported results:
- HHEM card: RAGTruth-Summ BAcc 64.42%, RAGTruth-QA BAcc 74.28%.
- LettuceDetect-large card: RAGTruth test overall F1 79.22%. This model was trained on RAGTruth.
- NLI accuracies:
  - MoritzLaurer-large: MNLI-m 0.912, ANLI test 0.702, ANLI r3 0.64, WANLI 0.77.
  - MoritzLaurer-base: MNLI-m 0.903, ANLI-all 0.579.
  - tasksource ModernBERT-large: MNLI 0.89, ANLI a1/a2/a3 0.72/0.54/0.55.
  - deberta-base-long-nli: ANLI a3 49.4, doc-nli 90.0.

FactCG's own README also reports a "dynamic threshold" setting, which tunes thresholds on LLM-AggreFact validation. Cite only the fixed-threshold or leaderboard numbers.

---

## 4. Recommendations

### PRIMARY 3-way NLI (faithfulness sentence→claim, coverage claims→sentence, R/S/C verification)
**`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`**
- It is the only top-tier 3-way NLI checkpoint whose card lists only clean NLI corpora: MNLI, FEVER-NLI, ANLI, LingNLI, WANLI. That means **zero** overlap with RAGTruth, LLM-AggreFact, FaithBench, TofuEval or ANAH.
- It has the strongest ANLI robustness among candidates. Third-party table on the ModernCE card: ANLI r3 0.640, against 0.4925 for tasksource ModernBERT-large and 0.3758 for cross-encoder large.
- MIT license. 435 M params. Weights are about 0.87 GB in bf16/fp16 and are already stored as F16.
- Label order is `0 entailment, 1 neutral, 2 contradiction`. Map the labels by `id2label`, never by index, because the cross-encoder and ModernCE checkpoints use a different order.
- Limit: 512 tokens, so RAGTruth contexts must be chunked. Use max-over-chunks for entailment and a separate aggregation for contradiction. Claim-to-sentence and sentence-to-claim pairs are short, so they fit easily.
- **Long-context ablation**: `tasksource/ModernBERT-large-nli` (Apache-2.0, 3-way, 2048 positions per config). It reduces chunking, but has weaker ANLI scores and a mild doc-nli source flag.

### PRIMARY grounded checker (V2 backbone)
**`yaxili96/FactCG-DeBERTa-v3-Large`** (NAACL 2025)
- It is the best ≤ 1 B model on the official LLM-AggreFact leaderboard: average 75.6, RAGTruth subset 82.3.
- Training data has no RAGTruth: ANLI subset + MiniCheck C2D/D2C + CG2C built from HotpotQA, MuSiQue and the D2C documents.
- MIT license. 435 M params, about 0.87 GB in bf16. It is a single encoder forward pass that outputs P(supported) = `softmax[:,1]`. Official inference uses 550-token chunks with max over chunks.
- Caveats:
  - Do **not** use its LLM-AggreFact "dynamic thresholds", because they are tuned on validation sets that include RAGTruth val.
  - Calibrate on RAGTruth *train* only.
  - It shares the DeBERTa-v3-large backbone with the primary NLI model, so their errors may be correlated.
- **Diversity alternative**: if the fusion study needs architecturally different backbones, use `lytang/MiniCheck-Flan-T5-Large` (average 75.0, RAGTruth 78.0, MIT, about 783 M params / 1.57 GB in bf16). It is an encoder-decoder, which gives diversity, and its training data has no RAGTruth. It **must run in bf16 or fp32, not fp16** (T5 overflow).

### LIGHTWEIGHT fallback (base size)
**`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`**
- 3-way, MIT, 184 M params, about 0.37 GB, same label order as the primary.
- Training data is clean (MNLI, FEVER-NLI, ANLI).
- It is the same model family as the primary, so it drops in directly for an "ablation by size".
- Do not use `tasksource/deberta-base-long-nli` as the fallback: its training mix includes WiCE, an LLM-AggreFact subset.
- For a binary grounded fallback, `vectara/hallucination_evaluation_model` (110 M) is the smallest, but its training data is undisclosed. Use it only as a secondary comparison and label it "training data unknown".

### Reference systems only (not frozen backbones)
- `KRLabsOrg/lettucedect-large-modernbert-en-v1` / `-base-` (trained on RAGTruth): a supervised upper-bound reference.
- `lettucedect-v2-mmbert-base`: likely trained with RAGTruth.
- Bespoke-MiniCheck-7B and Granite Guardian 3.3-8B / 4.1-8B: too big for 4 GB, and Bespoke is non-commercial. Cite their leaderboard numbers only.
- Granite Guardian 3.1-2b and 3.2-3b-a800m: Apache-2.0, but 5–6.6 GB in bf16. They need 4-bit quantization (≈1.3–1.65 GB theoretical, untested), and their hallucination training data is undisclosed.

### Open items to verify before Stage 4
1. Run `torch.cuda.is_bf16_supported()` in the project env.
2. Run a parity check of fp32 against bf16 on 200 pairs for each chosen model.
3. Confirm the label semantics of `dleemiller/EttinX-nli-*`, if used.
4. Confirm whether Vectara (HHEM's author) authored FaithBench.
5. Confirm the RAGTruth source corpora (MS MARCO / Yelp / CNN-DM + news) from the RAGTruth paper.
