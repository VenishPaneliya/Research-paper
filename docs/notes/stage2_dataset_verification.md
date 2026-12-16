# Stage 2 — Dataset verification for context-grounded, multi-granularity hallucination detection

Verified 2026-12-16. Sources: official paper (arXiv / ACL Anthology), official GitHub repositories, and official HuggingFace dataset cards only.

Provenance tags:
- **[computed]**: I counted it from the official raw file (RAGTruth `dataset/*.jsonl`, Factcheck-GPT `factcheck-GPT-benchmark.jsonl`, both fetched from raw.githubusercontent.com and parsed with a stdlib-only JSON script).
- **[paper]**, **[repo]**, **[card]**: stated by that source.
- **[derived]**: arithmetic on verified numbers.
- **unverified**: not confirmed.

Task setting: input = (context, LLM response). Targets are labels at three levels: response, sentence, and atomic claim.

---

## 0. Summary matrix

| Dataset | Context given to detector | Response | Sentence | Claim / span | Labels by | License | Splits |
|---|---|---|---|---|---|---|---|
| RAGTruth | yes (passages / news / Yelp JSON) | derived from spans | projectable from spans | **character spans** (4 types) | human (2 annotators + adjudicator) | MIT (repo) | train 15,090 / test 2,700 responses |
| Factcheck-Bench | **no** (open-domain; Google-retrieved evidence per claim) | yes | yes | yes (atomic claims) | human (expert, pairwise + 3rd) | Apache-2.0 (repo badge says "Code License"; data license not separately stated) | none (94 examples) |
| LLM-AggreFact | yes (doc per claim) | no | yes (most subsets: claim = 1 sentence) | atomic only for FactCheck-GPT | inherited human labels from 11 source sets | CC-BY-ND-4.0, gated, eval-only | dev 30,420 / test 29,320 |
| HaluEval (QA/summ.) | yes (knowledge / document) | yes (paired right vs hallucinated) | no | no | **synthetic** (ChatGPT generate + filter) | MIT | none |
| EnokiQA | yes (full Wikipedia article as evidence; answers generated closed-book) | derivable | yes (`hall_prob`) | yes (OIE triples + spans) | **automatic** (GPT-OSS-120B + Qwen3.5-9B NLI); 100-ex human check | CC BY-SA 4.0 | dev 1,995 / test 1,995 labeled; 19,594 unlabeled train |
| FaithBench | yes (source passage) | yes | no (span) | spans (Unwanted.Intrinsic / Extrinsic, Benign, Questionable) | human (11 annotators, 2–3 per batch) | LICENSE file present, type unverified | none; 660 samples |
| TofuEval | yes, but docs must be fetched from MediaSum / MeetingBank | derivable | **yes** (`sent_label`, error `type`, explanation) | no | human expert linguists | MIT-0 | dev / test by doc id |
| WiCE | yes (Wikipedia cited article sentences) | n/a (claims are Wikipedia sentences, not LLM output) | claim-level | sub-claims + non-supported tokens | human | LICENSE.md, type unverified | train / dev / test |
| REVEAL | yes (evidence passage per step) | yes (`answer_is_fully_attributable`) | yes (reasoning step) | no | human (majority over raters) | CC BY-ND 4.0, gated, eval-only | eval / open |
| ClaimVerify (Liu et al. 2023) | yes (cited webpages) | no | statement-level | no | human | MIT | verifiability judgments 8,834 / 1,106 / 1,097 |
| HaluBench (Lynx) | yes | yes (binary) | no | no | mixed: reused labels plus **GPT-4o perturbations** | CC-BY-NC-2.0 | test only, ~14.9k |
| FRANK | yes (CNN/DM, XSum article) | yes | **yes** (typology, 3 annotators) | no | human | MIT | valid 671 / test 1,575 summaries |
| ExpertQA | partial (URL / passage evidence per claim) | yes | claim ≈ sentence | atomic claims + FActScore (automatic) | human experts plus automatic | MIT | random / domain LFQA splits |
| Mu-SHROOM | **no grounding context to systems** (reference URL only in metadata) | n/a | n/a | character spans (soft/hard) | human | unverified | val / test (14 languages) |
| ANAH | yes (reference documents per topic) | derivable | **yes** (type + reference fragment + correction) | no | human-in-the-loop | Apache-2.0 | HF `train` (783 topic rows) |
| ANAH-v2 | yes (`question_document.jsonl`) | derivable | yes | no | **model annotator** (self-training) | Apache-2.0 (repo) | unverified |
| FELM | **no** (reference links, no context passage) | yes | segment-level | no | human | CC BY-NC-SA 4.0 | `test` only |

---

## 1. RAGTruth

**Source.** Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*, ACL 2024 (2024.acl-long.585; arXiv 2401.00396). Repo: github.com/ParticleMedia/RAGTruth.

**Access and license.** Public, MIT in the repo sidebar and LICENSE file [repo]. The underlying sources (MS MARCO, Yelp Open Dataset, CNN/DM) carry their own terms. Check Yelp's dataset terms before redistributing derived data (unverified).

**Files** [repo, computed]
- `dataset/response.jsonl`: 17,790 lines, about 21.5 MB. Fields: `id, source_id, model, temperature, labels, split, quality, response`.
- `dataset/source_info.jsonl`: 2,965 lines, about 15.1 MB. Fields: `source_id, task_type, source, source_info, prompt`. `source_info` is a string for Summary and a dict for QA and Data2txt.
- Each element of `labels` has `start, end, text, meta, label_type, implicit_true, due_to_null`. All 14,289 spans satisfy `response[start:end] == text` exactly [computed]. Offsets are therefore reliable character offsets.
- `quality` ∈ {good, incorrect_refusal, truncated} [computed].

**Split sizes** [computed]

| Split | Task | Source items | Responses | Hallucinated responses (any span) | Spans |
|---|---|---|---|---|---|
| train | QA | 839 | 5,034 | 1,564 | 2,692 |
| train | Data2txt | 883 | 5,298 | 3,675 | 8,236 |
| train | Summary | 793 | 4,758 | 1,482 | 1,828 |
| **train** | **all** | **2,515** | **15,090** | **6,721 (44.5%)** | 12,756 |
| test | QA | 150 | 900 | 160 | 235 |
| test | Data2txt | 150 | 900 | 579 | 1,054 |
| test | Summary | 150 | 900 | 204 | 244 |
| **test** | **all** | **450** | **2,700** | **943 (34.9%)** | 1,533 |
| total | | 2,965 | 17,790 | 7,664 (43.1%) | 14,289 |

- The totals match the README and paper: 2,965 items, 17,790 responses, 7,664 hallucinated responses, 14,289 spans. The paper states "450 test instances, 150 per task" [paper].
- Paper per-task rates: QA 29.1%, Data2txt 68.6%, CNN/DM 30.9%, Recent News 27.6% [paper].
- Every split is balanced across the 6 generators: 2,515 per model in train and 450 per model in test [computed].
- If spans flagged `implicit_true` are excluded, hallucinated responses fall to 6,116 (train) and 894 (test) [computed]. `implicit_true` spans: train 1,827, test 101. `due_to_null` spans: train 1,441, test 201 [computed]. **Choose and report a convention.**
- Quality flags: train has 120 incorrect_refusal and 28 truncated; test has 24 incorrect_refusal and 1 truncated. Test "good" = 2,675 [computed]. This equals the size of RT4CHART's RAGTruth-Enhance.

**Span label types** [paper, computed counts train/test]
- Evident Conflict: 4,705 / 619
- Subtle Conflict: 185 / 16
- Evident Baseless Info: 5,499 / 738
- Subtle Baseless Info: 2,367 / 160

Definitions [paper]:
- Evident Conflict: a direct contradiction of the source.
- Subtle Conflict: a meaning-altering departure from the source.
- Evident Baseless Info: fabricated, unsupported content.
- Subtle Baseless Info: inferred or subjective additions.

**Generators** [repo, paper]: GPT-3.5-turbo-0613, GPT-4-0613, Llama-2-7B/13B/70B-chat, Mistral-7B-Instruct. Each source item has 6 responses, one per model.

**Tasks and sources** [paper]
- QA: MS MARCO, three passages per question.
- Data2txt: Yelp Open Dataset businesses, structured fields plus up to three reviews.
- Summary: CNN/DM training set plus recent news.

**Annotation** [paper]
- Professional vendor annotators (bachelor's degree in English, Communications or a related field; $25/h), working in Label Studio.
- Two annotators per response, with a third reviewer for substantial disagreements.
- Agreement: 91.8% at response level, 78.8% at span level.
- A 2024/02 update added more spans and the `implicit_true` field [repo].

**Projection to sentences.**
- Spans are exact character offsets, so projection is deterministic once a fixed sentence splitter is chosen. A sentence is hallucinated if it overlaps any span.
- With a naive regex splitter on `[.!?]\s+`, **990 of 14,289 spans (6.9%) cross a sentence boundary** [computed]. These need an "any-overlap" rule, and the result depends on the splitter. Fix the splitter (e.g., spaCy or NLTK with version pinned) and release the projected labels.
- Data2txt outputs often contain lists and newlines, so splitter choice matters most there.
- There are no atomic-claim labels. Claim labels would require decomposition plus alignment of claims to spans (automatic, i.e. silver labels).

**Known label-quality issues (later work).**
- **RAGTruth++** (Kümmel 2025 / Blue Guardrails 2025; HF `blue-guardrails/ragtruth-plus-plus`)
  - Re-annotates 408 prompt–response pairs (QA and summarization subset). Spans increase from 86 to 865 [card, RT4CHART paper].
  - Single `train` split; `messages.csv` + spans CSV.
  - License not stated on card (unverified). The HF viewer errors with DatasetGenerationCastError [card].
- **RT4CHART** (Yu, Zhang, Lin, Briand, Muñoz; arXiv 2603.27752) re-annotated the RAGTruth eval split as **RAGTruth-Enhance**, 2,675 samples.
  - Method: an LLM auditor flagged 1,546 (~58%) cases, then two authors reviewed them, with disputes under 0.5% [paper].
  - It finds **1.68× more hallucination cases** and 3.1× more spans than the original labels [paper].
  - Release status: the paper says "Code and data will be made available upon acceptance". No URL is given, only a Zenodo toolkit DOI (10.5281/zenodo.19249142). **Treat RAGTruth-Enhance as not confirmed released.**
- **Implication.** The original RAGTruth test labels probably **under-label** hallucinations, so false-positive rates of detectors are inflated. Report results on both original RAGTruth and RAGTruth++ (408). Add RAGTruth-Enhance only if it is actually released.

**Suitability**
- Best available **human** response-level and span-level labels for context-grounded detection, with a real train split.
- Sentence level: deterministic projection, with the caveats above.
- Claim level: silver labels only.

**Overlap and leakage**
- LLM-AggreFact includes a RAGTruth subset (see §3).
- HaluBench includes 900 RAGTruth **test** QA samples (160 hallucinated) [Lynx paper].
- RAGTruth++ and RAGTruth-Enhance are subsets of the RAGTruth test split.
- Never train on any of these and evaluate on RAGTruth test.

---

## 2. Factcheck-Bench (Factcheck-GPT)

**Source.** Wang et al., *Factcheck-Bench: Fine-Grained Evaluation Benchmark for Automatic Fact-checkers*, Findings of EMNLP 2024, pp. 14199–14230 (2024.findings-emnlp.830; arXiv 2311.09000). Repo: github.com/yuxiaw/Factcheck-GPT.

**Access and license.** Public. Apache-2.0 in the repo LICENSE, but the README badge says "Code License", so the data license is not separately stated.

**File.** `factcheck-GPT-benchmark.jsonl`: 94 lines, about 2.75 MB [computed].
- Top-level fields: `prompt, response, revised_response, response_factuality, sentences`.
- Per-sentence fields: `text, decontext, sentence_factuality_label, revised_decontext, sentence_checkworthiness, most_importance_sentence, claims, claim_checkworthiness, if_automatic_evidence_enough_to_verify, human_evidence, auto_evidence, auto_evidence_url, stance_claim_autoEvid, if_claim_needs_edit, claims_factuality_label, revised_claims, usedEvidence_index_in_revision, if_most_important_claim`.

**Sizes and labels**

| Level | Count | Labels |
|---|---|---|
| Responses | 94 | `response_factuality`: False 68, True 24, NA 2 [computed] |
| Sentences | 311 (277 checkworthy) [paper, computed] | `sentence_factuality_label`: False 129, True 148, NA 34 [computed] |
| Atomic claims | 678 (661 checkworthy) [paper, computed] | `claims_factuality_label`: True 472, False 159, unknown 47 [computed] |
| Evidence | 3,305 pieces, 5 per checkworthy claim, retrieved via Google Search [paper] | stance labels (CP/PS/RE/IR) |

- Discrepancy: the paper's Table 2 reports 61 false responses, while the file has 68 False. The paper reports 30 undetermined claims, while the file has 47 "unknown". Report the file counts and note the mismatch.
- Collection [paper]: 94 (question, ChatGPT response) pairs filtered from 115. Questions came from Twitter-reported ChatGPT failures, in-house brainstorming, and Dolly-15k.
- Annotation [paper]: 10 in-house experts (master's and PhD students, postdocs, professors). Two annotators per example plus a third for hard cases; unresolvable cases were discarded. No kappa is reported.
- Splits: none.
- Companion "FactBench" (`Factbench.jsonl`, 4,835 examples) merges FacTool-KB, FELM-WK, and HaluEval [repo]. This creates overlap with FELM and HaluEval.

**Context availability.** **Not context-grounded.** Responses are open-domain and generated closed-book, and labels reflect world factuality. Per-claim evidence exists (auto-retrieved Google snippets plus human evidence for 277 sentences [computed]). A pseudo-context can be built by concatenating the evidence, but it is claim-specific and leaks the label-relevant evidence.

**Suitability.** The only dataset here with **human labels at all three levels** (response, sentence, atomic claim), but it is tiny (94/311/678). Use it only as a small out-of-domain evaluation set for cross-granularity consistency. It is not usable for training.

**Leakage.** Its claims appear in LLM-AggreFact's FactCheck-GPT subset (dev 1,537 / test 1,566 rows [paper Table 11]). Those row counts exceed 678 claims because AggreFact pairs each claim with retrieved evidence chunks; the exact pairing is unverified. Never tune on AggreFact-FactCheck-GPT and test on Factcheck-Bench.

---

## 3. LLM-AggreFact

**Source.** Tang, Laban, Durrett, *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*, EMNLP 2024 (arXiv 2404.10774). HF: `lytang/LLM-AggreFact`. Code: github.com/Liyan06/MiniCheck (Apache-2.0 for code). Leaderboard: llm-aggrefact.github.io.

**Access and license** [card]
- **CC-BY-ND-4.0** and **gated**: users must accept conditions.
- The card states: "Data in the benchmark should not be used in pretraining or fine-tuning any NLP models." Treat it as **evaluation-only**.
- The datasets-server API returned 401 because of the gating, so per-subset counts below come from the paper.

**Fields** [card]: `dataset, doc, claim, label` (1 = supported) and `contamination_identifier`.

**Totals** [card]: dev 30,420, test 29,320.

**Per-subset sizes** (paper Table 11, App. C.4; 10 original subsets)

| Subset | dev | test | % neg dev / test | Claim unit [paper App. C.1] |
|---|---|---|---|---|
| AggreFact-CNN | 459 | 558 | 13% / 10% | summary sentence |
| AggreFact-XSum | 777 | 558 | 49% / 49% | summary sentence |
| TofuEval-MediaS | 1,800 | 726 | 20% / 24% | summary sentence |
| TofuEval-MeetB | 1,607 | 772 | 18% / 19% | summary sentence |
| WiCE | 349 | 358 | 67% / 69% | Wikipedia claim sentence |
| REVEAL | 1,656 | 1,710 | 77% / 77% | reasoning-chain step |
| ClaimVerify | 1,093 | 1,088 | 25% / 27% | check-worthy response sentence |
| FactCheck-GPT | 1,537 | 1,566 | 83% / 76% | **atomic, decontextualised claim** |
| ExpertQA | 3,773 | 3,702 | 22% / 20% | response sentence |
| LFQA | 2,029 | 1,911 | 43% / 41% | response sentence |
| *Sum of 10 subsets* | *15,080* | *12,949* | | [derived] |
| **RAGTruth** (added 2024-08) | **15,340** | **16,371** | unverified | claims from RAGTruth responses; non-checkworthy removed [card] |

- RAGTruth subset sizes are **[derived]** as card total minus the 10-subset sum. They have not been confirmed directly.
- Per the card, part of RAGTruth's converted *train* data was randomly added to AggreFact **dev**. The 2024-08 card lists 11 subsets; its field table says "10 datasets", an inconsistency on the card itself.
- Claims are mostly **single sentences**, not atomic facts. The exception is FactCheck-GPT. The paper's decomposition and decontextualisation are separate experiments, not the released claims.
- Split construction for Reveal, FactCheck-GPT, ExpertQA and LFQA was a 50/50 random split. WiCE and ClaimVerify use the original authors' splits [paper].

**Leakage and overlap (critical)**
- AggreFact-RAGTruth contains RAGTruth content in both dev (including RAGTruth train data) and test. The mapping to RAGTruth test ids is unverified.
- If AggreFact-RAGTruth is used for calibration or tuning, RAGTruth test is contaminated. The reverse also holds.
- AggreFact-FactCheck-GPT duplicates Factcheck-Bench claims.
- TofuEval, WiCE, REVEAL, ClaimVerify and ExpertQA subsets duplicate the standalone datasets in §6.
- Use the `contamination_identifier` and text hashing to deduplicate.
- Popular off-the-shelf verifiers (MiniCheck, and others fine-tuned on ANLI plus synthetic data) are evaluated here. Bespoke-MiniCheck training data provenance is unverified.

**Suitability.** A good claim/sentence-level **evaluation** benchmark (balanced accuracy is standard). It must not be used for training (ND license plus card terms). It has no response-level labels and no shared response grouping in the released fields.

---

## 4. HaluEval

**Source.** Li et al., *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for LLMs*, EMNLP 2023. Repo: github.com/RUCAIBox/HaluEval. License: MIT [repo].

**Files** [repo]

| File | Size | Fields |
|---|---|---|
| `qa_data.json` | 10K, HotpotQA-based | `knowledge, question, right_answer, hallucinated_answer` |
| `dialogue_data.json` | 10K, OpenDialKG | `knowledge, dialogue_history, right_response, hallucinated_response` |
| `summarization_data.json` | 10K, CNN/DM | `document, right_summary, hallucinated_summary` |
| `general_data.json` | 5K human-annotated ChatGPT responses to Alpaca queries | `hallucination_label` Yes/No; **no context** |

**Construction** [repo]: ChatGPT generates hallucinated variants (one-pass or conversational), then ChatGPT filters to the "most plausible" one.

**Relevance.** QA-with-knowledge and summarization provide (context, response) pairs with binary response-level labels only. There are no sentence or claim labels and no splits.

**Problems** (my analysis, not claims from the HaluEval authors)
1. Negatives are **synthetic, single-generator** (ChatGPT) rewrites, not natural hallucinations, so there is a distribution shift from real RAG errors.
2. The paired construction (exactly one right and one hallucinated answer per item) gives a 50/50 prior and stylistic artifacts. Length, fluency and generator fingerprint differ between gold human answers (HotpotQA short spans / CNN/DM highlights) and ChatGPT-written hallucinations. Detectors can exploit these shortcuts.
3. The "right" answers are dataset gold answers, not LLM responses.
4. HaluBench and FactBench re-use HaluEval, which creates overlap.

Use it at most as a secondary response-level stress test, and do not use it for headline claims.

---

## 5. EnokiQA

**Source.** Rykov et al., *Enoki: Efficient Multi-Level Hallucination Detection*, arXiv 2609.00581. **Released**: HF `s-nlp/EnokiQA`; code at github.com/s-nlp/Enoki [paper, card].

**License**: CC BY-SA 4.0 [card]. Gating: none indicated [card].

**Size** [card, paper]
- dev 1,995 and test 1,995 labeled (3,990 total).
- 19,594 unlabeled training triples (question, answer, context) [paper].
- Dev and test are balanced over 7 generators (285 per model) and stratified by popularity tier.

**Fields** [card]
- Top level: `id, title, question, answer, context` (full Wikipedia article), `n_sentences, n_triplets, sentences`.
- Per sentence: `hall_prob`, `triples`.
- Per triple: `triplet, span, hypothesis, entailment/neutral/contradiction, hall_prob`.

**Construction**
- Questions were generated by GPT-OSS-120B from Wikipedia paragraphs.
- Seven instruction-tuned LLMs answered **without context**. The full article is supplied as verification evidence.
- Average answer length 5,682 characters; average context length 14,879 characters [paper].

**Annotation**: **automatic** (silver labels).
- GPT-OSS-120B extracts triples; a Qwen3.5-9B NLI verifier labels each triple, hallucinated if neutral + contradiction > 0.5.
- Human check on 100 test examples:
  - Inter-annotator agreement: κ = 0.580 (char level), raw agreement ≈ 0.80.
  - Pipeline vs adjudicated human labels: sentence F1 0.867, span F1 0.569 [paper].

**Suitability**
- Gives aligned sentence and claim (triple) and span labels, but they are **silver labels**.
- Usable for weak supervision or pre-training of fusion heads. It is not usable as a human gold evaluation.
- "Context-grounded" only in the sense of verification against an evidence article; answers were not generated from that context.
- Very long contexts.
- Leakage: none known with RAGTruth or AggreFact (different source). Sharing a Wikipedia base with WiCE is possible but unverified.

---

## 6. Other datasets

### FaithBench (Vectara)
- Source: arXiv 2410.13210 (2024; peer-reviewed venue unverified). Repo: github.com/vectara/FaithBench.
- Size: **660** summaries (66 passages × 10 LLMs: GPT-4o, GPT-3.5-Turbo, Llama-3.1-70B/8B, Gemini-1.5-Flash, Claude-3.5-Sonnet, Qwen2.5-7B, Phi-3-mini, Command-R, Mistral-7B) [paper].
- Passages come from XSum-Factuality, FEVER, Polytope, VitaminC, SummEval and FRANK. This overlaps with FRANK.
- Annotation: human, span-level (`summary_span/start/end`, note) with labels Consistent / Questionable / Benign / Unwanted.{Intrinsic, Extrinsic}. 11 annotators, 2–3 per batch. Krippendorff's α = 0.748 (consistent vs unwanted), 0.679 (binary), 0.58 (ternary) [paper].
- Samples were selected where detectors disagree, so the set is adversarially hard.
- Files: `data_for_release/batch_*.json`, `FaithBench.csv`. No splits. License file present, type unverified.
- Use: human span labels with context, a strong held-out evaluation. Sentence labels are projectable.

### TofuEval
- Source: Tang et al., NAACL 2024 (arXiv 2402.13249). Repo: github.com/amazon-science/tofueval. License: MIT-0.
- Size: about 1.8K summaries and 5K summary sentences from 6 models [repo].
- Labels: human expert linguists give **sentence-level** binary `sent_label`, error `type` (multi-label), and explanation.
- Dev/test split by document id.
- **Source documents are not included**; the README provides a script to export them from MediaSum and MeetingBank.
- Also inside LLM-AggreFact (MediaS 1,800 / 726; MeetB 1,607 / 772), which is a duplicate.

### WiCE
- Source: Kamoi et al., EMNLP 2023 (arXiv 2303.01432). Repo: github.com/ryokamoi/wice.
- Labels: supported / partially_supported / not_supported at claim and sub-claim level (Claim-Split via GPT-3), supporting sentence indices, and non-supported tokens. Human annotation.
- Train/dev/test files; exact counts unverified. License type unverified.
- Claims are Wikipedia sentences, **not LLM responses**.
- In LLM-AggreFact (349 / 358).

### REVEAL
- HF `google/reveal`: CC BY-ND 4.0, gated, **evaluation-only**, not to be posted where crawlers can reach it.
- Splits: eval and open (hard, low-agreement cases).
- Labels: step-level attribution against up to 3 evidence passages, plus logic/correctness labels and answer-level `answer_is_fully_attributable`. Human, majority vote.
- Exact counts unverified (card says 1K–10K rows).
- In LLM-AggreFact (1,656 / 1,710).

### ClaimVerify (Liu, Zhang, Liang 2023, "Evaluating Verifiability in Generative Search Engines")
- Repo: github.com/nelson-liu/evaluating-verifiability-in-generative-search-engines. MIT.
- Human statement-level support and per-citation support for Bing Chat, Neeva, Perplexity and You.com.
- Verifiability judgments: 11,037 (train 8,834 / dev 1,106 / test 1,097). Train labels: complete 6,415, partial 1,552, none 867 [repo].
- Context means the cited webpages.
- In LLM-AggreFact (1,093 / 1,088).

### HaluBench (Patronus, Lynx; arXiv 2407.08488)
- HF `PatronusAI/HaluBench`: CC-BY-NC-2.0, single `test` split, ~14.9k rows, binary response-level labels [card].
- Sources: HaluEval, RAGTruth (**900 test QA, 160 hallucinated**), FinanceBench, DROP, CovidQA, PubMedQA. For the last four, 500 + 500 samples were **GPT-4o-perturbed** [paper].
- Synthetic, with RAGTruth-test overlap.
- Use only as an external response-level test, and deduplicate against RAGTruth.

### FRANK
- Repo: github.com/artidoro/frank. MIT.
- 2,250 annotated outputs from 9 summarizers on CNN/DM and XSum.
- Splits by article hash: valid 149 articles / 671 summaries; test 350 / 1,575 [repo].
- **Sentence-level** human error typology (semantic frame, discourse, content verifiability), 3 annotators per sentence.
- Older (non-LLM) summarizers. Overlaps with AggreFact-CNN/XSum (unverified which items) and FaithBench sources.

### ExpertQA
- Malaviya et al., NAACL 2024. Repo: github.com/chaitanyamalaviya/ExpertQA. MIT.
- 2,177 validated examples, 6 systems.
- Claim-level human expert labels: support, evidence reliability, correctness. `atomic_claims` and `fact_score` are automatic (FActScore).
- Evidence is URL or URL+passage.
- In LLM-AggreFact (3,773 / 3,702).

### Mu-SHROOM (SemEval-2025 Task 3)
- Site: helsinki-nlp.github.io/shroom/2025.
- 14 languages. Character-level spans with soft (annotator probability) and hard labels, evaluated by IoU and correlation.
- **No grounding context is given to systems.** Only a Wikipedia URL in the supplementary metadata.
- Per-language sizes unverified; license unverified. Data at a3s.fi.
- Weak fit: not context-grounded.

### ANAH / ANAH-v2
- ANAH (ACL 2024; HF `opencompass/anah`, Apache-2.0): about 4.3k responses (GPT-3.5 and InternLM), about 12k sentences, 700+ topics, English and Chinese.
  - Sentence-level type: None / Contradictory / Unverifiable / No Fact. Each sentence has a reference fragment and a correction.
  - Annotation: **human-in-the-loop**.
  - HF exposes one `train` split of 783 topic rows.
- ANAH-v2: about 196k responses and 822k sentences, annotated by an **iteratively self-trained model**, so the labels are silver. Reference documents are in `eval/anah_v2/question_document.jsonl`.
- Context: reference documents per topic, so the data is usable as grounded input.
- Good sentence-level source. Responses were generated from the model's own knowledge, with references retrieved afterwards.

### FELM
- Repo: github.com/hkust-nlp/felm. HF `hkust-nlp/felm`. Data CC BY-NC-SA 4.0, code MIT.
- 847 instances and 4,427 segments (3,642 true / 785 false), 5 domains, `test` split only.
- Segment-level human labels, error type, comment, reference links.
- **No context passages.** World-knowledge factuality.
- FELM-WK is inside FactBench.

### RAGTruth-Enhance
- See §1. Described in RT4CHART, but **release unconfirmed** ("upon acceptance").

---

## 7. Recommended use (for the fusion study)

| Role | Dataset | Reason |
|---|---|---|
| Train + dev | RAGTruth train (15,090). Hold out a dev split by `source_id`, never by response, because each source has 6 responses. | Human, context-grounded spans; sentence labels by projection; claim labels silver |
| Primary test | RAGTruth test (2,700), plus RAGTruth++ (408) as a re-annotated check | Original labels likely under-count (1.68× per RT4CHART) |
| External human sentence/span test | FaithBench (660), TofuEval (sentence), FRANK (sentence) | Different domain, different generators |
| Claim-level evaluation only | LLM-AggreFact test (excluding the RAGTruth subset when RAGTruth is in training) | CC-BY-ND, no-training clause |
| Three-level human sanity check (open-domain) | Factcheck-Bench (94 / 311 / 678) | Only human three-level set; not context-grounded, tiny |
| Weak/silver claim supervision | EnokiQA (3,990 labeled + 19,594 unlabeled), ANAH-v2 | Automatic labels |
| Avoid as headline | HaluEval, HaluBench | Synthetic or perturbed; HaluBench contains RAGTruth test |

**Leakage checklist**
1. AggreFact-RAGTruth ↔ RAGTruth (train *and* test).
2. HaluBench ↔ RAGTruth test (900 QA).
3. AggreFact-FactCheck-GPT ↔ Factcheck-Bench.
4. AggreFact-{TofuEval, WiCE, REVEAL, ClaimVerify, ExpertQA} ↔ the standalone releases.
5. FactBench ↔ FELM-WK and HaluEval.
6. FaithBench ↔ FRANK and XSum sources.
7. Off-the-shelf verifiers (MiniCheck, HHEM, LettuceDetect, Lynx) may have been trained on RAGTruth train or AggreFact-adjacent data. Check each model card before using it as a frozen component; unverified here.
