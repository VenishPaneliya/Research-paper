# Part A: Verification-Based Factual Consistency and Hallucination Detection Methods

Compiled 2026-12-15 as the verified literature catalog for "multi-level (response / sentence / claim) semantic consistency for detecting factual hallucinations in LLM outputs".

**Scope.** NLI-based and QA-based factual consistency; claim decomposition and claim-level verification; retrieval- and evidence-based verification; sentence-, span- and token-level detectors; trained checkers (cross-encoders, DeBERTa, BART, T5, ModernBERT); and work that combines granularities or aggregates sub-sentence scores. Uncertainty and self-consistency methods and pure benchmarks are covered in Part B. They appear here only when they bear directly on multi-granularity.

**How entries were verified.**
- Every entry was checked against its arXiv abstract page and, where one exists, its ACL Anthology page.
- "Main findings" restates only what the abstract or the Anthology metadata says.
- Any detail not confirmed this way is marked **unverified**.
- "Limitations" are **my analysis** unless marked "author-stated".
- "Status: Peer-reviewed" means the venue was confirmed by the ACL Anthology or by the arXiv comments field. "Preprint" means no venue was confirmed.

---

## Summary table (row order is chronological; "#" references in the text refer to the section numbers below)

| Row | Short name | Year | Status / Venue | Granularity | Paradigm |
|---|---|---|---|---|---|
| 1 | FactCC | 2020 | Peer-reviewed, EMNLP 2020 | sentence (+ spans) | weakly-supervised classifier |
| 2 | Zhou et al. token-level hallucination | 2021 | Peer-reviewed, Findings of ACL 2021 | token | trained detector, synthetic data |
| 3 | SummaC | 2022 | Peer-reviewed, TACL vol. 10 | sentence-pair aggregated to document | NLI |
| 4 | QAFactEval | 2022 | Peer-reviewed, NAACL 2022 | answer-span to document | QA-based (+ NLI combination) |
| 5 | AlignScore | 2023 | Peer-reviewed, ACL 2023 | chunk-sentence aggregated | unified alignment model |
| 6 | WiCE | 2023 | Peer-reviewed, EMNLP 2023 | claim + sub-sentence | entailment dataset + decomposition |
| 7 | FActScore | 2023 | Peer-reviewed, EMNLP 2023 | atomic fact to response score | retrieval + LM verification |
| 8 | RARR | 2023 | Peer-reviewed, ACL 2023 | query/evidence-level edit | retrieval + revision |
| 9 | FacTool | 2023 | Preprint | claim | tool-augmented verification |
| 10 | FELM | 2023 | Peer-reviewed, NeurIPS 2023 D&B | segment + response | benchmark for evaluators |
| 11 | Factcheck-Bench / Factcheck-GPT | 2023/2024 | Peer-reviewed, Findings of EMNLP 2024 | claim + sentence + document | pipeline + benchmark |
| 12 | Dense X Retrieval (propositions) | 2023/2024 | Peer-reviewed, EMNLP 2024 | proposition | retrieval granularity |
| 13 | FAVA | 2024 | Peer-reviewed, COLM 2024 | span (typed) | retrieval-aug. detect+edit |
| 14 | SAFE / LongFact | 2024 | Peer-reviewed, NeurIPS 2024 | atomic fact to response F1@K | search-augmented LLM |
| 15 | MiniCheck / LLM-AggreFact | 2024 | Peer-reviewed, EMNLP 2024 | sentence/claim vs. document | small trained checker |
| 16 | FENICE | 2024 | Peer-reviewed, Findings of ACL 2024 | claim vs. sentence/blocks | NLI + claim extraction |
| 17 | A Closer Look at Claim Decomposition | 2024 | Peer-reviewed, *SEM 2024 | claim decomposition | analysis + DecompScore |
| 18 | Molecular Facts | 2024 | Peer-reviewed, Findings of EMNLP 2024 | "molecular" claim | decontextualization |
| 19 | VeriScore | 2024 | Peer-reviewed, Findings of EMNLP 2024 | verifiable claim | search + LLM |
| 20 | RefChecker | 2024 | Preprint | claim-triplet (compared to response/sentence/sub-sentence) | extractor + checker |
| 21 | Lynx / HaluBench | 2024 | Preprint | response | fine-tuned LLM judge |
| 22 | FactCG | 2025 | Peer-reviewed, NAACL 2025 | claim vs. document | trained NLI-style checker |
| 23 | Claimify (claim extraction eval.) | 2025 | Peer-reviewed, ACL 2025 (main) | claim extraction | evaluation framework + extractor |
| 24 | LettuceDetect | 2025 | Preprint | token (+ example-level) | ModernBERT token classifier |
| 25 | FactSelfCheck | 2025/2026 | Peer-reviewed, Findings of EACL 2026 (per arXiv comment) | fact (triplet) aggregated to sentence and passage | sampling-based (overlaps Part B) |
| 26 | RT4CHART | 2026 | Preprint | claim to span to answer | hierarchical verification |
| 27 | HallDetect (Decomposed Entailment) | 2026 | Preprint | atomic claim vs. multi-scale chunks to response | encoder entailment + asymmetric aggregation |
| 28 | Enoki | 2026 | Preprint | claim + span + entity (multi-level) | OpenIE facts to spans |
| 29 | Mycelium (meta-study) | 2026 | Preprint (DOI listed; venue unverified) | response/span/claim/multi-level taxonomy | survey / meta-analysis |

---

## Foundational (pre-2022)

### 1. FactCC: Evaluating the Factual Consistency of Abstractive Text Summarization
- **Authors:** Wojciech Kryściński, Bryan McCann, Caiming Xiong, Richard Socher
- **Year / Status:** 2020. **Peer-reviewed**, EMNLP 2020 (main conference). arXiv v1 Oct 2019.
- **Research problem:** Standard summarization metrics ignore whether a summary is factually consistent with its source.
- **Method:** Weakly supervised. Rule-based transformations of source sentences generate training data. One model is trained jointly on (a) a consistency classification task, (b) extraction of a supporting span from the source, and (c) extraction of an inconsistent span from the summary.
- **Dataset(s):** Synthetic transformed data for training. Evaluated on summaries from several state-of-the-art summarizers. The specific datasets are unverified from the abstract (the paper uses CNN/DM, but that was not confirmed here).
- **Metrics:** Not specified in the abstract (unverified).
- **Main findings:** Substantially outperforms prior methods, including models trained on standard NLI and fact-checking data. In a human study, the span extraction helped annotators verify consistency.
- **Limitations (my analysis):** The synthetic transformations cover a narrow set of error types. The method targets news summarization, not open-ended LLM generation.
- **Granularity:** Sentence-level classification, with span highlighting.
- **Relevance:** This is the classic weakly-supervised sentence-level checker baseline. The idea of predicting a label and evidence spans jointly anticipates multi-level output.
- **Source:** https://aclanthology.org/2020.emnlp-main.750/ ; https://arxiv.org/abs/1910.12840

### 2. Detecting Hallucinated Content in Conditional Neural Sequence Generation
- **Authors:** Chunting Zhou, Graham Neubig, Jiatao Gu, Mona Diab, Paco Guzmán, Luke Zettlemoyer, Marjan Ghazvininejad
- **Year / Status:** 2021. **Peer-reviewed**, Findings of ACL 2021 (per arXiv comments).
- **Research problem:** Sequence models produce fluent content that is not supported by the input.
- **Method:** Defines token-level hallucination labeling. Pretrained LMs are fine-tuned on synthetic data with automatically inserted hallucinations.
- **Dataset(s):** New manually annotated evaluation sets for machine translation and abstractive summarization.
- **Metrics:** Not specified in the abstract (unverified).
- **Main findings:** Consistently beats strong baselines on MT and summarization. Token-level labels support a fine-grained training loss that improves low-resource MT. The detector also applies to word-level MT quality estimation.
- **Limitations (my analysis):** Pre-LLM setting. Synthetic hallucinations may not match LLM error distributions.
- **Granularity:** Token.
- **Relevance:** Foundational for the finest-grained level. LettuceDetect (#23) and Enoki (#27) follow this line.
- **Source:** https://arxiv.org/abs/2011.02593

---

## NLI-, QA- and alignment-based consistency checkers

### 3. SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization
- **Authors:** Philippe Laban, Tobias Schnabel, Paul N. Bennett, Marti A. Hearst
- **Year / Status:** 2022. **Peer-reviewed**, TACL vol. 10.
- **Research problem:** Earlier work found NLI models poor at summary inconsistency detection.
- **Method:** The authors attribute that failure to a granularity mismatch: NLI datasets are sentence-level, while the task is document-level. Their method splits document and summary into sentences, computes an NLI score matrix over sentence pairs, and aggregates it. SummaC-ZS is the zero-shot variant (named in the paper; the abstract confirms only SummaC-Conv). SummaC-Conv learns a convolution over the score distribution.
- **Dataset(s):** SummaC Benchmark, which combines six inconsistency-detection datasets.
- **Metrics:** Balanced accuracy.
- **Main findings:** SummaC-Conv reaches 74.4% balanced accuracy on the benchmark, about 5 points above prior work.
- **Limitations (my analysis):** The unit is the sentence, so errors within a sentence or spread across sentences can be missed. The method was built for news summarization.
- **Granularity:** Sentence-pair scores aggregated to a document or summary decision.
- **Relevance:** This is the clearest early statement that the granularity of the comparison unit drives NLI performance. It gives a direct precedent for sentence-to-response aggregation in our method.
- **Source:** https://aclanthology.org/2022.tacl-1.10/ ; https://arxiv.org/abs/2111.09525

### 4. QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization
- **Authors:** Alexander R. Fabbri, Chien-Sheng Wu, Wenhao Liu, Caiming Xiong
- **Year / Status:** 2022. **Peer-reviewed**, NAACL 2022.
- **Research problem:** Studies disagree on whether entailment-based or QA-based consistency metrics work better.
- **Method:** A controlled comparison of the two metric families, followed by an optimized QA-based pipeline. The authors focus on question generation and answerability classification.
- **Dataset(s):** SummaC benchmark.
- **Metrics:** Benchmark performance on SummaC. The specific metric is not restated here (unverified).
- **Main findings:** Component choices matter a lot. QAFactEval improves on earlier QA-based metrics by about 14% on average on SummaC and beats the best entailment metric. QA-based and NLI-based signals are complementary, and combining them helps further.
- **Limitations (my analysis):** A multi-model pipeline that is expensive at inference. Designed for summaries.
- **Granularity:** Answer spans (QA pairs) aggregated to a summary score.
- **Relevance:** Shows that different consistency signals complement each other, which supports fusing several signals or levels.
- **Source:** https://arxiv.org/abs/2112.08542

### 5. AlignScore: Evaluating Factual Consistency with a Unified Alignment Function
- **Authors:** Yuheng Zha, Yichi Yang, Ruichen Li, Zhiting Hu
- **Year / Status:** 2023. **Peer-reviewed**, ACL 2023 (per arXiv comments).
- **Research problem:** Task-specific checkers trained on limited data generalize poorly across tasks and text lengths.
- **Method:** Trains a single text-pair alignment function on about 4.7M examples from seven task types: NLI, QA, paraphrasing, fact verification, information retrieval, semantic similarity and summarization. The resulting model has 355M parameters (RoBERTa-based per the paper; the backbone is unverified from the abstract). The paper splits the context into chunks and the claim into sentences and aggregates the scores (from the paper; the abstract does not state this, so treat as unverified).
- **Dataset(s):** 22 evaluation datasets, 19 of them unseen during training.
- **Metrics:** Not restated in the abstract (unverified).
- **Main findings:** Substantially outperforms prior metrics. Matches or beats ChatGPT- and GPT-4-based metrics despite being far smaller.
- **Limitations (my analysis):** Outputs one score per pair, with no localization. Chunk and sentence aggregation is a fixed heuristic.
- **Granularity:** Chunk x sentence alignment, aggregated to a response score.
- **Relevance:** A strong cross-encoder baseline for the sentence-level and response-level layers.
- **Source:** https://arxiv.org/abs/2305.16739

### 6. WiCE: Real-World Entailment for Claims in Wikipedia
- **Authors:** Ryo Kamoi, Tanya Goyal, Juan Diego Rodriguez, Greg Durrett
- **Year / Status:** 2023. **Peer-reviewed**, EMNLP 2023.
- **Research problem:** Entailment models underperform on real fact-checking because training data does not match real settings.
- **Method:** A fine-grained entailment dataset of Wikipedia claim-evidence pairs. Each pair has whole-claim labels, labels for sub-sentence parts, and minimal sets of supporting evidence sentences. The authors also propose GPT-3.5-based claim decomposition at test time.
- **Dataset(s):** WiCE, built from Wikipedia.
- **Metrics:** Not restated in the abstract (unverified).
- **Main findings:** Claim decomposition improves entailment model performance on several datasets. Real Wikipedia claims pose verification and retrieval challenges that current models handle poorly.
- **Limitations (my analysis):** Wikipedia domain only. The claims are human-written, not LLM outputs.
- **Granularity:** Claim and sub-sentence, plus evidence-sentence sets.
- **Relevance:** Direct evidence that decomposing below the sentence level and then aggregating improves NLI-based verification. It is a key precedent for a claim-level layer.
- **Source:** https://arxiv.org/abs/2303.01432

### 7. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents
- **Authors:** Liyan Tang, Philippe Laban, Greg Durrett
- **Year / Status:** 2024. **Peer-reviewed**, EMNLP 2024 (per arXiv comments).
- **Research problem:** LLM-based verification of each part of a response needs many expensive calls.
- **Method:** Small checkers trained on GPT-4-generated synthetic data that contains subtle factual errors. The data is built so the models must check each fact in a claim and combine information across sentences.
- **Dataset(s):** The new LLM-AggreFact benchmark, aggregated from recent fact-checking and grounding datasets.
- **Metrics:** Not restated in the abstract (unverified; the paper reports balanced accuracy, but this was not confirmed here).
- **Main findings:** MiniCheck-FT5 (770M) outperforms systems of similar size and matches GPT-4 accuracy at about 400x lower cost.
- **Limitations (my analysis):** Outputs a binary or probability label per sentence or claim, with no span localization. Grounded setting only, so a reference document is required.
- **Granularity:** Sentence or claim against the grounding document.
- **Relevance:** A strong, cheap sentence- or claim-level verifier for our pipeline. LLM-AggreFact is a natural evaluation suite.
- **Source:** https://arxiv.org/abs/2404.10774

### 8. FENICE: Factuality Evaluation of Summarization based on Natural Language Inference and Claim Extraction
- **Authors:** Alessandro Scirè, Karim Ghonim, Roberto Navigli
- **Year / Status:** 2024. **Peer-reviewed**, Findings of ACL 2024 (Anthology 2024.findings-acl.841).
- **Research problem:** Existing consistency metrics lack interpretability, focus on short news documents, or are expensive.
- **Method:** Extracts atomic claims from the summary, then aligns each claim to source sentences or larger blocks with NLI.
- **Dataset(s):** AggreFact. Also new human factuality annotations for long-form summarization.
- **Metrics:** Not restated in the abstract (unverified).
- **Main findings:** New state of the art on AggreFact (per the authors). The alignment shows which source passage supports each claim.
- **Limitations (my analysis):** Summarization only. Results depend on the quality of claim extraction.
- **Granularity:** Claim (hypothesis) against source at sentence or block level (premise). This is an explicit multi-granular premise design.
- **Relevance:** A close precedent for combining claim-level hypotheses with multi-scale evidence windows.
- **Source:** https://aclanthology.org/2024.findings-acl.841 ; https://arxiv.org/abs/2403.02270

### 9. FactCG: Enhancing Fact Checkers with Graph-Based Multi-Hop Data
- **Authors:** Deren Lei, Yaxi Li, Siyao Li, et al.
- **Year / Status:** 2025. **Peer-reviewed**, NAACL 2025 (long; Anthology 2025.naacl-long.258).
- **Research problem:** NLI data is poorly suited to document-level reasoning. Existing synthetic data methods are expensive and limited by the LLM that labels them.
- **Method:** CG2C builds context graphs from documents and generates multi-hop claims from them to train a checker.
- **Dataset(s):** Training data generated by CG2C. Evaluated on LLM-AggreFact.
- **Metrics:** Not restated in the abstract (unverified).
- **Main findings:** Better performance when the checker's reasoning is more connected, with the backbone held constant. Outperforms GPT-4o on LLM-AggreFact while being much smaller.
- **Limitations (my analysis):** No localization below the claim level.
- **Granularity:** Claim against document.
- **Relevance:** A candidate claim-level verifier that handles evidence spread across sentences.
- **Source:** https://aclanthology.org/2025.naacl-long.258/ ; https://arxiv.org/abs/2501.17144

---

## Claim decomposition and claim-level verification (open-domain / long-form)

### 10. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation
- **Authors:** Sewon Min, Kalpesh Krishna, Xinxi Lyu, et al. (9 authors)
- **Year / Status:** 2023. **Peer-reviewed**, EMNLP 2023 (main).
- **Research problem:** Binary labels are too coarse for long text that mixes true and false content, and human evaluation is costly.
- **Method:** Splits a generation into atomic facts and scores the fraction supported by a knowledge source. An automated estimator combines retrieval with a strong LM.
- **Dataset(s):** Biographies generated by InstructGPT, ChatGPT and PerplexityAI. 6,500 generations from 13 models were scored automatically.
- **Metrics:** FActScore (precision of supported atomic facts). Error rate of the estimator.
- **Main findings:** ChatGPT scored about 58% in the human study. The automated estimator's error rate is under 2%. GPT-4 and ChatGPT were more factual than public models.
- **Limitations (my analysis, partly echoed by later work):** Precision only, with no recall. Wikipedia biographies only. Results are sensitive to the decomposition method (see #17) and assume every fact is verifiable (see #15).
- **Granularity:** Atomic fact aggregated to a response-level percentage.
- **Relevance:** The canonical claim-to-response aggregation, using a mean of support labels. This is the baseline aggregation our multi-level method should improve on.
- **Source:** https://arxiv.org/abs/2305.14251

### 11. Long-form factuality in large language models (SAFE, LongFact)
- **Authors:** Jerry Wei, Chengrun Yang, Xinying Song, et al. (12 authors)
- **Year / Status:** 2024. **Peer-reviewed**, NeurIPS 2024 (per arXiv comments).
- **Research problem:** Benchmarking and automatically evaluating the factuality of long-form, open-domain LLM answers.
- **Method:** LongFact contains thousands of GPT-4-generated prompts over 38 topics. SAFE uses an LLM to split a response into individual facts and check each against Google Search results. F1@K balances precision against recall relative to a preferred number of facts.
- **Dataset(s):** LongFact. About 16k individual facts with crowdsourced labels.
- **Metrics:** Agreement with human annotators. F1@K.
- **Main findings:** SAFE agrees with crowd annotators on 72% of facts. On 100 disagreements, SAFE was judged correct 76% of the time, at more than 20x lower cost. Larger models generally score better on long-form factuality.
- **Limitations (my analysis):** Depends on a commercial search API and an LLM, so results drift over time. Facts are scored independently, with no cross-claim interaction.
- **Granularity:** Individual fact aggregated to response F1@K.
- **Relevance:** An alternative claim-to-response aggregation that adds a recall term.
- **Source:** https://arxiv.org/abs/2403.18802

### 12. FacTool: Factuality Detection in Generative AI — A Tool Augmented Framework for Multi-Task and Multi-Domain Scenarios
- **Authors:** I-Chun Chern, Steffi Chern, Shiqi Chen, et al. (9 authors)
- **Year / Status:** 2023. **Preprint** (arXiv). No peer-reviewed venue found, so the venue is unverified.
- **Research problem:** Long generated texts lack clear fact-level granularity and explicit evidence, and factual errors occur across many task types.
- **Method:** A tool-augmented pipeline that is not tied to one task or domain. Per the PDF and README, its steps are claim extraction, query generation, tool querying (search, code execution and others), evidence collection and verification.
- **Dataset(s):** Knowledge-based QA, code generation, math reasoning, and scientific literature review.
- **Metrics:** Not restated in the abstract (unverified).
- **Main findings:** The abstract demonstrates the framework on the four tasks above. It states no headline numbers.
- **Limitations (my analysis):** Depends on ChatGPT/GPT-4 and external tools. Factcheck-Bench (#14) later reports that FacTool struggles to identify false claims.
- **Granularity:** Claim, with response-level summaries.
- **Relevance:** A reference design for tool-based claim-level verification.
- **Source:** https://arxiv.org/abs/2307.13528

### 13. RARR: Researching and Revising What Language Models Say, Using Language Models
- **Authors:** Luyu Gao, Zhuyun Dai, Panupong Pasupat, et al. (11 authors)
- **Year / Status:** 2023. **Peer-reviewed**, ACL 2023 (per arXiv comments).
- **Research problem:** LM outputs lack attribution and can contain unsupported content.
- **Method:** Retrofit Attribution using Research and Revision. The method finds evidence for any model's output with web search and post-edits unsupported content while preserving the original text. It needs only a few examples and an LLM.
- **Dataset(s):** Outputs of several state-of-the-art LMs across diverse generation tasks. The specific datasets are unverified from the abstract.
- **Metrics:** Attribution and preservation (as named in the abstract).
- **Main findings:** Improves attribution while preserving the input better than earlier edit models.
- **Limitations (my analysis):** Aims at correction rather than calibrated detection scores.
- **Granularity:** Generated verification queries and evidence, with sentence or passage edits. The exact unit is unverified.
- **Relevance:** Shows that evidence-based verification can drive localized edits. It is useful as a downstream application of multi-level detection.
- **Source:** https://arxiv.org/abs/2210.08726

### 14. Factcheck-Bench: Fine-Grained Evaluation Benchmark for Automatic Fact-checkers (Factcheck-GPT)
- **Authors:** Yuxia Wang, Revanth Gangi Reddy, Zain Muhammad Mujahid, et al. (13 authors, incl. Isabelle Augenstein, Iryna Gurevych, Preslav Nakov)
- **Year / Status:** arXiv 2023. **Peer-reviewed**, Findings of EMNLP 2024 (Anthology 2024.findings-emnlp.830).
- **Research problem:** No end-to-end, fine-grained way to annotate and evaluate the factuality of LLM responses.
- **Method:** A multi-stage annotation scheme that labels claim verifiability and the location of factual inconsistencies (eight steps per the Anthology PDF). The authors also build a Factcheck-GPT pipeline.
- **Dataset(s):** An open-domain, document-level benchmark with labels at **claim, sentence and document** levels.
- **Metrics:** F1 for false-claim detection (per the abstract).
- **Main findings:** FacTool, FActScore and Perplexity.ai struggle to identify false claims. The best F1 is 0.63, from the authors' GPT-4-based annotation approach.
- **Limitations (my analysis):** Small, expensive annotation. Detectors are evaluated mostly at the claim level.
- **Granularity:** Explicitly three-level (claim, sentence, document).
- **Relevance:** **High.** This is one of the few resources with aligned labels at all three of our levels, which makes it a natural evaluation set for multi-level consistency.
- **Source:** https://aclanthology.org/2024.findings-emnlp.830/ ; https://arxiv.org/abs/2311.09000

### 15. VeriScore: Evaluating the factuality of verifiable claims in long-form text generation
- **Authors:** Yixiao Song, Yekyung Kim, Mohit Iyyer
- **Year / Status:** 2024. **Peer-reviewed**, Findings of EMNLP 2024 (Anthology 2024.findings-emnlp.552).
- **Research problem:** FActScore and SAFE assume every claim is verifiable, which fails for mixed content.
- **Method:** Extracts only verifiable claims, using either closed LLMs or fine-tuned open-weight LLMs. Each claim is checked against Google Search evidence by an LLM.
- **Dataset(s):** Eight long-form generation tasks. Outputs from 16 models were scored.
- **Metrics:** VeriScore. Human judgments of claim sensibility.
- **Main findings:** Human evaluators found its extracted claims more sensible than those from competing methods. GPT-4o performs best overall, and open-weight models such as Mixtral-8x22 are closing the gap. Scores on one task do not necessarily predict scores on another.
- **Limitations (my analysis):** The verifiable/unverifiable boundary is decided by the LLM. Depends on a search API.
- **Granularity:** Verifiable claim aggregated to a response score.
- **Relevance:** Argues for filtering which claims enter the aggregation. This is a design choice for the claim-to-response step.
- **Source:** https://aclanthology.org/2024.findings-emnlp.552/ ; https://arxiv.org/abs/2406.19276

### 16. RefChecker: Reference-based Fine-grained Hallucination Checker and Benchmark for Large Language Models
- **Authors:** Xiangkun Hu, Dongyu Ru, Lin Qiu, et al. (10 authors)
- **Year / Status:** 2024. **Preprint** (no venue found; unverified).
- **Research problem:** Detecting fine-grained hallucinations in LLM responses against references.
- **Method:** Represents claims as (subject, relation, object) triplets. An extractor and a checker, each either a proprietary or an open model, verify the triplets in three settings: zero context, noisy context and accurate context.
- **Dataset(s):** A new benchmark of 11k claim-triplets from 2.1k responses by 7 LLMs.
- **Metrics:** Not restated in the abstract beyond point improvements and agreement with humans (unverified).
- **Main findings:** **Claim-triplets detect hallucinations better than whole-response, sentence or sub-sentence claims.** Outperforms prior methods by 6.8 to 26.1 points. Judgments closely match human judgments.
- **Limitations (my analysis):** Triplets can lose context, the issue Molecular Facts (#18) raises. Preprint only.
- **Granularity:** Triplet. Explicitly **compares response, sentence, sub-sentence and triplet granularities**.
- **Relevance:** **High.** A direct empirical comparison of granularities. It favors the finest unit but does not combine levels.
- **Source:** https://arxiv.org/abs/2405.14486

---

## Claim extraction and decomposition quality

### 17. A Closer Look at Claim Decomposition
- **Authors:** Miriam Wanner, Seth Ebner, Zhengping Jiang, Mark Dredze, Benjamin Van Durme
- **Year / Status:** 2024. **Peer-reviewed**, *SEM 2024 (Anthology 2024.starsem-1.13).
- **Research problem:** How the choice of decomposition method affects decompose-then-verify metrics.
- **Method:** Analysis of decomposition methods inside FActScore. DecompScore measures decomposition quality as the number of subclaims supported by the original claim. A new LLM decomposition method draws on Russellian logical atomism and neo-Davidsonian semantics.
- **Dataset(s):** Unverified from the abstract.
- **Metrics:** FActScore, DecompScore.
- **Main findings:** The decomposition method changes FActScore results. The proposed method outperforms earlier decompositions on DecompScore (per the authors).
- **Limitations (my analysis):** Studies precision-style metrics only.
- **Granularity:** Claim decomposition.
- **Relevance:** Shows that claim-level scores are not stable across decomposers. This motivates anchoring claim scores with sentence- and response-level signals.
- **Source:** https://aclanthology.org/2024.starsem-1.13/ ; https://arxiv.org/abs/2403.11903

### 18. Molecular Facts: Desiderata for Decontextualization in LLM Fact Verification
- **Authors:** Anisha Gunjal, Greg Durrett
- **Year / Status:** 2024. **Peer-reviewed**, Findings of EMNLP 2024 (Anthology 2024.findings-emnlp.215).
- **Research problem:** Fully atomic facts can lose context and be wrongly "supported" by evidence that does not actually support them.
- **Method:** Defines two criteria, decontextuality and minimality, and a "molecular fact" generation method that balances them.
- **Dataset(s):** Includes ambiguous settings such as biographies (exact datasets unverified).
- **Metrics:** Unverified from the abstract.
- **Main findings:** Molecular facts balance minimality with verification accuracy in ambiguous settings (per the authors).
- **Limitations (my analysis):** Adds an extra LLM step.
- **Granularity:** A claim unit between atomic and sentence level.
- **Relevance:** Evidence that the best verification unit lies between atomic claims and sentences. This supports a multi-level design rather than finer-is-always-better.
- **Source:** https://aclanthology.org/2024.findings-emnlp.215/ ; https://arxiv.org/abs/2406.20079

### 19. Towards Effective Extraction and Evaluation of Factual Claims (Claimify)
- **Authors:** Dasha Metropolitansky, Jonathan Larson
- **Year / Status:** 2025. **Peer-reviewed**, ACL 2025 Main Conference (per arXiv comments).
- **Research problem:** No standard way to evaluate the claim extraction that fact-checking pipelines rely on.
- **Method:** An automated evaluation framework for claim extraction that includes new measures of coverage and decontextualization. Claimify is an LLM extractor that handles ambiguity and extracts a claim only when it has high confidence in the interpretation.
- **Dataset(s):** Unverified from the abstract.
- **Metrics:** Coverage, decontextualization, and other framework measures (details unverified).
- **Main findings:** Claimify outperforms existing extraction methods under the framework.
- **Limitations (my analysis):** Evaluates extraction only, not end-to-end detection.
- **Granularity:** Claim extraction.
- **Relevance:** Supplies quality criteria for the decomposition step of a claim-level layer.
- **Source:** https://arxiv.org/abs/2502.10855

### 20. Dense X Retrieval: What Retrieval Granularity Should We Use?
- **Authors:** Tong Chen, Hongwei Wang, Sihao Chen, et al. (8 authors)
- **Year / Status:** arXiv 2023. **Peer-reviewed**, EMNLP 2024 main (Anthology 2024.emnlp-main.845).
- **Research problem:** The unit used to index a retrieval corpus (document, passage or sentence) is an overlooked choice.
- **Method:** Introduces the "proposition" as a retrieval unit: a concise, self-contained statement expressing a single fact.
- **Dataset(s):** Open-domain QA datasets (specifics unverified).
- **Metrics:** Retrieval and downstream QA metrics (specifics unverified).
- **Main findings:** Proposition-level indexing retrieves better than passage-level indexing. Fine-grained units improve retrieval-augmented QA under a fixed compute budget.
- **Limitations (my analysis):** About retrieval, not detection.
- **Granularity:** Proposition.
- **Relevance:** Supports proposition-level evidence retrieval for claim-level verification.
- **Source:** https://aclanthology.org/2024.emnlp-main.845/ ; https://arxiv.org/abs/2312.06648

---

## Span- and token-level detectors and RAG hallucination checkers

### 21. Fine-grained Hallucination Detection and Editing for Language Models (FAVA, FavaBench)
- **Authors:** Abhika Mishra, Akari Asai, Vidhisha Balachandran, Yizhong Wang, Graham Neubig, Yulia Tsvetkov, Hannaneh Hajishirzi
- **Year / Status:** 2024. **Peer-reviewed**, COLM 2024 (per arXiv comments).
- **Research problem:** Hallucinations take diverse forms, and binary detection does not capture them.
- **Method:** A hallucination taxonomy and the task of fine-grained detection. FAVA is a retrieval-augmented LM trained on synthetic data to detect and correct typed hallucination spans.
- **Dataset(s):** FavaBench, with about 1,000 fine-grained human judgments on outputs from three LMs across several domains.
- **Metrics:** Unverified from the abstract.
- **Main findings:** ChatGPT and Llama2-Chat (7B and 70B) produce diverse hallucination types in most information-seeking outputs. FAVA outperforms ChatGPT and GPT-4 at fine-grained detection, and its edits improve factuality.
- **Limitations (my analysis):** Synthetic training data. The taxonomy labels are subjective.
- **Granularity:** Typed span.
- **Relevance:** A span- and type-level baseline. FavaBench is reused by FactSelfCheck (#24).
- **Source:** https://arxiv.org/abs/2401.06855

### 22. Lynx: An Open Source Hallucination Evaluation Model (HaluBench)
- **Authors:** Selvan Sunitha Ravi, Bartosz Mielczarek, Anand Kannappan, Douwe Kiela, Rebecca Qian
- **Year / Status:** 2024. **Preprint** (no venue found; unverified).
- **Research problem:** RAG outputs still contain claims that are unsupported by, or contradict, the retrieved context.
- **Method:** LYNX, a fine-tuned LLM hallucination judge.
- **Dataset(s):** HaluBench, about 15k samples from real-world domains.
- **Metrics:** Unverified from the abstract.
- **Main findings:** Outperforms GPT-4o, Claude-3-Sonnet and other LLM-as-judge systems on HaluBench.
- **Limitations (my analysis):** Gives a response-level verdict with no localization. The benchmark comes from the same authors.
- **Granularity:** Response.
- **Relevance:** A response-level baseline for the top layer.
- **Source:** https://arxiv.org/abs/2407.08488

### 23. LettuceDetect: A Hallucination Detection Framework for RAG Applications
- **Authors:** Ádám Kovács, Gábor Recski
- **Year / Status:** 2025. **Preprint** (6 pages; no venue found; unverified).
- **Research problem:** Encoder-based detectors have limited context windows, and LLM-based detectors are costly.
- **Method:** A ModernBERT token classifier with up to 8k tokens of context. It takes (context, question, answer) and flags unsupported tokens.
- **Dataset(s):** RAGTruth.
- **Metrics:** Example-level F1, plus token- and span-level results in the paper (not restated here).
- **Main findings:** Example-level F1 of 79.22% on RAGTruth, +14.8% over Luna. About 30x smaller than the best models. Processes 30 to 60 examples per second on one GPU.
- **Limitations (my analysis):** Trained on RAGTruth only. Token labels are aggregated to an example label with a simple rule (the details are in the paper).
- **Granularity:** Token, aggregated to example.
- **Relevance:** An efficient bottom layer. Shows that token predictions can be lifted to a response decision.
- **Source:** https://arxiv.org/abs/2502.17125

---

## Explicitly multi-level, hierarchical or aggregation-focused work (2025-2026)

### 24. FactSelfCheck: Fact-Level Black-Box Hallucination Detection for LLMs
- **Authors:** Albert Sawczyn, Jakub Binkowski, Denis Janiak, Bogdan Gabrys, Tomasz Kajdanowicz
- **Year / Status:** arXiv 2025 (v3 Jan 2026). **Peer-reviewed**, Findings of EACL 2026 per the arXiv comments field. The Anthology page was not checked.
- **Research problem:** Existing sampling-based detectors work at sentence or passage level.
- **Method:** Builds knowledge graphs of (subject, relation, object) triplets and measures how consistently each fact appears across multiple sampled responses. It is zero-resource and black-box. This is a sampling and self-consistency method that overlaps Part B; it is included because it aggregates across levels.
- **Dataset(s):** The new FavaMultiSamples dataset (other datasets unverified).
- **Metrics:** Unverified from the abstract.
- **Main findings:** Competitive with leading sentence-level sampling methods while giving finer detail. In correction it increases factual content by 35.5% over baseline, versus 10.6% for sentence-level SelfCheckGPT. The search snippet says fact scores are aggregated to sentence and passage level (confirm in the paper).
- **Limitations (my analysis):** Needs multiple samples. Consistency is not the same as correctness.
- **Granularity:** Fact, sentence, passage.
- **Relevance:** **High.** An explicit fact-to-sentence-to-passage aggregation in the consistency paradigm.
- **Source:** https://arxiv.org/abs/2503.17229

### 25. Retromorphic Testing with Hierarchical Verification for Hallucination Detection in RAG (RT4CHART)
- **Authors:** Boxi Yu, Yuzhong Zhang, Liting Lin, Lionel Briand, Emir Muñoz
- **Year / Status:** 2026. **Preprint** (no venue listed).
- **Research problem:** RAG answers contain claims that are unsupported by, or contradict, the context. Answer-level labels lack auditability.
- **Method:** Decomposes the answer into verifiable claims. Each claim is verified hierarchically, first locally and then globally against the context, and labeled entailed, contradicted or baseless. The labels are mapped back to answer spans along with context evidence.
- **Dataset(s):** RAGTruth++ (408 samples). RAGTruth-Enhance (2,675 samples, re-annotated by the authors).
- **Metrics:** Precision, recall, F1. Span-level F1.
- **Main findings:** On RAGTruth++, P 0.845, R 0.718, F1 0.776, about 83% relative improvement over the strongest baseline. On RAGTruth-Enhance, span-level F1 is 47.5%. Ablations attribute most of the gain to claim-level local processing. The re-annotation finds 1.68x more hallucinations than the original labels.
- **Limitations (my analysis):** Preprint. Re-annotation by the authors may favor the method.
- **Granularity:** Claim, span and answer (hierarchical).
- **Relevance:** **Very high.** A direct prior example of claim-to-answer hierarchical detection with span mapping. Our contribution must be positioned against it.
- **Source:** https://arxiv.org/abs/2603.27752

### 26. Decomposed Entailment for Factuality Checking and Hallucination Detection (HallDetect)
- **Authors:** Achir Oukelmoun, Nasredine Semmar, Gaël De Chalendar
- **Year / Status:** 2026 (Aug). **Preprint**.
- **Research problem:** Need for a lightweight, reference-free, black-box hallucination detector.
- **Method:** Splits text into atomic claims and checks each with a compact encoder entailment model against source chunks **at multiple scales**. An **asymmetric scoring rule** flags a response if any single claim is strongly contradicted. A search snippet says per-claim scores are combined with a geometric mean (confirm in the paper).
- **Dataset(s):** Four benchmarks, not named in the abstract (unverified).
- **Metrics:** Unverified from the abstract.
- **Main findings:** With 4-bit backbones on consumer hardware, it beats comparable generative and embedding baselines on 3 of 4 benchmarks. Stable across model families. Produces an audit trail that links each error to a source span.
- **Limitations (my analysis):** Preprint. The abstract describes the method as reference-free but compares claims against source chunks, so the exact setting needs checking in the paper.
- **Granularity:** Claim against multi-scale evidence, aggregated to response.
- **Relevance:** **Very high.** A multi-scale NLI with claim-to-response aggregation, the closest methodological neighbor to an encoder-based multi-level design.
- **Source:** https://arxiv.org/abs/2608.05823

### 27. Enoki: Efficient Multi-Level Hallucination Detection
- **Authors:** Elisei Rykov, Timur Ionov, Nikolay Ivanov, Maksim Savkin, Maksim Makarenko, Alexander Panchenko, Vasily Konovalov, Julia Belikova
- **Year / Status:** 2026 (Sep). **Preprint**.
- **Research problem:** Detectors work at a single level: claim-level methods identify factual units and span-level methods locate unsupported text. Combining them is costly.
- **Method:** An Open Information Extraction framework. It extracts text-anchored relational facts, verifies them against evidence, and maps unsupported facts back to spans, so one representation serves claim-level verification and span-level localization. Extraction can be LLM-, encoder- or rule-based, trading accuracy against cost.
- **Dataset(s):** The new EnokiQA dataset, with aligned claim-level and span-level annotations.
- **Metrics:** Unverified from the abstract.
- **Main findings:** Competitive with strong claim-level systems at lower cost. Better span- and entity-level localization (per the authors).
- **Limitations (my analysis):** Preprint. Covers claim, span and entity levels, but not sentence- or response-level consistency.
- **Granularity:** Claim, span and entity (multi-level).
- **Relevance:** **Very high.** Explicitly titled "multi-level" hallucination detection. It must be cited and differentiated.
- **Source:** https://arxiv.org/abs/2609.00581

### 28. Mycelium: A Meta-Study of Hallucination Detection Across Provenance, Typology, and Granularities
- **Authors:** Julia Belikova, Elisei Rykov
- **Year / Status:** 2026 (Oct). **Preprint**. The arXiv page lists DOI 10.1007/978-3-032-41546-2_17, which suggests a Springer proceedings chapter, but the venue is unverified.
- **Research problem:** Detection scores are not comparable across benchmarks because those benchmarks define and measure hallucination differently.
- **Method:** Organizes benchmarks along three axes: provenance, typology and granularity (the annotation and evaluation unit). Proposes Span Coverage F1, a containment-based span metric.
- **Dataset(s):** A meta-study of existing benchmarks.
- **Metrics:** Span Coverage F1 (proposed).
- **Main findings:** Construction, annotation and evaluation choices shape the prediction task. Span annotation boundaries can substantially change results. Cross-benchmark comparisons are limited, and generalization across conditions should be evaluated explicitly. A search snippet adds that localized predictions can be aggregated upward, but response-level predictions cannot be decomposed without an extra step (confirm in the paper).
- **Limitations:** No new detector.
- **Granularity:** Taxonomy covering response, span, claim and multi-level formulations.
- **Relevance:** **High.** Provides the vocabulary and a warning about evaluating across granularities. Useful for the related-work framing.
- **Source:** https://arxiv.org/abs/2610.33608

### Related pointer (Part B scope; verified, listed for the granularity finding only)
- **Fine-Grained Uncertainty Quantification for Long-Form Language Model Outputs: A Comparative Study**, by Bouchard, Chauhan, Bajaj and Skarbrevik. 2026, **TMLR 2026** per the arXiv comments. It proposes a taxonomy of decomposition unit x unit scorer x aggregation into a response score. Findings: claim-level scoring generally beats sentence-level scoring, and claim-response entailment matches or beats more complex claim scorers. https://arxiv.org/abs/2602.17431

### Benchmark with segment-level labels (overlaps Part B; kept for granularity)
- **FELM: Benchmarking Factuality Evaluation of Large Language Models**, by Shiqi Chen, Yiran Zhao, Jinghan Zhang, et al. (7 authors). **Peer-reviewed**, NeurIPS 2023 Datasets and Benchmarks Track (per arXiv comments).
  - LLM responses carry segment-level factuality labels, error types and reference links. Domains run from world knowledge to math and reasoning.
  - Finding: retrieval helps, but current LLM evaluators are "far from satisfactory to faithfully detect factual errors."
  - Granularity: segment and response.
  - https://arxiv.org/abs/2310.00741

---

## Synthesis: is multi-granularity detection already covered?

1. **Single-level verification is mature at every level.** Response-level judges include Lynx and AlignScore used holistically. Sentence-level work includes SummaC, MiniCheck and FactCC. Claim-level work includes FActScore, SAFE, VeriScore, FENICE, FacTool and RefChecker. Token- and span-level work includes Zhou et al. 2021, FAVA and LettuceDetect.
2. **Aggregation across levels is mostly a fixed heuristic.**
   - SummaC aggregates sentence pairs with max/mean or a learned convolution.
   - FActScore averages support labels.
   - SAFE uses F1@K.
   - HallDetect uses an asymmetric "any claim contradicted" rule.
   - The search results also describe a worst-claim rule in MetaRAG (not verified, see below).

   I found no verified paper that *learns* a fusion of response-, sentence- and claim-level consistency signals, or that tests whether such a fusion beats each single level. Bouchard et al. (TMLR 2026) name aggregation as a design axis but compare sentence- and claim-level scoring rather than combining them.
3. **Evidence on which granularity is best is mixed.**
   - RefChecker reports triplets beat response, sentence and sub-sentence units.
   - Bouchard et al. report claim-level beats sentence-level.
   - Molecular Facts and Wanner et al. show that atomic units can lose context and that decomposition choices change scores.

   Together, this argues for combining levels rather than picking the finest one.
4. **Directly competing 2026 preprints exist.** RT4CHART (claim to span to answer, hierarchical), Enoki (claim + span + entity, "multi-level") and HallDetect (claim vs. multi-scale evidence, aggregated to response) are the closest prior work. None of the three, as described in its abstract, jointly models **response + sentence + claim** semantic consistency as complementary signals. All are preprints. Factcheck-Bench (Findings of EMNLP 2024) supplies aligned claim, sentence and document labels for evaluation.
5. **Gap statement (my analysis):** "Multi-level" is not new as a term (Enoki) or as a hierarchical pipeline (RT4CHART). Still, a principled, evaluated combination of response-, sentence- and claim-level consistency scores is not covered by any verified, peer-reviewed work I found. The paper should position itself explicitly against RT4CHART, Enoki, HallDetect and FactSelfCheck.

---

## Tried but could not verify, or dropped

- **HHEM (Vectara):** no standalone paper found. Only the Hugging Face model card (https://huggingface.co/vectara/hallucination_evaluation_model) and mentions in other papers (e.g. arXiv 2505.04847, which cites it as "Bao et al., 2024"). Not catalogued as a paper; the citation "Bao et al., 2024" is **unverified**.
- **FacTool venue:** no peer-reviewed venue found. Kept as a Preprint.
- **RefChecker, Lynx, LettuceDetect venues:** no peer-reviewed venue found on the arXiv pages. Kept as Preprints. A later venue may exist (**unverified**).
- **MetaRAG (CEUR-WS Vol-4136, worst-claim aggregation):** appeared in search results only. The primary page was not checked, so it was **not catalogued**.
- **Simple Factuality Probes Detect Hallucinations in Long-Form NLG** (Han et al., Findings of EMNLP 2025): verified to exist on the Anthology. Excluded because it is a hidden-state probing method (Part B scope). Its claim- and span-level granularity is **unverified** from the abstract.
- **Mycelium venue:** a DOI is listed, but the proceedings name was not verified.
- **Exact metrics and datasets** for several papers (FactCC, AlignScore, WiCE, MiniCheck, FAVA, Claimify, Molecular Facts) are marked unverified because the abstracts do not state them. Check them in the PDFs before citing numbers.
