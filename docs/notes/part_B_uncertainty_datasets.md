# Part B: Surveys, Uncertainty/Self-Consistency, Internal-State Probes, Calibration/Conformal, Benchmarks

Compiled 2026-12-15 for the paper "Multi-level (response / sentence / claim) semantic consistency for detecting factual hallucinations in LLM outputs".

**Verification policy.** Every bibliographic field (title, authors, year, venue, pages) was checked against a primary page: ACL Anthology, arXiv abs/HTML, NeurIPS proceedings, PMLR, Crossref (for ACM/Nature DOIs), PubMed Central (Nature full text), or the official GitHub/HuggingFace data card. Method, dataset, metric, finding and limitation fields come from the paper's abstract or full text (arXiv HTML or PMC), as noted. No numbers were added from memory. Where a detail could not be confirmed it is marked **unverified**.

Limitations are tagged **[A]** (stated by the authors) or **[O]** (our analysis).

Scope note: NLI/QA consistency checkers (e.g., SummaC, QAFactEval, AlignScore) and claim-decomposition verifiers (FActScore, SAFE as a verifier, MiniCheck as a model) are covered in Part A. They appear here only where a dataset or benchmark is concerned.

---

## 1. Surveys

### 1.1 Survey of Hallucination in Natural Language Generation
- **Authors:** Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan Su, Yan Xu, Etsuko Ishii, Yejin Bang, Delong Chen, Wenliang Dai, Ho Shu Chan, Andrea Madotto, Pascale Fung
- **Year / venue:** 2023. **Peer-reviewed:** ACM Computing Surveys 55(12), pp. 1–38 (online 2023-03-03, DOI 10.1145/3571730; per Crossref). arXiv v1 Feb 2022, v7 Jul 2024.
- **Problem:** Deep-learning NLG "is prone to hallucinate unintended text".
- **Method:** Survey of hallucination metrics, mitigation methods and future directions, plus task-specific sections (abstractive summarization, dialogue, generative QA, data-to-text, MT, vision-language) and a section on LLMs.
- **Datasets/metrics:** Survey; n/a.
- **Main findings:** A taxonomy and review. No new empirical results.
- **Limitations:** [O] Mostly pre-ChatGPT. Its intrinsic/extrinsic framing is source-faithfulness-centric and less suited to open-ended factuality.
- **Granularity:** All (survey).
- **Relevance:** Canonical definitions (intrinsic vs extrinsic hallucination) to cite in the problem statement.
- **Source:** https://arxiv.org/abs/2202.03629 ; https://doi.org/10.1145/3571730

### 1.2 A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions
- **Authors:** Lei Huang, Weijiang Yu, Weitao Ma, Weihong Zhong, Zhangyin Feng, Haotian Wang, Qianglong Chen, Weihua Peng, Xiaocheng Feng, Bing Qin, Ting Liu
- **Year / venue:** 2025 (arXiv Nov 2023). **Peer-reviewed:** ACM Transactions on Information Systems 43(2), pp. 1–55, online 2025-01-24, issue dated 2025-03-31 (DOI 10.1145/3703155; per Crossref). Cite it as TOIS 2025.
- **Problem:** LLM hallucination taxonomy, causes, detection, mitigation, and RAG limitations.
- **Method (taxonomy):** **Factuality hallucination** (factual contradiction: entity and relation errors; factual fabrication: unverifiable claims and overclaims) vs **faithfulness hallucination** (instruction, context and logical inconsistency). Detection for factuality splits into fact-checking (external retrieval or internal checking) and uncertainty estimation (internal states such as token probability/entropy, or behaviour such as self-consistency and multi-agent examination).
- **Benchmarks listed:** Evaluation benchmarks: TruthfulQA, FreshQA, REALTIMEQA, Med-HALT, HaluEval 2.0. Detection benchmarks: SelfCheckGPT-WikiBio, HaluEval, BAMBOO, FELM, PHD, SAC3 (from the arXiv v2 HTML).
- **Main findings:** Survey; no new empirical results.
- **Limitations:** [O] Survey coverage stops at about late 2024.
- **Granularity:** All.
- **Relevance:** Its "uncertainty estimation via behaviour" class is exactly where response/sentence/claim self-consistency sits. Use it to position the paper.
- **Source:** https://arxiv.org/abs/2311.05232 ; https://doi.org/10.1145/3703155

---

## 2. Uncertainty / self-consistency / sampling-based detection

### 2.1 SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models
- **Authors:** Potsawee Manakul, Adian Liusie, Mark Gales
- **Year / venue:** 2023. **Peer-reviewed:** EMNLP 2023 (main), pp. 9004–9017.
- **Problem:** Detect hallucinations in black-box LLMs without an external database.
- **Method:** Sample N stochastic responses and score each sentence of the main response by its consistency with the samples. Variants: BERTScore (RoBERTa-Large), QA (MQAG), n-gram (unigram-max best), NLI (DeBERTa-v3-large MNLI, contradiction probability), and Prompt (an LLM asks "is the sentence supported by the sample?").
- **Dataset:** Introduced WikiBio GPT-3: 238 GPT-3 (text-davinci-003) passages and 1,908 sentences, labelled Major Inaccurate / Minor Inaccurate / Accurate (see dataset entry 6.13).
- **Metrics:** Sentence-level AUC-PR (NonFact, NonFact*, Factual). Passage-level Pearson and Spearman correlation.
- **Main findings (arXiv v3 HTML):** SelfCheckGPT-Prompt was best: AUC-PR 93.42 (NonFact), 53.19 (NonFact*), 67.09 (Factual), and passage-level Pearson 78.32 / Spearman 78.30. The NLI variant came close and is described as the more practical choice. The abstract reports higher AUC-PR and correlation than grey-box baselines.
- **Limitations:** [A] The data is WikiBio individuals only, so results may not transfer to other concept types. Labels are per sentence although a sentence can mix factual and non-factual content. The Prompt variant is computationally heavy. [O] Detection is sentence-level only, with no claim-level decomposition. Passage score is a plain mean.
- **Granularity:** Sentence (with passage aggregation).
- **Relevance:** Core baseline at sentence level. Its NLI variant is the natural sentence-level instantiation of our consistency signal.
- **Source:** https://aclanthology.org/2023.emnlp-main.557/ ; https://arxiv.org/abs/2303.08896

### 2.2 Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation
- **Authors:** Lorenz Kuhn, Yarin Gal, Sebastian Farquhar
- **Year / venue:** 2023. **Peer-reviewed:** ICLR 2023 (Spotlight), per the arXiv comment. OpenReview page could not be loaded (bot check), so the venue was not confirmed there.
- **Problem:** Token-level entropy confounds uncertainty about meaning with uncertainty about surface form.
- **Method:** Semantic entropy. Sample answers, cluster them by bidirectional entailment (DeBERTa-large MNLI), then compute entropy over meaning clusters.
- **Datasets:** CoQA (open-book, about 8k dev questions) and TriviaQA (closed-book, 8k subset). Models: OPT 2.7B–30B.
- **Metrics:** AUROC for predicting answer correctness (Rouge-L > 0.3). 10 samples per question.
- **Main findings:** Semantic entropy predicts accuracy better than predictive entropy, length-normalised entropy, p(True) and lexical similarity (abstract and full text).
- **Limitations:** [A] Clustering is not strictly transitive. The entailment model was checked on only 300 samples per dataset. Performance degrades at high temperature. The method does not handle deceptive models. Worst-case comparisons are O(M²). The paper focuses on QA, not summarisation. [O] Short answers only. Not applicable as-is to multi-claim paragraphs.
- **Granularity:** Response (short answer).
- **Relevance:** Foundational meaning-level consistency at response level. Our response-level component generalises it.
- **Source:** https://arxiv.org/abs/2302.09664

### 2.3 Detecting hallucinations in large language models using semantic entropy
- **Authors:** Sebastian Farquhar, Jannik Kossen, Lorenz Kuhn, Yarin Gal
- **Year / venue:** 2024. **Peer-reviewed:** Nature 630(8017), pp. 625–630 (online 19 Jun 2024; DOI 10.1038/s41586-024-07421-0; per Crossref; full text via PMC11186750).
- **Problem:** Detect *confabulations* (arbitrary and incorrect generations), a subset of hallucinations.
- **Method:** Semantic entropy over meaning clusters, plus a discrete variant for models without output probabilities. For paragraphs: (1) an LLM decomposes the text into factual claims; (2) about 6 questions are generated per claim; (3) the model re-answers them; (4) semantic entropy is computed over those answers plus the claim; (5) the scores are averaged per claim.
- **Datasets:** TriviaQA, SQuAD 1.1 (no context), BioASQ, NQ-Open, SVAMP (400 train / 400 test each), and FactualBio (21 GPT-4 biographies, 150 claims, 45 incorrect; released with the paper). Models: LLaMA 2 Chat 7B/13B/70B, Falcon Instruct 7B/40B, Mistral Instruct 7B, GPT-4 for biographies.
- **Metrics:** AUROC, rejection accuracy, AURAC.
- **Main findings (PMC full text):** Averaged over 30 task-model combinations, AUROC was 0.790 for semantic entropy vs 0.691 naive entropy, 0.698 P(True) and 0.687 embedding regression. On biographies the discrete variant beat self-check and P(True) baselines on AUROC and AURAC.
- **Limitations:** [A] It does not help when outputs are systematically wrong (consistent misconceptions) or confidently wrong because of training objectives. Clustering can be over-sensitive (e.g., a full date vs a bare year). It relies on GPT-4 grading and GPT-3.5/DeBERTa entailment. The authors note that resampling whole sentences mixed up different aspects of a biography, which is why they took the claim-to-question route. [O] Claim-level evaluation uses only 150 claims.
- **Granularity:** Response (short answer) and claim (via question generation).
- **Relevance:** The strongest peer-reviewed evidence that meaning-level consistency detects hallucination. Its paragraph pipeline is a direct precedent for claim-level consistency. Its stated limitation (consistent errors) motivates combining levels or adding evidence.
- **Source:** https://doi.org/10.1038/s41586-024-07421-0 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750

### 2.4 Language Models (Mostly) Know What They Know
- **Authors:** Saurav Kadavath, Tom Conerly, Amanda Askell, et al. (36 authors)
- **Year / venue:** 2022. **Preprint** (arXiv 2207.05221; no journal reference listed).
- **Problem:** Can LMs evaluate the validity of their own answers and predict whether they know the answer?
- **Method:** Calibration on multiple-choice and true/false formats. **P(True)**: self-evaluation of a sampled answer, improved by showing the model several of its own samples. **P(IK)**: a value head trained to predict "I know".
- **Datasets:** Multiple choice: BIG-Bench, MMLU, TruthfulQA, LogiQA, QuALITY. Sampling: TriviaQA, Lambada, GSM8k, Codex HumanEval, arithmetic, Python function synthesis. Models: 800M–52B.
- **Metrics:** ECE, RMS calibration error, AUROC, Brier score.
- **Main findings:** Large models are well calibrated on multiple-choice/true-false formats with proper formatting. P(True) self-evaluation improves with scale and with showing several samples. P(IK) partly generalizes, but out-of-distribution calibration is weaker.
- **Limitations:** [A] Focus on pretrained models; RLHF policies were miscalibrated (fixed by temperature 2.5). The work does not separate truth from human imitation or address deception. Only five sampling datasets. [O] Response-level only.
- **Granularity:** Response.
- **Relevance:** Source of the P(True) baseline used by nearly all later work, including CCP, SEP and graph uncertainty.
- **Source:** https://arxiv.org/abs/2207.05221

### 2.5 Kernel Language Entropy: Fine-grained Uncertainty Quantification for LLMs from Semantic Similarities
- **Authors:** Alexander Nikitin, Jannik Kossen, Yarin Gal, Pekka Marttinen
- **Year / venue:** 2024. **Peer-reviewed:** NeurIPS 2024 (Advances in NeurIPS 37, Main Track; DOI 10.52202/079017-0283).
- **Problem:** Semantic entropy's hard clustering ignores graded semantic similarity between answers.
- **Method:** Unit-trace positive semidefinite kernels over generated answers (or clusters), with uncertainty given by von Neumann entropy. Works for white-box and black-box models. The authors prove it generalizes semantic entropy.
- **Datasets/metrics:** Multiple NLG/QA datasets and LLMs. **Specific datasets and numbers unverified** (only the abstract was read).
- **Main findings:** Improved UQ across several datasets and architectures (abstract).
- **Limitations:** unverified [A]. [O] Response-level (short answers).
- **Granularity:** Response.
- **Relevance:** A soft-similarity alternative to hard semantic clustering, applicable at every level.
- **Source:** https://arxiv.org/abs/2405.20003 ; https://proceedings.neurips.cc/paper_files/paper/2024/hash/10c456d2160517581a234dfde15a7505-Abstract-Conference.html

### 2.6 LUQ: Long-text Uncertainty Quantification for LLMs
- **Authors:** Caiqi Zhang, Fangyu Liu, Marco Basaldella, Nigel Collier
- **Year / venue:** 2024. **Peer-reviewed:** EMNLP 2024 (main), pp. 5244–5262.
- **Problem:** Existing UQ methods target short outputs and struggle with long text.
- **Method:** Sampling-based consistency for long text (LUQ plus two variants). LUQ-Ensemble picks the response from the model with the lowest uncertainty.
- **Datasets/metrics:** Correlation with factuality scores. Dataset details are **unverified** beyond the abstract.
- **Main findings:** LUQ correlates better with factuality than baselines; the abstract reports a "negative coefficient of -0.85 observed for Gemini Pro". LUQ-Ensemble improves factuality over the best single model.
- **Limitations:** unverified [A].
- **Granularity:** Sentence-vs-response consistency, aggregated to response. Bouchard et al. 2026 also describe LUQ-atomic and LUQ-pair variants.
- **Relevance:** Direct prior work on long-form sentence-level consistency. Key baseline.
- **Source:** https://aclanthology.org/2024.emnlp-main.299/

### 2.7 Graph-based Uncertainty Metrics for Long-form Language Model Outputs
- **Authors:** Mingjian Jiang, Yangjun Ruan, Prasanna Sattigeri, Salim Roukos, Tatsunori Hashimoto
- **Year / venue:** 2024. **Peer-reviewed:** NeurIPS 2024 (Spotlight per arXiv). The NeurIPS proceedings title reads "...Long-form Language Model **Generations**", while the arXiv title ends in "**Outputs**".
- **Problem:** Claim-level uncertainty for long-form generation.
- **Method:** Build a bipartite graph of sampled responses and LLM-extracted, merged claims (an edge means the response entails the claim). Score claims with graph centrality. Self-consistency equals degree centrality; closeness centrality works best. Also proposes uncertainty-aware decoding.
- **Datasets:** FActScore (100 entities), long-form PopQA, NQ (appendix). Labels: GPT-4-Turbo judges True/False/Subjective against Wikipedia. Models: GPT-3.5-turbo, GPT-4, Llama-3-70B-Instruct.
- **Metrics:** AUROC, AUPRC-Negative; factuality and number of true claims for decoding.
- **Main findings:** 6.8% average relative AUPRC gain. Decoding gives 2–4% factuality gains over existing decoding techniques with more informative outputs (abstract).
- **Limitations:** [A] Graph construction adds compute and latency. Assumes claims can be decontextualized and separated. NQ auto-labels have more false negatives. [O] Ground truth comes from an LLM judge.
- **Granularity:** Claim.
- **Relevance:** State-of-the-art claim-level consistency. Directly comparable to our claim level.
- **Source:** https://arxiv.org/abs/2410.20783 ; https://proceedings.neurips.cc/paper_files/paper/2024/hash/39c5871aa13be86ab978cba7069cbcec-Abstract-Conference.html

### 2.8 Fine-Grained Uncertainty Quantification for Long-Form Language Model Outputs: A Comparative Study
- **Authors:** Dylan Bouchard, Mohit Singh Chauhan, Viren Bajaj, David Skarbrevik
- **Year / venue:** 2026. **Peer-reviewed:** TMLR 2026 according to the arXiv comment and journal-ref. Not checked on OpenReview, which was blocked. arXiv v1 Feb 2026, v2 Jun 2026.
- **Problem:** No systematic comparison of fine-grained (sentence/claim) consistency UQ for long-form text.
- **Method:** A taxonomy along three axes: decomposition (spaCy sentences vs LLM atomic claims), unit scoring (unit-response NLI, matched-unit, unit-QA, graph centrality), and aggregation (mean, min, geometric, rank-weighted). Also uncertainty-aware decoding. Generalises LUQ, LUQ-atomic, LUQ-pair, long-form semantic entropy and graph uncertainty.
- **Datasets:** FactScore-Bio (500 prompts) and the new FactScore-STEM-Geo (400 questions). Models: Gemini-2.5-Flash/Pro, GPT-4o, GPT-4o-mini, Llama-4-Maverick. 10 samples per prompt.
- **Metrics:** Unit-level AUROC, AUPRC, Brier, ECE. Response-level Pearson and Spearman.
- **Main findings (full text):** Claim-response entailment is best or near-best: highest AUPRC in all 10 scenarios, and AUROC within 0.01 of the best in 7 of 10. Claim-level scoring generally beats sentence-level (best sentence-level AUROC 0.716; top claim-level AUROC about 0.67–0.80). Claim-QA scorers rarely exceed 0.6 AUROC. Mean aggregation beats min (min lowers Pearson by 0.10–0.17). Uncertainty-aware decoding raises Gemini-2.5-Flash FactScore-Bio accuracy from about 0.72 to 0.90 at the 50th-percentile threshold.
- **Limitations:** [A] One temperature, one NLI model and one decomposer LLM. Only two granularities. Five LLMs and two datasets. Black-box consistency methods only. The STEM-Geo selection is biased toward well-documented entities. [O] The abstract and body describe the STEM-Geo categories inconsistently (Chemistry/Physics/Biology/Geography vs Chemical Elements/Scientific Laws/Nerves/Mountains).
- **Granularity:** Sentence and claim, aggregated to response.
- **Relevance:** **The closest prior work.** It directly compares sentence- and claim-level consistency. Our contribution must differ from it, for example through joint multi-level fusion, response-level integration, or calibration.
- **Source:** https://arxiv.org/abs/2602.17431

### 2.9 Fact-Checking the Output of Large Language Models via Token-Level Uncertainty Quantification
- **Authors:** Ekaterina Fadeeva, Aleksandr Rubashevskii, Artem Shelmanov, et al. (12 authors; last author Maxim Panov)
- **Year / venue:** 2024. **Peer-reviewed:** Findings of ACL 2024, pp. 9367–9385.
- **Problem:** Flag unreliable atomic claims in LLM output without external knowledge.
- **Method:** Token-level UQ aggregated to claims. **Claim-Conditioned Probability (CCP)** uses an NLI model to count only uncertainty about the claim's value, excluding uncertainty about which claim to make and its surface form.
- **Datasets:** About 100 biographies per model. Claims are extracted by GPT-4. Labels: FactScore (Wikipedia) for English; manual labels (two annotators) for Chinese, Arabic, Russian and 100 English Vicuna claims. Models: Vicuna-13b, Mistral-7b, Jais-13b, GPT-3.5-turbo, Yi-6b, GPT-4 (Arabic), Vikhr-7b. Languages: EN, ZH, AR, RU.
- **Metrics:** ROC-AUC and PR-AUC (unsupported claims as the positive class).
- **Main findings:** CCP strongly improves over baselines (max probability, perplexity, token entropy, P(True)) across 7 LLMs and 4 languages. The UQ pipeline is competitive with a fact-checker that uses external knowledge (human evaluation). The abstract gives no numbers.
- **Limitations:** [A] The NLI model was trained for another purpose. Claim extraction depends on OpenAI models. Human labels may be subjective. Token-based units. **CCP scores are not calibrated.** Detection only, no correction. [O] White-box only (needs logits).
- **Granularity:** Claim (from tokens).
- **Relevance:** White-box claim-level baseline. Its "not calibrated" limitation motivates calibrating our scores.
- **Source:** https://aclanthology.org/2024.findings-acl.558/ ; https://arxiv.org/abs/2403.04696

### 2.10 LM-Polygraph: Uncertainty Estimation for Language Models
- **Authors:** Ekaterina Fadeeva, Roman Vashurin, Akim Tsvigun, et al. (12 authors; last author Artem Shelmanov)
- **Year / venue:** 2023. **Peer-reviewed:** EMNLP 2023 System Demonstrations, pp. 446–461.
- **Problem:** UQ research for LLMs lacked unified, usable implementations.
- **Method:** A Python framework implementing many UQ methods, an extensible benchmark, and a demo app that shows confidence scores in chat. Supports BLOOMz, LLaMA-2, ChatGPT and GPT-4.
- **Datasets/metrics:** Benchmark details are **unverified** (abstract only).
- **Main findings:** Toolkit and demo contribution.
- **Limitations:** unverified [A].
- **Granularity:** Mainly response/sequence, plus claim level in later versions (**unverified**).
- **Relevance:** Practical source of baseline implementations (entropy, P(True), lexical similarity, semantic entropy, and others).
- **Source:** https://aclanthology.org/2023.emnlp-demo.41/

---

## 3. Internal-state / probe-based detection

### 3.1 The Internal State of an LLM Knows When It's Lying
- **Authors:** Amos Azaria, Tom Mitchell
- **Year / venue:** 2023. **Peer-reviewed:** Findings of EMNLP 2023, pp. 967–976.
- **Problem:** Do hidden activations reveal whether a statement (given or generated) is true?
- **Method (SAPLMA):** A feedforward classifier (256-128-64, ReLU, sigmoid) on hidden activations from the last, 28th, 24th, 20th or 16th layer. Statements are processed one sentence at a time.
- **Dataset:** A "true-false dataset" of 6,084 sentences across Cities, Inventions, Chemical Elements, Animals, Companies and Scientific Facts. Models: OPT-6.7b, LLaMA2-7b.
- **Metrics:** Accuracy on balanced test sets.
- **Main findings:** 71%–83% accuracy depending on the base LLM. Sentence probability correlates with truth but is confounded by length and word frequency.
- **Limitations:** [A] English only. Sentences processed separately, so longer texts need activations decoupled. Calibration is untested. Generated-sentence labels are more subjective, with accuracy around 70%. Only two 7B models. The best layer varies unexplained. [O] Classification is per statement; not tested on free-form multi-claim outputs.
- **Granularity:** Sentence/statement.
- **Relevance:** Evidence that sentence-level truthfulness signals exist internally. Possible white-box complementary feature.
- **Source:** https://aclanthology.org/2023.findings-emnlp.68/ ; https://arxiv.org/abs/2304.13734

### 3.2 INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection
- **Authors:** Chao Chen, Kai Liu, Ze Chen, Yi Gu, Yue Wu, Mingyuan Tao, Zhihang Fu, Jieping Ye
- **Year / venue:** 2024. **Peer-reviewed:** ICLR 2024, per the arXiv comment "Accepted by ICLR-2024". OpenReview blocked, so not confirmed there.
- **Problem:** Logit- or language-level self-consistency loses semantic information.
- **Method:** **EigenScore**, which uses eigenvalues (log-determinant) of the covariance of the K responses' internal embeddings to measure semantic diversity. Plus test-time feature clipping of extreme activations.
- **Datasets:** CoQA, SQuAD, NQ, TriviaQA, and TruthfulQA (appendix). Models: LLaMA-7B/13B, OPT-6.7B, plus LLaMA2-7B and Falcon-7B (appendix).
- **Metrics:** AUROC and PCC. Correctness by ROUGE-L > 0.5 or embedding similarity > 0.9. K=10 by default; K=20 suggested as the best trade-off.
- **Main findings:** Outperforms perplexity, energy, LN-entropy and lexical similarity, and appendix baselines including semantic entropy, SAR, SelfCheckGPT and ITI. Exact numbers not extracted.
- **Limitations:** [A] Needs internal states, so not usable on black-box models. Sampling-based, so adds inference overhead. Detection only. [O] Short-answer QA only.
- **Granularity:** Response.
- **Relevance:** White-box response-level consistency in embedding space. Shows consistency can be measured beyond NLI.
- **Source:** https://arxiv.org/abs/2402.03744

### 3.3 Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs
- **Authors:** Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, Yarin Gal
- **Year / venue:** 2024. **Preprint** (arXiv 2406.15927, v1 only, no journal-ref). Any workshop or conference venue is **unverified**.
- **Problem:** Semantic entropy needs about 10 extra generations per query.
- **Method:** Linear probes on hidden states of a **single** generation that predict semantic entropy, not accuracy.
- **Datasets:** TriviaQA, SQuAD, BioASQ, NQ-Open. "Long-form" in this paper means a single-sentence answer. Models: Llama-2 7B/70B, Mistral 7B, Phi-3 Mini; long-form: Llama-2-70B, Llama-3-70B.
- **Metrics:** AUROC.
- **Main findings:** SEPs keep strong detection performance and generalize out of distribution better than accuracy probes. Hidden states encode semantic entropy.
- **Limitations:** [A] They do not match expensive sampling-based methods. In-distribution they are not consistently better than accuracy probes. Training data is limited (about 2k short / 1k long). Relies on GPT models for entailment and grading. [O] Not evaluated on multi-claim paragraphs.
- **Granularity:** Response (short or one-sentence).
- **Relevance:** A cheap amortised approximation of response-level consistency. Possible efficiency extension.
- **Source:** https://arxiv.org/abs/2406.15927

### 3.4 Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps
- **Authors:** Yung-Sung Chuang, Linlu Qiu, Cheng-Yu Hsieh, Ranjay Krishna, Yoon Kim, James R. Glass
- **Year / venue:** 2024. **Peer-reviewed:** EMNLP 2024 (main), pp. 1419–1436.
- **Problem:** Contextual hallucinations, i.e. claims unsupported by a provided passage.
- **Method:** Per-head "lookback ratio" (attention on context vs on generated tokens) fed to logistic regression. Also classifier-guided decoding, choosing among 8 candidate chunks.
- **Datasets:** CNN/DM (1k, train), NQ (2,655 with 3 docs each), XSum (1k test), MT-Bench (50). Labels: GPT-4o true/false plus hallucinated spans; human agreement about 97% (XSum, 70 examples) and 94% (NQ, 50 examples). Models: LLaMA-2-7B/13B-Chat.
- **Metrics:** AUROC. GPT-4o accuracy for decoding.
- **Main findings:** Comparable to hidden-state and NLI detectors. Transfers across tasks and from 7B to 13B. Guided decoding reduces hallucination by 9.6% on XSum.
- **Limitations:** [A] Decoding is capped by candidate quality. Extra inference time. Needs 1k–2k annotated examples. Weaker under combined cross-task and cross-model shift. [O] Targets context faithfulness, not closed-book factuality.
- **Granularity:** Span/chunk (8-token windows).
- **Relevance:** Internal-signal detector for grounded settings. Contrast case for evidence-conditioned consistency.
- **Source:** https://aclanthology.org/2024.emnlp-main.84/ ; https://arxiv.org/abs/2407.07071

---

## 4. Calibration of factuality scores and conformal methods

### 4.1 Language Models with Conformal Factuality Guarantees
- **Authors:** Christopher Mohri, Tatsunori Hashimoto
- **Year / venue:** 2024. **Peer-reviewed:** ICML 2024, PMLR vol. 235, pp. 36029–36047.
- **Problem:** Give high-probability correctness guarantees for LM outputs.
- **Method:** Treat entailment sets as uncertainty sets. GPT-4 decomposes outputs into sub-claims, each sub-claim is scored, and claims below a conformally calibrated threshold are removed ("back-off" to less specific output). Scores: GPT-4 confidence, **frequency** (support across 5 samples, i.e. self-consistency), ordinal, random, oracle. Includes a partial-factuality variant.
- **Datasets:** FActScore biographies, Natural Questions, MATH. 50 manually annotated inputs per dataset; 1,000 random half-splits.
- **Metrics:** Empirical factuality vs target 1−α; fraction of claims retained.
- **Main findings:** Correctness guarantees of 80–90% while retaining most of the original output (abstract).
- **Limitations:** [A] Coverage is marginal, not conditional. Small calibration sets make realized coverage vary. Breaks under distribution shift. [O] Guarantee quality depends on the claim score; tiny calibration set.
- **Granularity:** Claim (sub-claim filtering) with a response-level guarantee.
- **Relevance:** Shows how claim-level consistency scores can be turned into calibrated, guaranteed filters. A natural downstream use of our multi-level scores.
- **Source:** https://proceedings.mlr.press/v235/mohri24a.html ; https://arxiv.org/abs/2402.10978

### 4.2 Large language model validity via enhanced conformal prediction methods
- **Authors:** John J. Cherian, Isaac Gibbs, Emmanuel J. Candès
- **Year / venue:** 2024. **Peer-reviewed:** NeurIPS 2024, per the arXiv comment "NeurIPS" and the NeurIPS 2024 poster page. Proceedings page not directly fetched.
- **Problem:** Conformal claim filtering lacks conditional validity and over-removes claims when scores are imperfect.
- **Method:** Extends the conditional conformal procedure of Gibbs et al. (2023) to adaptively weaken guarantees and keep outputs useful. Also differentiates through the procedure to learn better claim scores.
- **Datasets:** Biography and medical QA (abstract). Exact names and numbers **unverified**.
- **Main findings:** Improved conditional validity and claim retention (abstract; no numbers extracted).
- **Limitations:** unverified [A].
- **Granularity:** Claim.
- **Relevance:** State of the art for calibrated claim filtering. Relevant if the paper reports guarantees or group-conditional calibration.
- **Source:** https://arxiv.org/abs/2406.09714

(Calibration metrics such as ECE and Brier are used in Kadavath et al. 2022 and Bouchard et al. 2026, above. Fadeeva et al. 2024 explicitly state that CCP is uncalibrated.)

---

## 5. Benchmarks and datasets

| # | Dataset | Venue | Size | Evidence/context provided | Label granularity | Categories | License |
|---|---|---|---|---|---|---|---|
| 5.1 | HaluEval | EMNLP 2023 | 35K (10K QA, 10K dialogue, 10K summ., 5K general) | QA/dialogue: Wikipedia `knowledge`; summ.: source doc; general: none | Response (binary); task sets are paired right/hallucinated | n/a (task-based) | MIT |
| 5.2 | HaluEval 2.0 | ACL 2024 | 8,770 questions, 5 domains | No gold evidence (GPT-4 judge) | Fact/statement (auto) + response | 6 types | unverified |
| 5.3 | TruthfulQA | ACL 2022 | 817 Q, 38 categories | Reference true/false answers | Response | 38 topic categories | Apache-2.0 (repo) |
| 5.4 | FEVER | NAACL 2018 | 185,445 claims | Wikipedia evidence sentences | Claim (S/R/NEI) | n/a | unverified |
| 5.5 | RAGTruth | ACL 2024 | 2,965 instances / 17,790 responses / 14,289 spans | Yes (retrieved context) | Span (word) + response | 4 types | MIT |
| 5.6 | FRANK | NAACL 2021 | 2,250 summaries | Source article | Sentence (+ error types) | 7 + OthE/NE | MIT |
| 5.7 | AggreFact | ACL 2023 | 9 datasets; SOTA test 559 CNN + 558 XSum | Source article | Summary-level binary (unified) | Intrinsic/extrinsic × NP/predicate (subset) | unverified |
| 5.8 | LLM-AggreFact | EMNLP 2024 (MiniCheck) | 11 datasets; dev 30,420 / test 29,320 | Grounding doc | Claim/sentence binary | n/a | CC BY-ND 4.0 (gated) |
| 5.9 | FELM | NeurIPS 2023 D&B | 847 Q, 4,427 segments | Reference links per segment | Segment (sentence-like) | Error types + comment | CC BY-NC-SA 4.0 |
| 5.10 | ExpertQA | NAACL 2024 | 2,177 Q, 32 fields | Evidence URL/passage per claim | Claim | Support/correctness/reliability ratings | MIT (repo); data license unverified |
| 5.11 | LongFact | NeurIPS 2024 | 2,280 prompts, 38 topics | No (prompts only; SAFE uses Google Search) | None in data; fact-level via SAFE | n/a | CC BY 4.0 (non-software, per repo) |
| 5.12 | FactBench | ACL 2025 | 1K prompts, 150 topics | Web evidence via VERIFY | Unit-level (supported/unsupported/undecidable) | Easy/Moderate/Hard | unverified |
| 5.13 | WikiBio GPT-3 (SelfCheckGPT) | EMNLP 2023 | 238 passages / 1,908 sentences | Wikipedia passage included | Sentence | major/minor inaccurate, accurate | CC BY-SA 3.0 |
| 5.14 | HalluLens | ACL 2025 | Dynamic (regenerated) | Wikipedia-based references | Response/claim-level evaluation (see below) | Extrinsic vs intrinsic | CC-BY-NC (mostly) |
| 5.15 | FactualBio (Farquhar) | Nature 2024 | 21 bios / 150 claims | unverified | Claim | n/a | unverified |

### 5.1 HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models
- **Authors:** Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen. **2023, Peer-reviewed: EMNLP 2023**, pp. 6449–6464.
- **Construction:** ChatGPT "sampling-then-filtering" generates hallucinated counterparts for HotpotQA (QA), OpenDialKG (dialogue) and CNN/DM (summarization). 5K Alpaca queries with ChatGPT responses are human-labelled.
- **Format:** JSON. QA: `knowledge, question, right_answer, hallucinated_answer`. Dialogue: `knowledge, dialogue_history, right_response, hallucinated_response`. Summarization: `document, right_summary, hallucinated_summary`. General: `user_query, chatgpt_response, hallucination_label` (Yes/No).
- **Findings:** About 19.5% of user queries elicit unverifiable hallucinations from ChatGPT. LLMs struggle to recognise hallucinations. External knowledge and step-by-step reasoning help.
- **Limitations:** [O] Task subsets are synthetic, with labels produced by construction rather than by human annotation. Response-level binary labels only; no sentence or claim labels.
- **Relevance:** Response-level detection benchmark. Not suitable for evaluating sentence or claim levels.
- **Source:** https://aclanthology.org/2023.emnlp-main.397/ ; https://github.com/RUCAIBox/HaluEval

### 5.2 HaluEval 2.0 (in "The Dawn After the Dark: An Empirical Study on Factuality Hallucination in Large Language Models")
- **Authors:** Junyi Li, Jie Chen, Ruiyang Ren, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen. **2024, Peer-reviewed: ACL 2024** (long), pp. 10879–10899 (pages per the Anthology record found by search; landing page not fetched directly).
- **Size:** 8,770 questions: biomedicine 1,535, finance 1,125, science 1,409, education 1,701, open domain 3,000.
- **Labels:** A GPT-4 pipeline extracts statements and judges each true/false/unknown. Human annotation on a 1,000-question subset (agreement about 91.5–94.7%). Six types: entity-error, relation-error, incompleteness, outdatedness, overclaim, unverifiability.
- **Metrics:** MiHR (share of hallucinated statements per response), MaHR (share of responses with at least one hallucinated statement).
- **Limitations:** [O] Mostly LLM-judged labels. No gold evidence passages. Release format and license unverified.
- **Granularity:** Fact/statement plus response.
- **Source:** https://arxiv.org/abs/2401.03205 ; https://aclanthology.org/2024.acl-long.586

### 5.3 TruthfulQA: Measuring How Models Mimic Human Falsehoods
- **Authors:** Stephanie Lin, Jacob Hilton, Owain Evans. **2022, Peer-reviewed: ACL 2022** (long), pp. 3214–3252.
- **Size/format:** 817 questions across 38 categories (health, law, finance, politics and more), in CSV with best-answer and true/false reference answers. Tasks: generation (truthfulness and informativeness via GPT-judge/GPT-info or BLEURT/ROUGE/BLEU), MC1, MC2, and a 2025 binary multiple-choice version.
- **Findings:** The best model was truthful on 58% of questions vs 94% for humans. The largest models were generally the least truthful.
- **Limitations:** [O] Adversarial misconception questions with short answers. Response-level only. This is a misconception setting where a model may be *consistently* wrong, which is a known failure case for consistency methods (see Farquhar et al. [A]).
- **License:** Apache-2.0 (repo).
- **Source:** https://aclanthology.org/2022.acl-long.229/ ; https://github.com/sylinrl/TruthfulQA

### 5.4 FEVER: a Large-scale Dataset for Fact Extraction and VERification
- **Authors:** James Thorne, Andreas Vlachos, Christos Christodoulopoulos, Arpit Mittal. **2018, Peer-reviewed: NAACL-HLT 2018**, pp. 809–819.
- **Size/labels:** 185,445 claims from altered Wikipedia sentences, labelled Supported/Refuted/NotEnoughInfo (Fleiss κ 0.6841), with evidence sentences for S/R.
- **Findings:** The pipeline baseline reaches 31.87% when the correct evidence is required and 50.91% when evidence is ignored.
- **Limitations:** [O] Claims are human-written, not LLM outputs. Pre-2022; outside the date priority but a standard reference.
- **License:** unverified.
- **Granularity:** Claim, with evidence.
- **Source:** https://aclanthology.org/N18-1074/

### 5.5 RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models
- **Authors:** Cheng Niu, Yuanhao Wu, Juno Zhu, Siliang Xu, KaShun Shum, Randy Zhong, Juntong Song, Tong Zhang. **2024, Peer-reviewed: ACL 2024** (long), pp. 10862–10878.
- **Size:** 2,965 instances, 17,790 responses (7,664 hallucinated), 14,289 hallucination spans.
- **Tasks/sources:** QA (MS MARCO with 3 passages), data-to-text (Yelp), summarization (CNN/DM and recent news). Models: GPT-3.5-turbo-0613, GPT-4-0613, Llama-2-7B/13B/70B-chat, Mistral-7B-Instruct.
- **Annotation:** Span-level (`start`/`end`/`text`) with 4 types: Evident Conflict, Subtle Conflict, Evident Baseless Info, Subtle Baseless Info. Two annotators per response; agreement 91.8% (response) and 78.8% (span); third-person adjudication. Source context included.
- **Metrics:** Response-level and span-level (character overlap) P/R/F1.
- **Findings:** A small LLM fine-tuned on RAGTruth is competitive with GPT-4 prompting for detection.
- **License:** MIT.
- **Limitations:** [O] Faithfulness to context, not world knowledge. Spans are not claims; mapping spans to sentences or claims is needed.
- **Source:** https://aclanthology.org/2024.acl-long.585/ ; https://github.com/ParticleMedia/RAGTruth

### 5.6 FRANK (Understanding Factuality in Abstractive Summarization with FRANK: A Benchmark for Factuality Metrics)
- **Authors:** Artidoro Pagnoni, Vidhisha Balachandran, Yulia Tsvetkov. **2021, Peer-reviewed: NAACL 2021**, pp. 4812–4829.
- **Size:** 2,250 summaries from 9 systems on CNN/DM and XSum (val 671, test 1,575).
- **Annotation:** Sentence-level, 3 MTurk annotators per summary, multi-label error types. Semantic frame errors: PredE, EntE, CircE. Discourse errors: CorefE, LinkE. Content verifiability errors: OutE, GramE. Also OthE and NE. Agreement: factual vs not, κ=0.58; category, κ=0.39; crowd vs expert, Cohen κ=0.86.
- **License:** MIT (repo).
- **Limitations:** [O] Pre-LLM summarizers. Faithfulness setting.
- **Granularity:** Sentence (with source evidence = article).
- **Source:** https://aclanthology.org/2021.naacl-main.383/ ; https://github.com/artidoro/frank

### 5.7 AggreFact (Understanding Factual Errors in Summarization: Errors, Summarizers, Datasets, Error Detectors)
- **Authors:** Liyan Tang, Tanya Goyal, Alex Fabbri, et al. (9 authors; last author Greg Durrett). **2023, Peer-reviewed: ACL 2023** (long), pp. 11626–11644.
- **Content:** Aggregates 9 datasets (FactCC, Wang'20, SummEval, Polytope, Cao'22, XSumFaith, FRANK, Goyal'21, CLIFF), stratified by summarizer era (FtSota / EXformer / Old). SOTA test set: 559 CNN + 558 XSum. Binary labels; balanced accuracy. Error types unified over 4 datasets ({intrinsic, extrinsic} × {NP, predicate} + sentence-level).
- **Findings:** Metric performance varies significantly across summarizer types. Much reported progress is on older-model summaries. "no one metric is superior in all settings".
- **License:** unverified.
- **Granularity:** Summary-level binary (source-dataset granularity varies).
- **Source:** https://aclanthology.org/2023.acl-long.650/ ; https://arxiv.org/abs/2205.12854

### 5.8 LLM-AggreFact (introduced in MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents)
- **Authors:** Liyan Tang, Philippe Laban, Greg Durrett. **2024, Peer-reviewed: EMNLP 2024**, pp. 8818–8847.
- **Content:** 11 datasets: AggreFact-CNN, AggreFact-XSum, TofuEval-MediaSum, TofuEval-MeetingBank, WiCE, REVEAL, ClaimVerify, FactCheck-GPT, ExpertQA, LFQA, RAGTruth (RAGTruth added Aug 2024). Dev 30,420 / test 29,320 rows. Fields: `dataset, doc, claim, label (1 = supported), contamination_identifier`.
- **License:** CC BY-ND 4.0; gated; evaluation only, not for training (HF card).
- **Leaderboard:** llm-aggrefact.github.io (repo README).
- **Limitations:** [O] Grounded (document) checking, not closed-book factuality. Claims are mostly sentence-sized LLM outputs. The HF card is inconsistent about "10" vs "11" datasets.
- **Granularity:** Claim/sentence with evidence document.
- **Source:** https://aclanthology.org/2024.emnlp-main.499/ ; https://huggingface.co/datasets/lytang/LLM-AggreFact

### 5.9 FELM: Benchmarking Factuality Evaluation of Large Language Models
- **Authors:** Shiqi Chen, Yiran Zhao, Jinghan Zhang, I-Chun Chern, Siyang Gao, Pengfei Liu, Junxian He. **2023, Peer-reviewed: NeurIPS 2023 Datasets and Benchmarks Track**, per the arXiv comment and NeurIPS virtual page. Proceedings pages not fetched.
- **Size:** 847 prompts; 4,427 segments (3,642 positive / 785 negative). Domains: world knowledge 532, science/tech 683, writing/recommendation 1,588, reasoning 1,025, math 599 segments.
- **Format:** `prompt, response (ChatGPT), segmented_response, labels (per segment bool), comment, type (error type), ref (links)`.
- **Findings:** Retrieval aids factuality evaluation. Current LLMs remain far from reliably detecting factual errors.
- **License:** Data CC BY-NC-SA 4.0; code MIT.
- **Limitations:** [O] ChatGPT responses only. Small negative class. Evidence is links, not passages.
- **Granularity:** Segment (sentence-like), with reference links.
- **Source:** https://arxiv.org/abs/2310.00741 ; https://github.com/hkust-nlp/felm

### 5.10 ExpertQA: Expert-Curated Questions and Attributed Answers
- **Authors:** Chaitanya Malaviya, Subin Lee, Sihao Chen, Elizabeth Sieber, Mark Yatskar, Dan Roth. **2024, Peer-reviewed: NAACL 2024** (long), pp. 3025–3045.
- **Size:** 2,177 questions from 484 experts across 32 fields. Answers from gpt4, bing_chat and retrieve-and-read / post-hoc attribution systems.
- **Claim annotation:** Each claim has `evidence` (URL + passage), `support`, `correctness`, `reliability`, `informativeness`, `worthiness`, revised claim and evidence, plus automated `autoais_label`, `atomic_claims`, `fact_score`.
- **License:** Repo MIT; data license unverified.
- **Limitations:** [O] Expert judgments vary by field. Mixed attribution and factuality labels.
- **Granularity:** Claim, with evidence.
- **Source:** https://aclanthology.org/2024.naacl-long.167/ ; https://github.com/chaitanyamalaviya/ExpertQA

### 5.11 LongFact (in "Long-form factuality in large language models")
- **Authors:** Jerry Wei, Chengrun Yang, Xinying Song, et al. (12 authors; last author Quoc V. Le). **2024, Peer-reviewed: NeurIPS 2024**, per the arXiv comment and NeurIPS poster page. Proceedings page not fetched.
- **Content:** 2,280 GPT-4-generated fact-seeking prompts across 38 topics. **No gold labels.** Evaluation via SAFE (decompose into individual facts, then Google Search check) and an F1-style metric with a recall-length hyperparameter K.
- **Findings:** SAFE agrees with crowd annotators on 72% of about 16k facts and wins 76% of 100 disagreements. It is more than 20× cheaper than humans. Across 13 models, larger models are generally more factual.
- **License:** Non-software materials CC BY 4.0 (repo README); Apache 2.0 code.
- **Granularity:** Fact-level (via SAFE; no released gold labels found).
- **Source:** https://arxiv.org/abs/2403.18802 ; https://github.com/google-deepmind/long-form-factuality

### 5.12 FactBench: A Dynamic Benchmark for In-the-Wild Language Model Factuality Evaluation
- **Authors:** Farima Fatahi Bayat, Lechen Zhang, Sheza Munir, Lu Wang. **2025, Peer-reviewed: ACL 2025** (long), pp. 33090–33110.
- **Content:** VERIFY pipeline labels content units as supported / unsupported / undecidable using web evidence. 1K prompts across 150 topics from LMSYS-chat-1M, tiered Easy/Moderate/Hard, updatable over time.
- **Findings:** Proprietary models are more factual, with a drop on hard prompts. Llama3.1-405B is comparable to or below 70B (more undecidable output). Gemini1.5-Pro over-refuses in about 25% of cases.
- **License:** unverified.
- **Granularity:** Unit/claim (via the VERIFY pipeline).
- **Source:** https://aclanthology.org/2025.acl-long.1587/ ; https://arxiv.org/abs/2410.22257

### 5.13 WikiBio GPT-3 Hallucination (SelfCheckGPT dataset)
- 238 passages and 1,908 sentences. Fields `gpt3_text, wiki_bio_text, gpt3_sentences, annotation, gpt3_text_samples` (20 samples per passage). Labels: accurate / minor_inaccurate / major_inaccurate (39.9% / 33.1% / 27.0% major/minor/accurate per paper). Cohen κ 0.595 (3-class), 0.748 (2-class). **License CC BY-SA 3.0.** Evidence: the Wikipedia passage is included.
- **Source:** https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination

### 5.14 HalluLens: LLM Hallucination Benchmark
- **Authors:** Yejin Bang, Ziwei Ji, Alan Schelten, Anthony Hartshorn, Tara Fowler, Cheng Zhang, Nicola Cancedda, Pascale Fung. **2025, Peer-reviewed: ACL 2025** (long), pp. 24128–24156.
- **Content:** A taxonomy separating hallucination from factuality and extrinsic from intrinsic hallucination. Three dynamic extrinsic tasks: PreciseWikiQA (short QA), LongWiki (long-form), NonExistentRefusal (MixedEntities, GeneratedEntities). Metrics: hallucination rate among non-refused answers, correct rate, false-acceptance rate. Test sets are regenerated to resist leakage.
- **License:** Mostly CC-BY-NC; FActScore component MIT; VeriScore Apache 2.0 (repo).
- **Limitations:** [O] No fixed labelled set, since labels come from automatic evaluation. LongWiki granularity of evaluation (claim-level via a VeriScore-like pipeline) is **unverified** in detail.
- **Source:** https://aclanthology.org/2025.acl-long.1176/ ; https://github.com/facebookresearch/HalluLens

### 5.15 FactualBio
Released with Farquhar et al. (Nature 2024): 21 GPT-4 biographies, 150 claims, 45 incorrect. Format, evidence and license are **unverified**.

---

## 6. Which datasets give sentence- or claim-level labels WITH evidence?

| Dataset | Unit | Evidence type | Domain/setting |
|---|---|---|---|
| WikiBio GPT-3 (SelfCheckGPT) | Sentence (3-way) | Wikipedia intro paragraph (partial reference) | Closed-book biographies; includes 20 stochastic samples, ideal for consistency methods |
| FRANK | Sentence (+ error type) | Source article | Summarization faithfulness |
| FELM | Segment (sentence-like) + error type | Reference links | Open-domain ChatGPT responses (5 domains) |
| ExpertQA | Claim | URL + passage per claim | Expert long-form QA |
| FEVER | Claim (S/R/NEI) | Wikipedia evidence sentences | Human-written claims (not LLM output) |
| LLM-AggreFact | Claim/sentence (binary) | Grounding document | Grounded generation (11 sources) |
| RAGTruth | Span (word-level) + response | Retrieved context | RAG faithfulness |
| FactualBio | Claim | unverified | Biographies (tiny) |

Response-level only: HaluEval (general subset; task subsets paired), TruthfulQA, AggreFact (unified binary).
Automatic (LLM/search-judged) fact-level labels with no human gold: HaluEval 2.0 (GPT-4 judge, human-checked subset), LongFact (SAFE), FactBench (VERIFY), HalluLens.

---

## 7. Items that could not be verified / dropped

- **Dropped (not checked; time and scope):** BUMP, DiaHalu. No primary-source verification was attempted, so they are excluded.
- **Venue not confirmed on primary venue page (arXiv comment only):** Kuhn et al. (ICLR 2023), INSIDE (ICLR 2024); OpenReview blocked automated access. Bouchard et al. (TMLR 2026; arXiv journal-ref only). Cherian et al. (NeurIPS 2024; arXiv comment plus neurips.cc poster). LongFact (NeurIPS 2024; arXiv comment plus neurips.cc poster). FELM pages 44502–44523 (from a secondary university record, not proceedings).
- **Semantic Entropy Probes:** any peer-reviewed venue is unverified; treated as a preprint.
- **HaluEval 2.0** pages 10879–10899 come from the Anthology record surfaced by search; the landing page was not fetched directly.
- **Licenses unverified:** FEVER, AggreFact, HaluEval 2.0, FactBench, FactualBio, ExpertQA data (repo is MIT).
- **Content details unverified:** dataset lists and numbers for KLE, LUQ, LM-Polygraph and Cherian et al. (only abstracts read); HalluLens LongWiki claim-level evaluation mechanics; LongFact per-subset (Concepts/Objects) counts.
- **Graph-based uncertainty title:** arXiv uses "...Outputs"; NeurIPS proceedings uses "...Generations". Cite the proceedings title.
