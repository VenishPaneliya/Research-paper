# Stage 2: full-text methodological audit of established factual-consistency papers

Audit date: 2026-12-16. Full text for all eight papers was downloaded from arXiv (PDF) and converted to text with `pdftotext`, then read. Venues were checked against the ACL Anthology landing pages or the arXiv API. Equation, section and table numbers below follow the arXiv versions that were read. Camera-ready versions may differ slightly; differences were not checked.

Shorthand: "FT" means full text was read. "Not stated" means I looked for the detail in the full text and did not find it. It does not mean the detail is absent from released code.

| # | Paper | Version read | Venue (verified) | Access |
|---|---|---|---|---|
| 1 | SummaC (Laban et al.) | arXiv 2111.09525v1 | TACL vol. 10, pp. 163-177, 2022 (DOI 10.1162/tacl_a_00453; ACL 2022.tacl-1.10; via Semantic Scholar) | FT |
| 2 | AlignScore (Zha et al.) | arXiv 2305.16739v1 | ACL 2023 long, 2023.acl-long.634 (anthology title confirmed; pp. 11328-11348 per MiniCheck's bibliography) | FT |
| 3 | MiniCheck (Tang, Laban, Durrett) | arXiv 2404.10774v2 | EMNLP 2024 main, 2024.emnlp-main.499, pp. 8818-8847 | FT |
| 4 | Molecular Facts (Gunjal & Durrett) | arXiv 2406.20079v1 | Findings of EMNLP 2024, 2024.findings-emnlp.215, pp. 3751-3768 | FT |
| 5a | A Closer Look at Claim Decomposition (Wanner et al.) | arXiv 2403.11903v1 | *SEM 2024, 2024.starsem-1.13 (anthology title confirmed) | FT |
| 5b | DnDScore (Wanner, Van Durme, Dredze) | arXiv 2412.13175v1 (17 Dec 2024) | **Venue unverified.** The arXiv API shows only v1 and no journal-ref; ACL Anthology search returned nothing usable | FT |
| 6 | Fadeeva et al., CCP | arXiv 2403.04696v2 | Findings of ACL 2024, 2024.findings-acl.558, pp. 9367-9385 | FT |
| 7 | FENICE (Scirè, Ghonim, Navigli) | arXiv 2403.02270v3 | Findings of ACL 2024, 2024.findings-acl.841, pp. 14148-14161 | FT |

---

## 1. SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization

1. **Bibliographic information:** Laban, Schnabel, Bennett, Hearst. TACL 10:163-177 (2022). arXiv 2111.09525.
2. **Architecture:** An off-the-shelf NLI model scores every (document block D_i, summary block S_j) pair, producing an "NLI Pair Matrix" of size M x N (§3.1). There are two variants:
   - **SummaC-ZS:** max over each column (over document sentences), then mean over summary sentences (§3.2). Appendix B, Table A1 tests min, mean and max for both operators; max then mean works best (72.1 BAcc).
   - **SummaC-Conv:** each column (one summary sentence) becomes a fixed-size **histogram of entailment scores with H evenly spaced bins over [0,1]**. A **1-D convolution with kernel size H** maps each H-dimensional histogram to one scalar per summary sentence. The scalars are then **averaged**, which is a fixed step (§3.3, Fig. 2).
   - The default NLI model is ALBERT-xlarge trained on MNLI + VitaminC (`tals/albert-xlarge-vitaminc-mnli`; Table 3, App. A).
3. **Input and output:** The input is a (document, summary) pair, split into sentence blocks. The output is a scalar summary score. The NLI model emits a 3-way distribution (E, C, N), and by default the matrix uses E only. Table 4 tests SummaC-Conv with subsets of E, N and C. Adding C gives small gains for the ANLI and MNLI models; for the default model, E alone gives the best score (74.4).
4. **Granularity tested (§5.3.3, Table 5):** four document granularities (full, paragraph, two-sentence, sentence) crossed with two summary granularities (full, sentence). Finer is better, and (sentence, sentence) is recommended. Performance drops when the document granularity is finer than the summary granularity. Every configuration uses a **single** granularity pair; levels are never combined.
5. **Aggregation (exact):**
   - ZS: `score = mean_j max_i E_ij`. Fixed.
   - Conv: `score = mean_j conv1d_H(hist_H(E_{.,j}))`. **The only learned part is the convolution over the per-sentence score histogram**, which is about H parameters. The paper says "a small set of H parameters (we use H = 50)". Whether there is a bias term or an output nonlinearity is not stated.
   - The final averaging across summary sentences is fixed.
   - Learning therefore happens **within one level** (over the distribution of premise scores) and not across levels.
6. **Training objective:** cross-entropy, end to end, on a **10,000-example sub-sample of the FactCC synthetic training set**. Adam, batch size 32, learning rate 1e-2. Hyperparameters, including the number of bins, were tuned on the FactCC validation set; performance plateaus at 50 bins (§3.3). The NLI model is frozen and only the convolution is trained.
7. **Uncertainty and calibration:** **There is no ECE, Brier score or reliability analysis.** For balanced accuracy, a **separate threshold is tuned on each dataset's validation split** (§4.3). ROC-AUC is reported as a secondary metric (App. Table A2). One related remark (§5.3.2): "With future NLI models being potentially more nuanced and calibrated, it is possible that inconsistency detectors models will be able to rely on scores from several categories."
8. **Datasets and protocol:** the SummaC Benchmark of six news datasets: CoGenSumm, XSumFaith, Polytope, FactCC, SummEval and FRANK (Table 1). Labels are binarized, and validation/test splits are used. The primary metric is balanced accuracy with a per-dataset threshold (Eq. 1); the secondary metric is ROC-AUC. Significance is tested by bootstrap with Bonferroni correction (§5.2.1). SummaC-Conv reaches 74.4 BAcc and 77.8 AUC overall (Table 2, Table A2).
9. **Limitations stated by the authors (§6):** SummaC-Conv is less interpretable than ZS because a low score cannot be traced back to a single document sentence. All datasets are news. Future work they list: **"combining the predictions of multiple NLI models, or combining multiple granularity levels, for example through multi-hop reasoning."**
10. **Overlap with our contribution:**
    - Multi-level: **Partial.** Granularity is compared but never fused.
    - Learned aggregation: **Yes, but limited.** A histogram convolution within one level.
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **N/A** (no decomposition).
    - Calibration: **No.**
    - Adaptive computation: **No.**
    - The §6 future-work sentence about combining granularity levels supports our motivation and should be cited.

---

## 2. AlignScore: Evaluating Factual Consistency with A Unified Alignment Function

1. **Bibliographic information:** Zha, Yang, Li, Hu. ACL 2023 (long), 2023.acl-long.634. arXiv 2305.16739.
2. **Architecture:** a RoBERTa-base or RoBERTa-large encoder (125M / 355M) whose [CLS]-style embedding h feeds **three linear heads**: 3-way classification (ALIGNED / CONTRADICT / NEUTRAL), binary classification (ALIGNED / NOT-ALIGNED) and regression in [0,1] (§3.1).
3. **Input and output:** the input is a concatenated text pair (a, b), meaning (context chunk, claim sentence). At inference, the alignment score is **P(ALIGNED) from the 3-way head** (§3.2, after Eq. 3).
   - Ablation (§4.5, Fig. 3): the 3-way head beats the binary and regression heads.
   - Splitting at inference: the context is split at sentence boundaries into chunks of about 350 tokens (whitespace tokens, per MiniCheck App. E.2). The claim is split into sentences with the NLTK sentence tokenizer (App., near the correlation-evaluation section).
   - **No splitting is done during training** (App. A.3: "We don't split the context and claims into chunks in the training for simplicity.").
4. **Granularity:** context chunks of about 350 tokens against claim sentences. Ablation (§4.5, Fig. 4) compares this with SMART-L (soft LCS over sentences), SMART-N (greedy N-sentence matching, N = 1) and DOC (no splitting); the chunk method is best. **One configuration is used; levels are not fused.**
5. **Aggregation (exact, Eq. 3):** `AlignScore(o, l) = mean_j max_i alignment(o_i, l_j)`, where o_i are context chunks and l_j are claim sentences. **Fixed rule, not learned.** The authors read the mean of maxima as roughly "the proportion of the claim that is factually consistent" (§3.2).
6. **Training objective:** `L_total = λ1·L_3way + λ2·L_bin + λ3·L_reg` (Eq. 2), with λ1 = λ2 = λ3 = 1. The classification heads use cross-entropy and the regression head uses MSE.
   - Data: **4.7M examples from 15 datasets across 7 tasks**: NLI, fact verification, paraphrase, semantic textual similarity, QA, information retrieval and summarization (Table 1). At most 500k examples are taken per dataset.
   - Synthetic negatives: 25% of tokens are masked and infilled on WikiText-103 and WikiHow (App. A.2).
   - Optimization: AdamW with linear warmup to 1e-5 and then linear decay; 3 epochs; batch size 32 (§4.1, App. A.3).
   - Task ablation (Fig. 5): removing QA hurts most, and **removing NLI improves results on most benchmarks**.
7. **Uncertainty and calibration:** **No ECE or Brier score.** For SummaC BAcc the protocol tunes a threshold on validation (§4.2) and also reports AUC; TRUE uses AUC; other datasets use Pearson, Spearman and Kendall correlation. One observation matters for calibration (§3.2, "third challenge"): *"our alignment model tends to assign scores close to the two extremes, limiting its effectiveness if used directly as a factual consistency metric."* They address this by averaging over sentences, not by calibration.
8. **Datasets and protocol:** 22 evaluation datasets: the SummaC benchmark (6), TRUE (11), and XSumFaith, SummEval, QAGS-X, QAGS-C, FRANK and SamSum. 19 of the 22 were unseen in training (PAWS, VitaminC and FEVER overlap with training, hence the "AVG-ZS" column in Table 3). There is also a comparison with LLM-based metrics (Table 5).
9. **Limitations stated by the authors:** interpretability (it cannot localize spans), noisy rule-based synthetic data, English only. The ethics section notes it can produce false positives and false negatives.
10. **Overlap with our contribution:**
    - Multi-level: **No.** It uses one chunk-by-sentence scheme.
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **No.**
    - Calibration: **No.** The authors note extreme-valued scores, which supports our motivation.
    - Adaptive computation: **No.**

---

## 3. MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents

1. **Bibliographic information:** Tang, Laban, Durrett. EMNLP 2024 main, 2024.emnlp-main.499, pp. 8818-8847. arXiv 2404.10774v2.
2. **Architecture (§3.3, Table 3):**
   - **MiniCheck-RBTA:** AlignScore's tuned RoBERTa-large (355M) plus a binary head, fine-tuned on 14K synthetic examples.
   - **MiniCheck-DBTA:** deberta-v3-large (the table lists 355M), trained on 35K examples (14K synthetic plus 21K ANLI).
   - **MiniCheck-FT5:** flan-t5-large (770M), trained on the same 35K. Its score is the probability of generating token "1" (App. E.2: works "the same way as T5-NLI-Mixed").
   - ANLI contradiction and neutral labels are mapped to "unsupported". Contradiction is dropped as a separate class (footnote 2).
3. **Input and output:** the input is (document or chunk, claim sentence) and the output is a score in [0,1]. The task is formalized as `M(D_i,j, c_i) -> {0,1}` (§2).
4. **Granularity:** **sentence-level claims only**.
   - Documents are chunked at sentence boundaries: about 400 model tokens for RBTA/DBTA and 500 whitespace tokens for FT5 (App. E.2).
   - Decomposition (§7.1, Table 5) is tested as an alternative: each sentence is split into atomic facts with the Kamoi et al. (2023) prompt, and the claim is labeled supported only if all atomic facts are supported (an AND rule). It gives **no consistent gain** (MiniCheck-FT5: −1.4 BAcc) and costs 2-4x more compute.
   - **GPT-4 decontextualization** (§7.2) also does not help on the benchmark.
5. **Aggregation (exact):**
   - Across documents or chunks: "We judge a sentence c_i by taking max_j M(D_i,j, c_i)" (§2). This is a fixed max.
   - The decomposition variant uses a fixed AND rule.
   - **No response-level aggregation is defined.** LLM-AggreFact evaluates at the sentence or claim level.
   - **Nothing learned is used for aggregation.**
6. **Training objective:** standard cross-entropy (§3.3). The synthetic data comes from GPT-4:
   - **C2D (claim-to-doc):** decompose the claim into atomic facts; expand each fact into a sentence pair that supports it only jointly; generate a document; remove one sentence of a pair to create a non-supporting document; augment with the power set of subclaims.
   - **D2C (doc-to-claim):** summarize each chunk; ablate sentences; pair claims with other chunks of the same document.
   - Sizes: 7,076 C2D and 7,319 D2C examples (Table 1).
   - Training: RBTA, DBTA and FT5 are fine-tuned for 2 epochs without the D2C data, then for 1 epoch on the 7K D2C examples (App. G).
7. **Uncertainty and calibration:** **No ECE or Brier score.**
   - Main results use a **fixed threshold t = 0.5, the midpoint of the score range, with no per-dataset tuning** (§4.1). The authors say this is to support zero-shot deployment, and note "most fact-checkers return scores at the extremes of the range".
   - App. B.1, Table 7 gives threshold-tuned results. MiniCheck-FT5 drops only 0.4 BAcc without tuning, against 9.2 for SummaC-CV. They describe this as robustness.
   - There are no statements about confidence or probability calibration.
8. **Datasets and protocol:** **LLM-AggreFact**, 10 datasets: AggreFact-CNN/XSum, TofuEval-MediaS/MeetB, WiCE, REVEAL, ClaimVerify, FactCheck-GPT, ExpertQA and LFQA (Fig. 4).
   - Several datasets are split 50/50 into validation and test.
   - Metric: balanced accuracy, with a paired bootstrap (1000 runs, p < 0.05) to mark ties with the best system (Table 2).
   - MiniCheck-FT5 averages 74.7, against GPT-4 at 75.3 and AlignScore at 70.4 without threshold tuning. Cost comparison in Tables 3-4.
9. **Limitations stated by the authors:** it cannot localize errors (decomposition is suggested for interpretability); multi-document reasoning is not covered; the synthetic-data design space is unexplored; models are trained on English only.
10. **Overlap with our contribution:**
    - Multi-level: **No**, sentence only. Decomposition is a separate experiment, not fused.
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **Partial.** It shows empirically that decomposition does not help, but does not model decomposition errors.
    - Calibration: **No.**
    - Adaptive computation: **No.**
    - **Risk for us:** MiniCheck's finding that decomposition is unnecessary (Table 5) must be addressed head-on. Our claim should be that the *disagreement* between levels is informative, not that claim-level scoring is better.

---

## 4. Molecular Facts: Desiderata for Decontextualization in LLM Fact Verification

1. **Bibliographic information:** Gunjal & Durrett. Findings of EMNLP 2024, 2024.findings-emnlp.215, pp. 3751-3768. arXiv 2406.20079v1.
2. **Architecture:** a prompting method with **no trained detector**. It uses gpt-4-turbo-2024-04-09 in two stages (§3):
   - Stage 1 identifies the main subject s_i and a disambiguation criterion b_i (for example profession or birth year), or `None` when the subject is not ambiguous.
   - Stage 2 rewrites the atomic claim into a "molecular fact" m_i using b_i and the response context r.
   - Verification (`Check()`) uses **AlignScore's roberta-large** (§4.2, footnote 2: GPT-4 gave similar results).
3. **Input and output:** the inputs are a response r, a prompt x and atomic claims c_i (extracted as in Min et al., 2023). The output is a molecular fact m_i, which is then checked against evidence documents.
4. **Granularity:** atomic, SIMPLE-DECONTEXT, SAFE-DECONTEXT (the SAFE revision prompt of Wei et al., 2024) and MOLECULAR. Everything is at the claim level.
5. **Definitions (§2.1):**
   - **Criterion 1 (Decontextuality):** m_i, read on its own, must carry the truth-conditional meaning I(c_i | x, r) and uniquely specify entities, events and context. This is equivalent to Choi et al. (2021), Definition 1.
   - **Criterion 2 (Minimality):** among the decontextualizations M, choose `argmax_{m∈M} |E(m)|`, the one with the largest set of evidence documents that support it.
   - A **molecular fact** satisfies both.
   - **Aggregation:** none. Verification is per claim, with no response score.
6. **Training objective:** none; all components are prompted or off the shelf.
7. **Uncertainty and calibration:** **none.**
8. **Experiments:**
   - **(a) Minimality and error localization (§4).** 812 claims from Factcheck-Bench. Atomic facts are decontextualized; the authors keep claims whose decontextualization entails two or more atomic facts (checked with the Liu et al., 2022 entailment model), then generate evidence with GPT-3.5 that supports all facts except one "banned" fact.
     - Potential non-minimal claims: 8.49% (SAFE) and 23.39% (SIMPLE). Automatically detected non-minimal claims: 3.94% and 13.42% (Table 1).
     - The authors' own annotation (Table 2) puts truly non-minimal claims at **1.7% (SAFE) to 9.6% (SIMPLE) of the dataset**.
   - **(b) Ambiguous biographies (§5-6).** 726 claims from Chiang & Lee (2024). Overall accuracy (Table 3): ATOMIC 68.7%, SIMPLE 76.2%, SAFE 73.4%, MOLECULAR 74.7%. Accuracy on the NOT_SUPPORTED class: 22.4%, 33.6%, 31.9%, 38.8%. Mean length in words: 7.61, 15.55, 9.86, 14.96.
     - **SIMPLE has higher overall accuracy than MOLECULAR.** The authors argue MOLECULAR is better on minimality: in a human check of 25 claims (Table 5), 52% of MOLECULAR claims are minimal, against 16% for SIMPLE and 24% for SAFE. SAFE leaves 76% of claims ambiguous.
     - "All three methods are on a Pareto frontier of length versus accuracy."
9. **Limitations stated by the authors:** English biographies only; only entity ambiguity is covered; only strong LLMs are tested; no end-to-end pipeline. Notably, **"We do not consider the errors introduced due to poor decomposition of atomic facts in this work."**
10. **Overlap with our contribution:**
    - Multi-level: **No.** Claim-level variants only.
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **Partial.** It concerns decontextualization errors (non-minimality causing localization errors) and explicitly excludes decomposition errors.
    - Calibration: **No.**
    - Adaptive computation: **Partial.** Stage 1 decides whether disambiguation is needed at all (`b_i = None`), a per-claim adaptive rewrite.

---

## 5a. A Closer Look at Claim Decomposition (Wanner et al., *SEM 2024)

1. **Bibliographic information:** Wanner, Ebner, Jiang, Dredze, Van Durme. *SEM 2024, 2024.starsem-1.13. arXiv 2403.11903v1.
2. **Architecture:** a study of decomposition methods, all evaluated with FActScore:
   - LLM-prompted decomposers: D_FActScore, D_Chen et al., D_WiCE, and the authors' own **D_R-ND** (Russellian / neo-Davidsonian in-context examples, 21 manually decomposed examples; Table 1, §5).
   - **D_PredPatt:** predicate-argument extraction from a dependency parse, turned into fluent text by gpt-3.5-turbo-instruct.
   - **D_CoNLL-U:** an LLM prompted with a Trankit parse.
3. **Input and output:** the input is a sentence from a biography. The output is a list of subclaims.
4. **Granularity:** subclaim (atomic) level. Aspects studied: coherence, coverage, atomicity.
5. **Aggregation and metric (exact, §3):**
   - **DecompScore** is the *average number of subclaims, per passage, that the original sentence supports*. The judge is Inst-LLaMA, the FActScore validator, with the original sentence given as context instead of a knowledge source.
   - This is a count, so higher means more coherent and more atomic subclaims. It is not a probability, and it has no reference optimum.
   - It correlates highly with the count of subclaims an NLI model (ynie RoBERTa-large SNLI/MNLI/FEVER/ANLI) judges entailed by the sentence (App. C, Fig. 7).
   - FActScore itself is the fraction of supported subclaims, a fixed rule.
6. **Training objective:** none.
7. **Uncertainty and calibration:** **none.**
8. **Data and findings:**
   - Data: FActScore's released biographies from 12 LMs, 500 entities each (§6).
   - **FActScore varies with the decomposition method on identical text** (Fig. 2).
   - DecompScore: **D_R-ND 42.3**, D_Chen et al. and D_FActScore about 32, D_PredPatt 29.2, D_CoNLL-U 27.1, D_WiCE 20.0 (§8.1).
   - In-context examples matter more than the instruction. Using fewer examples changes little.
   - **Recommendation:** filter out subclaims the original sentence does not support. Doing so raises FActScore in 80 of 84 cases. On average 1.2 of 43.5 R-ND subclaims are removed, and 4 per biography for PredPatt.
   - A qualitative look at two sentences (Tables 8-9) finds missed subclaims and non-atomic "incremental" subclaims.
9. **Limitations stated by the authors:** only information that is actually claimed can be evaluated (omissions are invisible); biographies only, English only; cost (LLaMA was used instead of ChatGPT); decomposition can hallucinate, and filtering may not remove every error.
10. **Overlap with our contribution:**
    - Multi-level: **No.**
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - **Decomposition-error awareness: Yes.** This is the core contribution: decomposition error propagates into the factuality score, and DecompScore plus coherence filtering are offered as the fix.
    - Calibration: **No.**
    - Adaptive computation: **No.**

## 5b. DnDScore: Decontextualization and Decomposition for Factuality Verification in Long-Form Text Generation (Wanner, Van Durme, Dredze)

1. **Bibliographic information:** arXiv 2412.13175v1, 17 Dec 2024. **No venue could be verified** (the arXiv metadata has no journal-ref, and searches did not resolve). Cite it as an arXiv preprint unless a venue is confirmed.
2. **Architecture:** a prompted pipeline with three combinations:
   - Decompose (D_R-ND, gpt-3.5-turbo-instruct) then decontextualize (Molecular Facts, GPT-4o mini).
   - Decontextualize then decompose.
   - **DnD**, one GPT-4o-mini call that returns both the subclaims and a decontextualized version of each (§3.3).
   - **DnDScore** verification: Inst-LLaMA is prompted with *the source document, the subclaim and its decontextualized claim (as context)*, and asked to verify **only the subclaim**, using the context to interpret it (§4).
3. **Input and output:** the input is (source document, subclaim, decontextualized context). The output is a binary supported label per subclaim.
4. **Granularity:** subclaim, with a context string attached.
5. **Aggregation:** a FActScore-style percentage of supported subclaims. Fixed.
6. **Training objective:** none.
7. **Uncertainty and calibration:** **none.**
8. **Results (Table 3):**
   - FActScore with decomposition only: 33.00%, with 43.48 subclaims per paragraph.
   - Decompose then decontextualize: about 13 points higher FActScore with the same number of subclaims.
   - DnDScore is higher than FActScore throughout. It peaks at **61.51%** (decontextualize-then-decompose subclaims, with the decontextualized sentence as context). The DnD pair scores **51.60%**.
   - **Label changes (§6.1):** between DnD subclaims and their decontextualized forms, 19.11% of judgments change; 16.25% go from false to true, and 48.52% of those involve replacing a pronoun. Between FActScore on subclaims and DnDScore, 16.97% change (16.50% false to true).
   - Example 5 in Table 4 shows decontextualization adding **wrong** context ("also known as Juan Conrado Aguilar Jáuregui") that would mask a correct subclaim; DnDScore still judges the subclaim true.
   - CORE deduplication is applied to reduce score inflation from repeated subclaims (§6.3).
9. **Limitations stated by the authors (§8):** biographies only; static gold Wikipedia documents with no retrieval; opinions and debatable claims are not handled; settings with many entities are not studied.
10. **Overlap with our contribution:**
    - Multi-level: **No.**
    - Learned aggregation: **No.**
    - Disagreement modeling: **No** as a model, but it measures how often labels flip between subclaim and decontextualized views, which is a closely related diagnostic.
    - **Decomposition and decontextualization error awareness: Yes.**
    - Calibration: **No.**
    - Adaptive computation: **No.**

---

## 6. Fact-Checking the Output of LLMs via Token-Level Uncertainty Quantification (CCP)

1. **Bibliographic information:** Fadeeva, Rubashevskii, Shelmanov, et al. Findings of ACL 2024, 2024.findings-acl.558, pp. 9367-9385. arXiv 2403.04696v2.
2. **Architecture:** a **white-box, closed-book** pipeline.
   - The generated text is split into atomic claims (GPT-4 or the OpenAI API, as in FActScore), and each claim's words are mapped back to the generation's tokens and logits (§3, §5).
   - Each word gets a **CCP** score computed from its top-K alternatives (K = 10; 5 for GPT-3.5/GPT-4 because of API limits). An NLI model (deberta-large-mnli) compares the claim prefix with the target word replaced by each alternative against the original.
   - **It does not use a grounding context.** Uncertainty comes from the generator itself.
3. **Formula (§4.2):**
   - Definition (Eq. 5): `CCP(x_j) = P(Meaning(x_{1:j}) | x_{<j}, ClaimType(x_{1:j}))`.
   - Implementation: `CCP_word(x_j) = Σ_{k: NLI(x_j^k, x_j)='e'} P(x_j^k|x_<j) / Σ_{k: NLI(x_j^k, x_j)∈{'e','c'}} P(x_j^k|x_<j)`. An entailing alternative counts as the same meaning and the same claim type; a contradicting one as a different meaning but the same claim type; a neutral one as a different claim type, which is excluded.
   - Function words (from the NLTK stopword list) get CCP = 1.
   - The NLI context is the claim prefix that precedes the word. Ablation (Table 11): using no context costs 0.02 AUC, and using a longer context costs more than 0.07.
4. **Granularity:** token or word, aggregated to atomic claim. **No sentence-level or response-level aggregation is defined.** For display, a token that belongs to both a reliable and an unreliable claim is not highlighted (§3).
5. **Aggregation (exact, Eq. 7):** `CCP_claim(C) = 1 − ∏_{j∈C} CCP_word(x_j)`. Fixed.
   - Ablation (§6.4(1), App. D.1, Table 9): the product beats the length-normalized product, the minimum and the mean. The differences are small.
   - Baselines: max token probability (Eq. 1), perplexity, max token entropy (max beats mean and min aggregation), and P(True).
6. **Training objective:** none. CCP is training-free, and the NLI model is off the shelf.
7. **Uncertainty and calibration:**
   - The paper is about UQ but evaluates **ranking only**: claim-level ROC-AUC and PR-AUC, with unsupported claims as the positive class.
   - **Limitation 5 states verbatim:** "we do not consider the calibration of CCP scores. We note that calibration on its own does not provide the information about the performance in the practical task ... At the same time, CCP could be post-calibrated in the same way as any other probabilities or their surrogates."
   - For deployment, a highlighting **threshold is obtained on a validation set** (§3).
   - **No ECE or Brier score.**
8. **Datasets and protocol:**
   - Biographies of 100 famous people, generated by 7 LLMs in English, Chinese, Arabic and Russian (§5).
   - English labels are automatic, from FActScore with retrieval and ChatGPT over Wikipedia. Human labels cover 100 English (Vicuna), 183 Arabic, 146 Russian and 1,603 Chinese claims.
   - Results: CCP gives the best ROC-AUC for every model (0.58-0.71, Table 1). Against human labels, CCP beats FActScore by 0.06 AUC; FActScore itself agrees with humans at 77.2% accuracy and 0.72 AUC (§6.3).
   - Compute overhead is 3-8% over maximum probability (Table 5).
9. **Limitations stated by the authors:** the NLI model is used outside its original setting; claim extraction depends on OpenAI models; human evaluation is small; token-level units may be linguistically suboptimal; **calibration is not studied**; the method only detects errors and does not fix them.
10. **Overlap with our contribution:**
    - Multi-level: **No.** Token to claim only.
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **Partial.** About 5% of claims fail to map back to tokens and are dropped (§5).
    - **Calibration: No.** It is explicitly deferred, which supports our motivation.
    - Adaptive computation: **No.**
    - The setting differs from ours: closed-book and white-box, not grounded in a context.

---

## 7. FENICE: Factuality Evaluation of summarization based on NLI and Claim Extraction

1. **Bibliographic information:** Scirè, Ghonim, Navigli. Findings of ACL 2024, 2024.findings-acl.841, pp. 14148-14161. arXiv 2403.02270v3.
2. **Architecture:**
   - (i) **Claim extraction:** gpt-3.5-turbo with a one-shot prompt, plus a **distilled T5-base** trained on 430,946 summary-claims pairs from XSum and CNN/DM reference summaries (§4.1).
   - (ii) **NLI:** DeBERTa-v3-large trained on MNLI, LingNLI, WANLI, FEVER-NLI and ANLI (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`).
   - (iii) **Coreference:** F-Coref, with spaCy for sentence splitting.
   - The total is about 700M parameters.
3. **Input and output:** the input is (source document, summary). The output is a summary score plus a claim-to-source alignment for each claim, which supports interpretability.
4. **Granularity:** the hypothesis side is the **claim** (an atomic content unit). The **premise side is multi-granular:** sentence, a window of k = 5 consecutive sentences ("paragraph"), and the whole document (§3.4).
5. **Aggregation (exact):**
   - Eq. 1-2: `NLIScore(s,c) = p_ent − p_con` and `FENICE_sent(D,c) = max_{s∈D} NLIScore(s,c)`. Eq. 3: `align_sent = argmax`.
   - Coreference variant (Eq. 4): max over Co(s), the aligned sentence s rewritten with each coreferent mention substituted.
   - Eq. 5: `FENICE_p(D,c,k) = max_{i=1..|D|−k+1} NLIScore(s_i^{i+k−1}, c)`.
   - Eq. 6: `FENICE_mul(D,c,j) = max{FENICE_p(D,c,j), FENICE_p(D,c,|D|)}`.
   - Eq. 7: `FENICE_cl = FENICE_mul(D,c,j)` if `FENICE_coref(D,c) < T`, otherwise `FENICE_coref(D,c)`. **The coarser premise levels are consulted only for claims scoring below T.**
   - Eq. 8: `FENICE = (1/|C|) Σ_{c∈C} FENICE_cl`, the mean over claims.
   - **All of this is fixed.** The hyperparameters j = 5 and T = 0.8 were tuned on validation splits (§3.4).
   - The abstract's claim of a "multi-granular premise" refers to this escalation: max over premise granularities, gated by T. It is **not** fusion across hypothesis levels (response, sentence, claim).
6. **Training objective:** only the distilled claim extractor is trained (seq2seq, AdaFactor, learning rate 1e-5, 1M steps). The scorer is zero-shot. The authors list fine-tuning the alignment as future work (§5).
7. **Uncertainty and calibration:** **No ECE or Brier score.** Scores are p_ent − p_con, which lies in [−1, 1] and is not a probability. A **per-dataset threshold** is tuned on each AggreFact validation split for BAcc (§4.2), with a single-threshold setting for FTSOTA (Table 4).
8. **Datasets and protocol:**
   - Claim extractor: ROUGE-1-based "easiness" P/R/F1 on ROSE (Tables 1-2).
   - Scorer: balanced accuracy on **AggreFact** (CNN and XSum; FTSOTA, EXFORMER and OLD splits; Table 3). FENICE with GPT claims averages 72.7, the best in the paper.
   - **Ablation (Table 5, AggreFact-FTSOTA):** NLI_sent (summary sentences as hypotheses) 55.9 → NLI_claim 58.8 (+2.9) → NLI_coref 61.5 (+2.7) → full FENICE with multi-granular premises 71.6 (+10.1).
   - **Long-form set:** 338 book summaries from Echoes from Alexandria, about 664 source sentences on average. One expert annotated everything; a second expert annotated 52 items, with Cohen's κ = 0.74. FENICE scores 66.2 BAcc against AlignScore's 61.3 (Table 7). Many claims align to paragraph-length spans.
9. **Limitations stated by the authors:** chaining NLI, coreference and claim-extraction components adds error sources; English only; there is no quantitative measure of interpretability.
10. **Overlap with our contribution:**
    - Multi-level: **Partial.** Premise granularity is multi-level; hypothesis granularity is claim-only. Sentence-level hypotheses appear only as an ablation baseline.
    - Learned aggregation: **No.**
    - Disagreement modeling: **No.**
    - Decomposition-error awareness: **No.** Only intrinsic extractor quality (easiness) is evaluated.
    - Calibration: **No.**
    - **Adaptive computation: Partial / Yes.** Threshold-gated escalation to coarser premises for low-scoring claims is a rule-based adaptive computation scheme and must be cited as prior art for any adaptive component we propose.

---

## Cross-paper synthesis

### Overlap matrix

| Capability | SummaC | AlignScore | MiniCheck | MolFacts | Wanner'24 | DnDScore | CCP | FENICE |
|---|---|---|---|---|---|---|---|---|
| Multi-level (response / sentence / claim) | Partial (one level per config) | No | No (decomposition as an ablation) | No | No | No | No (token to claim) | Partial (premise side) |
| Learned aggregation | **Yes, limited**: H = 50-bin histogram conv within a level | No | No | No | No | No | No | No |
| Cross-level disagreement modeling | No | No | No | No | No | No (measures label flips) | No | No |
| Decomposition-error awareness | N/A | No | Partial (finds decomposition unnecessary) | Partial (decontextualization; excludes decomposition errors) | **Yes** | **Yes** | Partial | No |
| Calibration (ECE / Brier) | No | No | No | No | No | No | No (explicitly deferred) | No |
| Threshold tuning | Per dataset on validation | Per dataset on validation (SummaC) | Fixed 0.5 (tuned in appendix) | n/a | n/a | n/a | On validation | Per dataset on validation |
| Adaptive computation | No | No | No | Partial (disambiguate only if needed) | No | No | No | **Partial** (T-gated premise escalation) |

### Key methodological facts for our positioning

1. **The only learned aggregator among the eight is SummaC-Conv.** It learns about 50 convolution weights over a 50-bin histogram of premise-sentence entailment scores, separately for each summary sentence, trained with cross-entropy on 10K FactCC synthetic pairs. The final averaging across summary sentences is fixed. It does not fuse response, sentence and claim levels.
2. **Every other aggregator is a fixed rule:**
   - mean of max (SummaC-ZS, AlignScore, FENICE, and MiniCheck's max over chunks);
   - an AND over atomic facts (MiniCheck's decomposition variant);
   - a product of word CCPs (CCP);
   - the fraction of supported subclaims (FActScore, DecompScore, DnDScore).
3. **None of the eight reports ECE, Brier score or reliability diagrams.**
   - AlignScore (§3.2) and MiniCheck (§4.1) both observe that scores pile up at the extremes.
   - CCP explicitly leaves calibration to future work (Limitation 5).
   - Evaluation is through balanced accuracy with tuned or fixed thresholds, ROC-AUC, PR-AUC or correlation.
4. **Explicit invitation:** SummaC §6 lists "combining multiple granularity levels" as future work. FENICE's ablation shows that moving hypotheses from sentences to claims gives +2.9 BAcc and that multi-granular premises give +10.1. MiniCheck shows decomposition alone gives no consistent gain. Together these suggest the value is in *how* levels are combined, which motivates learned fusion and disagreement features.
5. **Prior art we must cite and differentiate from:**
   - FENICE's threshold-gated escalation (adaptive, rule-based, premise side).
   - Molecular Facts' "disambiguate only if needed" (adaptive decontextualization).
   - Wanner (DecompScore, coherence filtering) and DnDScore (subclaim plus context verification, label-flip statistics) for decomposition-error awareness.
6. **Risk:** MiniCheck's Table 5 (decomposition gives no consistent gain at 2-4x cost) is the strongest counter-evidence to a claim-level component. Our framing should rest on disagreement and fusion, plus calibration, not on claim-level accuracy alone.
