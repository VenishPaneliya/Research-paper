# Stage 2 — Full-text methodological audit of the closest competitors (as of 2026-12-16)

**Scope.** This is a full-text audit of the four closest competitors, plus FactSelfCheck and two related UQLM papers, measured against our planned contribution: context-grounded detection that takes (context, response); NLI-style scores at the response, sentence and atomic-claim levels; explicit modelling of **cross-granularity disagreement**; **learned fusion**; **calibrated** probabilities (ECE/Brier); and optional **adaptive/selective decomposition**.

**Access method.** I downloaded the arXiv HTML full text (`https://arxiv.org/html/<id>`, latest version) for every paper and read it in full. Section, table and equation numbers below follow those HTML versions. Bibliographic status comes from the arXiv abstract page, the arXiv API (comments and journal-ref fields), and the ACL Anthology. Nothing below rests on the abstract alone, unless I say so.

Legend: **Yes / No / Partial / Unknown**, each with evidence.

---

## 1. RT4CHART — arXiv 2603.27752

### (1) Bibliographic info and status
- Abstract-page title: "Retromorphic Testing with Hierarchical Verification for Hallucination Detection in RAG". The v2 HTML title is different: "RT4CHART: Retromorphic Testing for Hallucination Detection in RAG Pipelines".
- Authors: Boxi Yu, Yuzhong Zhang, Liting Lin, Lionel Briand, Emir Muñoz (Lero/Univ. Limerick, CUHK-Shenzhen, Univ. Ottawa, Genesys).
- v1 posted 29 Mar 2026; v2 posted 20 Jul 2026. Listed in cs.CL (cs.SE also appears on aggregators).
- **Venue: not confirmed.** The arXiv record has no comment or journal-ref. The reference list includes "Anonymous (2026) A toolkit for ASE 2026 research track paper rt4chart", which suggests a submission to the ASE 2026 research track. I did not find an acceptance listing. The paper says "Code and data will be made available upon acceptance."

### (2) Architecture / pipeline (§3.2)
The pipeline has four stages, and every stage is an LLM prompt (GPT-4o-mini by default, temperature 0):
1. **Claim decomposition (§3.3).** The answer is split into sentences, and an LLM decomposes each sentence into self-contained claims. The decomposer sees only A, not C. Each claim keeps "a pointer to its originating answer sentence".
2. **Local verification (§3.4).** The context is split into sentence windows (W=25, O=10 by default). An LLM judge labels each (claim, chunk) pair as Ent/Con/Nic. The chunk labels are merged by a deterministic **OR-join**: Con if any chunk is Con, else Ent if any chunk is Ent, else Nic (Eq. 3).
3. **Global verification (§3.5).** The claim is re-judged against the full context. The prompt adapts to the local label (Table 2): for Nic there is no hint; for Ent/Con the focus chunk is passed as a "location hint". The global label is final.
4. **Answer-level aggregation (§3.6).** A deterministic **AND-join**: Con if any claim is Con, else Nic if any claim is Nic, else Ent (Eq. 4).

### (3) Input and output representations
- Input: (C, Q, A), with Q empty for summarization (§2).
- Output: a trace T = {(Clm_i, y_i*, E_i*)}. Each claim gets a 3-way label plus context evidence spans; Nic requires E = ∅ (Eq. 1). The tool also outputs answer-side spans, obtained by mapping each claim to its source sentence, and an answer-level label.
- **Outputs are discrete labels only.** No score or probability is produced.

### (4) Verification granularity
Claims are verified against context chunks and then the full context. Sentences are used only as a decomposition and localization unit. Sentences are **not** verified as hypotheses, and the full response is not verified directly. The "hierarchy" is on the **context side** (local chunk, then global context), not on the response side.

### (5) Aggregation mechanism
- Chunk to claim: OR-join with priority Con > Ent > Nic.
- Claim to answer: AND-join with priority Con > Nic > Ent ("a single unfaithful claim is sufficient to flag the entire answer", §3.6).
- Local to global: the global judge overrides the local label. The local label serves only as a "search hint".
- **No component is learned.** Every rule is fixed and hand-designed.

### (6) Training objectives
None. The method is zero-shot LLM prompting.

### (7) Uncertainty and calibration
None. The outputs are discrete labels, there is no confidence estimate, and the paper reports no ECE or Brier score. Run-to-run variance is reported (3 runs: F1 0.779 ± 0.014, §4.6), but this is reproducibility, not UQ.

### (8) Datasets and evaluation
- **Data:** RAGTruth++ (408 QA and summarization samples) and RAGTruth-Enhance (2,675 samples; the authors' re-annotation of the RAGTruth eval split, built with an LLM auditor plus two-author review of 1,546 flagged cases). There is no train/dev split, because the method is zero-shot. The SelfCheckGPT threshold of 0.5 was chosen by a "threshold sweep on our validation runs".
- **Metrics:** answer-level P/R/F1 (Table 3); character-overlap span P/R/F1 (Table 4); refuting-evidence grounding F1 (Table 5).
- **Baselines:** LettuceDetect, MetaQA*, SelfCheckGPT*, and Vectara HHEM* (* means adapted to the context-only setting), plus GPT-4o-mini direct.
- **Results:** answer-level F1 of 0.776 (RAGTruth++) and 0.845 (RAGTruth-Enhance).
- **Ablations:** global verification gives +0.036 F1 on RAGTruth++ and 0.000 on RAGTruth-Enhance (Table 6). Removing claim decomposition costs 32.3 points of span F1 (Table 7). Sentence-based vs holistic decomposition gives 0.844 vs 0.839 (Table 8). The paper also reports (W,O) sensitivity (Table 9) and a judge swap to GLM-4.7 (Table 10). Cost is about $0.0104 per sample.

### (9) Author-stated limitations (§5)
- Context-only faithfulness: a wrong or incomplete C causes errors.
- It misses "shifts in certainty", treating hedged evidence and stronger restatements as equivalent.
- It over-flags answers when the context is redundant or conflicting.
- Performance gap: the F1 scores remain "far from perfect".
- The pipeline depends on the LLM and on implementation details.
- Evaluation is limited to English and RAGTruth-derived data.

### (10) Overlap with our contribution
| Capability | Status | Evidence |
|---|---|---|
| Context-grounded (C + response) | **Yes** | §2 problem setting |
| Multi-granularity verification signals (response/sentence/claim) | **No** | Only claims are verified. Sentences are used only for localization. The hierarchy is over context windows. |
| Cross-level disagreement modelling | **No** (closest analogue: local-vs-global *context* disagreement) | The adaptive global prompt conditions on the local label (Table 2), but the global label simply overrides it. Claim-vs-sentence disagreement is never modelled. |
| Learned fusion | **No** | OR-join and AND-join are deterministic rules (§3.4, §3.6) |
| Calibrated probabilities (ECE/Brier) | **No** | Labels only; no score |
| Adaptive / selective decomposition | **No** | Every sentence is decomposed. Only the *global prompt* is adaptive. |
| Decomposition-error awareness | **Partial** | The prompt requires qualifiers to be preserved (§3.3). Table 8 compares decomposition styles. Decomposition errors are not detected or modelled at inference. |

---

## 2. Enoki — arXiv 2609.00581

### (1) Bibliographic info and status
- Rykov, Ionov, Ivanov, Savkin, Makarenko, Panchenko, Konovalov, Belikova (s-nlp group).
- v1 posted 1 Sep 2026; v2 posted 4 Sep 2026. arXiv shows no comment or journal-ref. **I found no peer-reviewed version** (web search, 2026-12-16).
- Released artifacts: code (github.com/s-nlp/Enoki), the EnokiQA dataset (HF `s-nlp/EnokiQA`), the encoder model `s-nlp/enoki-openie-encoder`, and an HF Space demo.

### (2) Architecture / pipeline (§3)
1. Responses are segmented into sentences with spaCy.
2. A **text-anchored OpenIE extractor** turns each sentence into (subject, predicate, object) triples. Extraction is **incremental** (Fig. 3): each fact group goes from coarse to refined, and every refinement adds a "delta" span.
3. Each triple is converted into a textual hypothesis and scored by an **NLI verifier** (ModernBERT-large-nli in the main experiments; Qwen3.5-9B in the App. D ablation).
4. Unsupported facts are **projected back** to the object delta span.

There are three extractor backends: Enoki-LLM (GPT-OSS-120B with an extended CycleOIE prompt), Enoki-Rule (35 dependency-parse rules curated with an agent loop), and Enoki-Encoder (ModernBERT-large in the IGL architecture).

### (3) Input and output representations
- Input: (question, response, reference context).
- Output: per-triple hallucination probability = P(neutral) + P(contradiction) (§5 preamble), plus span-level predictions (deltas) and sentence-level labels.

### (4) Verification granularity
The verified unit is the triple (fact) only. Spans, entity labels and sentence labels are all derived from the triples. The paper evaluates at entity level (HalluEntity), span level (RAGTruth-QA, MuSHROOM, PsiloQA) and sentence level (FactCheck-Bench, ANAH, RAGTruth). The "NLI" row in Table 9 is a **decomposition-free sentence-level NLI baseline**, not part of Enoki.

### (5) Aggregation mechanism
- Context chunks to fact: the context is split into model-length chunks with one-sentence overlap, and the method takes the "**maximum entailment score across chunks** as the final score" (§3, Fact Verification).
- Fact to span: the delta of the first unsupported refinement within each incremental group is marked.
- Facts to sentence: **the paper gives no explicit formula.** Sentence-level results use "a fixed hallucination threshold of 0.5" (§5.4). The any-unsupported-fact rule is implied, but I could not confirm it.
- **No learned aggregation.**

### (6) Training objectives
Only the **extractor** is trained, and only for Enoki-Encoder. It is distilled from Enoki-LLM triples on the EnokiQA dev split (5,474 sentences, 36,865 triples), using a **permutation-invariant Hungarian-matching CE loss** over IGL rows (§3.1, App. A, Eq. L_Hung). The verifier is used off the shelf, and nothing about aggregation is trained.

### (7) Uncertainty and calibration
Calibration is not studied: no ECE and no Brier score. For span metrics, the "threshold calibrated on the corresponding training subset to maximize Span Coverage F1" is threshold tuning, not probability calibration. Under Limitations ("Verifier sensitivity"), the authors write that final decisions "depend on the verifier's calibration and robustness", but they do not address it.

### (8) Datasets and evaluation
- **EnokiQA:** 19,594 unlabeled train / 1,995 dev / 1,995 test examples; 7 generator LLMs; Wikipedia context.
- **EnokiQA labels are automatic:** Enoki-LLM extraction plus a Qwen3.5-9B NLI verdict with P(non-entail) > 0.5. A human check covered 100 examples: κ = 0.58 between annotators; against the adjudicated labels, sentence F1 = 0.867 and span F1 = 0.569.
- **Metrics:** AUROC/AUPRC (entity level, Table 2); Span Coverage F1, a containment-based metric defined in App. E (Table 3); macro-F1/AUROC (sentence level, Table 9); latency and FLOPs (Tables 10–11).
- **Baselines:** LettuceDetect, haldetect, fine-tuned ModernBERT/Qwen/LLaMA detectors, GPT-5.2 zero-shot, Stanford OpenIE/MinIE/OpenIE6, FactOWL, SAFE, VeriScore, RefChecker, Claimify.
- **Sentence-level caveat:** Enoki does **not** win here. The plain sentence-level NLI baseline beats every Enoki variant on ANAH (F1 74.8 vs ≤ 63.8) and on several AUROC columns (Table 9).

### (9) Author-stated limitations
- Recall depends on the extractor, and missing propositions cannot be recovered.
- Incremental projection is imprecise when errors interact.
- Coverage is sentence-level only; coreference resolution did not help consistently (Table 4).
- Results are sensitive to the verifier's calibration.

### (10) Overlap with our contribution
| Capability | Status | Evidence |
|---|---|---|
| Context-grounded | **Yes** | §3 ("checks a generated response against a reference context") |
| Multi-granularity outputs | **Yes (outputs)** / **No (signals)** | Several output granularities, but all derived from triple-level NLI. A sentence-level NLI signal exists only as a separate baseline. |
| Cross-level disagreement modelling | **Partial (intra-claim only)** | Incremental groups capture "supported coarse fact vs unsupported refinement" (Fig. 3), which is a coarse-vs-fine signal *within* one fact. Disagreement between sentence and claim, or response and claim, is not modelled. |
| Learned fusion | **No** | Max over chunks, then a fixed threshold |
| Calibrated probabilities | **No** | No ECE or Brier |
| Adaptive / selective decomposition | **No** | Every sentence is decomposed. The "efficiency" comes from cheaper *extractors* (rule/encoder), not from skipping decomposition. |
| Decomposition-error awareness | **Partial** | Acknowledged as the main limitation. Hungarian loss improves extractor training. No inference-time detection. |

**Takeaway for us:** Table 9 is useful evidence that sentence-level NLI and claim-level NLI each win on different datasets. This complementarity is what learned fusion would exploit.

---

## 3. HallDetect — arXiv 2608.05823

### (1) Bibliographic info and status
- Oukelmoun, Semmar, De Chalendar (CEA LIST). arXiv v1 posted 6 Aug 2026.
- **Peer-reviewed: INLG 2026 (19th International Natural Language Generation Conference), Long Papers.** ACL Anthology `2026.inlg-long.26`; a search result gives pp. 483–497. I confirmed the anthology page title and proceedings name via the ACL Anthology.
- The acknowledgments thank ARR reviewers.

### (2) Architecture / pipeline (§4)
- **Phase I:** a 4-bit LLM (Llama-3.1-8B / Gemma-2-9B / Mistral-7B, Q4_K_M) extracts atomic claims verbatim ("copy-faithful"), capped at min(10, 4·n_sent).
- **Phase II:** a multi-scale context library. The document is split into m ∈ {1, 2, 4, 8, 16} equal sentence groups, for at most 31 chunks.
- **Phase III:** the DeBERTa-v3-large NLI model (mnli-fever-anli-ling-wanli) scores each claim against every chunk.
- **Phase IV:** the FED_score aggregation.

### (3) Input and output representations
- Input: (source document D, response R).
- Output: a scalar FED_score in [0, 1], thresholded at 0.5, plus a claim-level audit trail (best entailing and best contradicting chunk per claim).

### (4) Verification granularity
Claims only, verified against a multi-scale *context* library. No sentence-level or response-level verification of the response is part of the method. A whole-document NLI score exists only as the "NLI Only" baseline (Eq. 3).

### (5) Aggregation (exact)
- Per claim (Eq. 1): Score(c_i) = max_k P(E | k, c_i) − max_k P(C | k, c_i), with the two max operations taken independently.
- Response (Eq. 2): FED_score = 1 − (∏_i Score(c_i))^{1/n}. If any Score(c_i) ≤ 0, FED_score = 1 (a hard flag).
- Neutral probability enters only implicitly through the softmax.
- **Nothing is learned.** §4.5 states the monotonicity and asymmetry properties.

### (6) Training objectives
None. The pipeline is zero-shot, using a pretrained NLI model and prompted LLMs.

### (7) Uncertainty and calibration
None. The authors report only a fixed 0.5 threshold. They write "we report no precision–recall curves or threshold-sensitivity analysis" (§9) and leave even AUROC to future work. They report no ECE or Brier. The score is not a calibrated probability: by construction, it saturates at 1 whenever any claim has Score ≤ 0.

### (8) Datasets and evaluation
- **Data:** QAGS-CNN/DM (primary), TofuEval (dialogue), FalseSum (adversarial), PubMedQA. All have response-level gold labels.
- **Metrics:** P/R/F1 of the hallucinated class at threshold 0.5, from single deterministic runs.
- **Baselines:** QwenScore (embedding), NLI Only (document-level DeBERTa), LLM CoT, and an embedding-based SelfCheck variant. All baselines use 4-bit backbones.
- **Results:** HallDetect wins on 3 of 4 benchmarks (Tables 1–4), for example F1 0.734–0.771 on QAGS-CNN/DM. Recall is near-saturated (0.95–1.0) and precision is low.
- **Not compared:** MiniCheck, SummaC, AlignScore.

### (9) Author-stated limitations (§9)
- MiniCheck, SummaC and QAFactEval are missing as baselines.
- The ablation is confounded: decomposition and chunking change together.
- The operating point is recall-oriented, and F1 at a fixed threshold may flatter the method.
- Efficiency is argued architecturally, not measured.
- Results come from single runs, with 2024 backbones.
- The authors call coreference loss during extraction "the main pipeline bottleneck"; it propagates spurious contradictions.
- Only intrinsic hallucinations are covered.

### (10) Overlap with our contribution
| Capability | Status | Evidence |
|---|---|---|
| Context-grounded | **Yes** | §3.1 |
| Multi-granularity verification | **Context side only** | The multi-scale library is over D. Response-side verification is claim-only. |
| Cross-level disagreement modelling | **No** | The independent max(E) and max(C) over chunks capture support/contradiction conflict *across context windows* for one claim. That is a related signal, but not a response-granularity one. |
| Learned fusion | **No** | Fixed geometric mean with a hard cutoff (Eq. 2) |
| Calibrated probabilities | **No** | Fixed threshold; no ECE, Brier or AUROC (§6.1.3, §9) |
| Adaptive decomposition | **No** | The claim cap is a fixed formula. "Claim Grouping to reduce NLI overhead" is listed as future work (§8). |
| Decomposition-error awareness | **Partial** | The copy-faithful prompt and the coreference failure analysis are discussed. Errors are not modelled. |

---

## 4. Bouchard et al. — "Fine-Grained Uncertainty Quantification for Long-Form Language Model Outputs: A Comparative Study", arXiv 2602.17431

### (1) Bibliographic info and status
- Bouchard, Chauhan, Bajaj, Skarbrevik (CVS Health).
- v1 posted 19 Feb 2026; v2 posted 22 Jun 2026.
- **Journal-ref: Transactions on Machine Learning Research, 2026.** The arXiv comment reads "Accepted by TMLR"; OpenReview forum `gngp4Zz9Sj`.
- **This is not a context-grounded paper.** It addresses closed-book, sampling-based black-box UQ.

### (2) Architecture / pipeline (§3)
A three-stage taxonomy (Table 1):
1. Decomposition δ_g with g ∈ {sentence (spaCy), claim (LLM, Gemini-2.5-Flash)}.
2. Unit scoring c_g(s; E), where the evidence E is **m sampled responses from the same LLM**, not a context. There are four scorer families:
   - unit-response, e.g. claim-response entailment p_e;
   - matched-unit;
   - unit-QA (the claim is turned into a question, then answers are sampled);
   - graph-based (centrality on a claim-response entailment graph, after Jiang et al. 2024).
3. Aggregation A.
- **Consistency functions:** entailment p_e, non-contradiction 1 − p_c, contrasted entailment p_e/(p_e + p_c), cosine similarity, BERTScore, exact match. The NLI model is microsoft/deberta-large-mnli.

### (3) Input and output representations
- Input: a prompt, the original response, and m = 10 sampled responses (no grounding context).
- Output: confidence in [0, 1] per sentence or claim, and per response.

### (4) Granularity
Sentence-level and claim-level scorers are computed and evaluated **separately** and compared. They are never combined.

### (5) Aggregation (§3.4)
- Primary: A_avg = mean of the unit scores.
- Alternatives: minimum, geometric mean, rank-weighted average. "Simple averaging still performed best overall"; the minimum "performed notably worse", reducing Pearson r by 0.10–0.17.
- **Uncertainty-aware decoding (UAD):** claims with c ≤ τ are dropped, the remaining claims are averaged, and an LLM rewrites the response from the retained claims.
- **Nothing is learned in this paper.** The F1-optimal thresholds tuned by grid search in App. A.3 are the only fitted quantity.

### (6) Training
None.

### (7) Uncertainty and calibration
**Unit-level calibration is reported** as ECE and Brier score (§4.2; Tables 15–18; Fig. 14).
- Claim level: scorers are "at best moderately calibrated and rarely attain ECE < 0.1". PageRank, Laplacian and Betweenness centrality have ECE above 0.6.
- Sentence level: scorers are generally less calibrated than claim-level ones.
- **No recalibration method** (Platt, isotonic, etc.) is applied.
- Response-level evaluation uses Pearson and Spearman correlation with the averaged FactScore grade (Table 4), **not** ECE.

### (8) Datasets and evaluation
- **Data:** FactScore-Bio (500 prompts) and the new FactScore-STEM-Geo (400 prompts).
- **Generators:** Gemini-2.5-Flash, Gemini-2.5-Pro, GPT-4o, GPT-4o-mini, Llama-4-Maverick.
- **Labels:** FactScore-style grading against Wikipedia by Gemini-2.5-Flash; only objective claims are kept.
- **Metrics:** unit-level AUROC/AUPRC, ECE/Brier, response-level correlation, accuracy gains from UAD (Fig. 6).
- **Appendix ablations:** grader robustness, claim-decomposition validation, threshold transfer (50/50 calibration/test split, F1-optimal threshold), number of samples.

### (9) Author-stated limitations (§7)
- Fixed temperature, NLI model, embedding model and decomposition LLM.
- Only two granularities: "intermediate granularities such as factoid-level ... warrant future investigation".
- Two datasets and five LLMs.
- Thinking budgets were not varied.
- STEM-Geo is biased toward well-documented entities.
- White-box methods and response-level-only methods are excluded.

### (10) Overlap with our contribution
| Capability | Status | Evidence |
|---|---|---|
| Context-grounded | **No** | Evidence = sampled responses (closed-book), §3.2 |
| Multi-granularity signals | **Yes, but compared, not combined** | Sentence and claim scorers are evaluated side by side (§4.2, §4.4) |
| Cross-level disagreement modelling | **No** | Not discussed |
| Learned fusion | **No** (in this paper) | Mean/min/geo-mean/rank-weighted only (§3.4) |
| Calibration (ECE/Brier) | **Measured, not improved** | Tables 15–18; no recalibration |
| Adaptive decomposition | **No** | UAD filters claims *after* scoring. It is a filter, not selective decomposition. |
| Decomposition-error awareness | **Partial** | App. A.2 "Claim Decomposition Validation". The paper discusses how claim atomicity conflicts with QA inversion (§5). |

### 4b. Related UQLM papers by the same group (checked for learned aggregation)
- **Bouchard & Chauhan, "Uncertainty Quantification for Language Models: A Suite of Black-Box, White-Box, LLM Judge, and Ensemble Scorers"**, arXiv 2504.19254, TMLR 2025 (journal-ref).
  - Proposes a **tunable ensemble** (§3.5, Eq. 12): ŝ = Σ_k w_k ŝ_k, with w_k ∈ [0, 1] and Σ w_k = 1.
  - **The weights are learned** with Optuna on graded responses, using an AUROC objective (threshold-agnostic) or an F1 objective (jointly with τ); evaluation uses 5-fold CV.
  - Short-form, closed-book, **response-level only**; it fuses different *scorer families*, not granularities.
  - My grep of the HTML found no ECE or Brier results.
- **Bouchard et al., "UQLM: A Python Package for Uncertainty Quantification in LLMs"**, arXiv 2507.06196, JMLR 2026. A software paper (not read in full; it is the toolkit housing the above).
- **Chauhan, Gyanchandani, Bouchard, "When Do Supervised UQ Ensembles Improve LLM Hallucination Detection? A Robustness Study"**, arXiv 2608.24492, AACL 2026 Findings (per the arXiv comment).
  - **Learned fusion:** logistic regression (ℓ2), random forest, gradient-boosted trees, and a constrained weighted average over a vector of K UQ scores (§3.3).
  - **Reports ECE:** the best ensemble has the lowest ECE in 29 of 32 settings, "never exceeding 0.06" (§4.2, Tables 12–15).
  - **Long-form setting:** the ensemble runs on **claim-level feature vectors only** (§3.1): "Each claim c ... receives its own scorer vector s(c)". Datasets are FactScore-style Rivers and Mushrooms.
  - Closed-book, with **no grounding context** and **no sentence-level or response-level features fused with claim features**.
  - **This is the strongest precedent for "learned fusion + calibration".** Our novelty must therefore rest on *context-grounded*, *cross-granularity* features, especially disagreement, not on learned fusion or calibration alone.

---

## 5. FactSelfCheck — arXiv 2503.17229 (brief)
- Sawczyn, Binkowski, Janiak, Gabrys, Kajdanowicz. **EACL 2026 Findings** (arXiv comment); v3 posted 30 Jan 2026.
- Black-box and closed-book (based on sampled responses).
- **Facts:** knowledge-graph triples extracted by an LLM.
- **Fact score:** the frequency of the fact across the knowledge graphs of the samples (Eq. 7), or the mean of LLM yes/no support votes over samples or their KGs (Eqs. 8–10).
- **Aggregation (§3.5, Eq. 11):** H_sentence(u) = Agg_{f ∈ KG_u} H_fact(f), with Agg ∈ {**mean**, **max**}. These are fixed functions with **nothing learned**. No response-level fusion with sentence-level signals.
- No calibration metrics were found in the HTML.
- **Limitations:** no fact-level gold labels (fact-level detection was evaluated only through sentence aggregation); computational cost; failure on short sentences.
- Overlap: **No** learned fusion, **No** disagreement modelling, **No** calibration, **No** adaptive decomposition.

---

## 6. Consolidated capability matrix

| Paper | Full text read | Context-grounded | Learned aggregation | Cross-level disagreement | Calibration (ECE/Brier) | Adaptive decomposition | Status |
|---|---|---|---|---|---|---|---|
| RT4CHART 2603.27752 | Yes (v2 HTML) | Yes | **No** (OR/AND rules) | **No** (only local-vs-global context hint) | **No** (labels only) | **No** | arXiv preprint; venue unconfirmed (ASE 2026 submission implied) |
| Enoki 2609.00581 | Yes (v2 HTML) | Yes | **No** (max over chunks + threshold) | **Partial** (coarse-vs-refined *within* a fact) | **No** | **No** | arXiv preprint; no venue found |
| HallDetect 2608.05823 | Yes (v1 HTML) | Yes | **No** (geo-mean + hard cutoff) | **No** (context-scale max(E)/max(C) only) | **No** (fixed 0.5; no AUROC) | **No** | INLG 2026 (ACL Anthology 2026.inlg-long.26) |
| Bouchard et al. 2602.17431 | Yes (v2 HTML) | **No** (closed-book) | **No** (mean/min/geo/rank) | **No** | **Measured only** | **No** (UAD = post-hoc filter) | TMLR 2026 |
| ↳ UQ Ensemble 2504.19254 | Partial (sections grepped) | No | **Yes** (Optuna weighted avg) | No | Not found | No | TMLR 2025 |
| ↳ Supervised UQ Ensembles 2608.24492 | Yes (relevant sections) | No | **Yes** (LR/RF/GBT/weighted avg) | No (claim-level features only) | **Yes** (ECE ≤ 0.06) | No | AACL 2026 Findings |
| FactSelfCheck 2503.17229 | Yes (relevant sections) | No | **No** (mean/max) | No | No | No | EACL 2026 Findings |

## 7. Implications for positioning
1. **None of the four closest context-grounded competitors** (RT4CHART, Enoki, HallDetect, and none of the closed-book papers either) **verifies the response at the response, sentence and claim levels and fuses those signals.** All three context-grounded methods verify claims only and aggregate with fixed rules (OR/AND, max + threshold, geometric mean + cutoff).
2. **No paper explicitly models cross-granularity disagreement** (claim supported, parent sentence contradicted). The nearest analogues, which we should cite and distinguish ourselves from, are:
   - RT4CHART's local-vs-global context re-check (Table 2);
   - Enoki's coarse-vs-refined incremental facts (Fig. 3);
   - HallDetect's independent max-entailment and max-contradiction over a multi-scale context.
3. **Learned fusion plus ECE-level calibration is NOT novel by itself.** Chauhan, Gyanchandani & Bouchard (AACL 2026 Findings) already do supervised LR/RF/GBT ensembles with ECE ≤ 0.06, including claim-level long-form detection. Our claim must be narrower:
   - learned fusion of **context-grounded, multi-granularity NLI features plus explicit disagreement features**, producing calibrated **response-level** probabilities;
   - evaluated against the fixed-rule aggregators (AND-join, geo-mean, mean/max/min) used by the competitors.
4. **Calibration gap in the grounded setting:** none of RT4CHART, Enoki or HallDetect reports ECE or Brier. HallDetect does not even report AUROC. Enoki names verifier calibration as a limitation.
5. **Adaptive/selective decomposition is untouched** by all of them. Enoki gets its efficiency from cheaper extractors, and HallDetect lists "Claim Grouping" as future work.
6. Enoki's Table 9 (sentence-level NLI beats claim-based Enoki on ANAH and some AUROC columns) and Bouchard et al.'s claim-vs-sentence results provide **empirical motivation** that the granularities are complementary.

## Sources
- arXiv HTML: https://arxiv.org/html/2603.27752 · https://arxiv.org/html/2609.00581 · https://arxiv.org/html/2608.05823 · https://arxiv.org/html/2602.17431 · https://arxiv.org/html/2503.17229 · https://arxiv.org/html/2504.19254 · https://arxiv.org/html/2608.24492
- arXiv abstract pages and API (comments and journal-ref fields), queried 2026-12-16
- ACL Anthology, HallDetect at INLG 2026: https://aclanthology.org/2026.inlg-long.26/
- Enoki artifacts: https://huggingface.co/datasets/s-nlp/EnokiQA · https://huggingface.co/s-nlp/enoki-openie-encoder
