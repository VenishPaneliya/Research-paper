# Stage 1: Literature Review
## Multi-Level Semantic Consistency for Detecting Factual Hallucinations in LLMs

**Compiled:** 2026-12-15  **Status:** Stage 1 deliverable (literature exploration only; no experiments have been run)

**Supporting notes, with full per-paper records:**
- [notes/part_A_methods.md](notes/part_A_methods.md): NLI, QA and claim-level verification, and multi-level detectors (28 entries)
- [notes/part_B_uncertainty_datasets.md](notes/part_B_uncertainty_datasets.md): surveys, uncertainty methods, probes, calibration and datasets (31 entries)

Each paper's full record (authors, problem, method, datasets, metrics, findings, limitations, granularity, relevance, source URL) is in those two files. This document gives the overview, the synthesis, the gaps and the hypotheses.

---

## 0. Verification policy and how to read this document

- Every paper was checked against a primary page: the ACL Anthology, an arXiv abstract page, NeurIPS or PMLR proceedings, or Crossref for the ACM and Nature DOIs.
- The four papers the research gap depends on most (RT4CHART, Enoki, HallDetect, Bouchard et al.) were checked a second time, independently, against their arXiv pages on 2026-12-15. Titles, authors and dates matched.
- **Status labels.**
  - **PR**: peer-reviewed, venue confirmed on a primary page.
  - **PR\***: peer-reviewed according to the arXiv comment or journal-ref only. The venue page (often OpenReview, which blocked automated access) was not opened.
  - **Pre**: preprint, no peer-reviewed venue found.
- Numbers quoted here come only from abstracts or full texts that were read. Details marked "unverified" in the notes files must be checked in the PDF before they are cited in the paper.
- Limitations are tagged **[A]** when the authors state them and **[O]** when they are our own analysis.

---

## 1. Structured literature review

### 1.1 Problem framing (surveys)

Ji et al. (2023, *ACM Computing Surveys* 55(12), PR) distinguish *intrinsic* hallucinations, which contradict the source, from *extrinsic* ones, which cannot be verified from the source. Huang et al. (2025, *ACM TOIS* 43(2), PR) refine this distinction for LLMs:
- **Factuality hallucination:** factual contradiction (entity and relation errors) and factual fabrication.
- **Faithfulness hallucination:** inconsistency with the instruction, with the context, or with the response's own logic.

Huang et al. sort detection methods into two families:
- **Fact-checking:** retrieval-based or internal.
- **Uncertainty estimation:** from internal states, or from behaviour such as self-consistency.

This paper sits where the two families meet. It checks the **semantic consistency of a response against supporting context**, which is a fact-checking signal, and it may add **consistency across samples**, which is an uncertainty signal.

### 1.2 Response-level methods

These methods score the whole response with one number.
- **Uncertainty-based.** P(True) (Kadavath et al. 2022, Pre). Semantic entropy (Kuhn et al., ICLR 2023, PR\*; Farquhar et al., *Nature* 630, 2024, PR). Kernel Language Entropy (NeurIPS 2024, PR). EigenScore/INSIDE (ICLR 2024, PR\*). Semantic Entropy Probes (Kossen et al. 2024, Pre).
- **Context-conditioned judges.** Lynx (2024, Pre). AlignScore used holistically (ACL 2023, PR).

Farquhar et al. report a mean AUROC of 0.790 for semantic entropy across 30 task-model pairs, against 0.691 for naive entropy and 0.698 for P(True).

**Limitation.** Most response-level uncertainty work evaluates on *short* answers such as TriviaQA, SQuAD and NQ. A single score cannot locate the error in a long response that is partly correct. The authors of semantic entropy state that it fails when a model is *consistently* wrong **[A]**.

### 1.3 Sentence-level methods

- **NLI over sentence pairs.** SummaC (TACL 2022, PR) traces the poor performance of earlier NLI-based checkers to a *granularity mismatch*. It builds an NLI score matrix over (source sentence, summary sentence) pairs and aggregates it, either with max/mean (SummaC-ZS) or with a learned convolution (SummaC-Conv, 74.4% balanced accuracy). This is the closest early precedent for treating granularity as a design variable.
- **Trained checkers.** FactCC (EMNLP 2020, PR) is weakly supervised, combining classification with span extraction. AlignScore uses a 355M-parameter alignment model trained on about 4.7M examples. MiniCheck (EMNLP 2024, PR) is a 770M model that matches GPT-4 on LLM-AggreFact at about 400x lower cost. FactCG (NAACL 2025, PR) trains on multi-hop graph data.
- **Sampling consistency.** SelfCheckGPT (EMNLP 2023, PR) scores each sentence against N sampled responses using BERTScore, QA, n-gram, NLI or prompt-based variants. The passage score is a plain mean. LUQ (EMNLP 2024, PR) extends sampling consistency to long text.
- **Internal states.** SAPLMA (Azaria & Mitchell, Findings EMNLP 2023, PR) reaches 71–83% accuracy on true/false statements from hidden activations.

**Limitation.** A sentence can mix correct and incorrect content. SelfCheckGPT's authors note this explicitly **[A]**, and a sentence-level label hides it.

### 1.4 Claim-level methods

- **Decompose-then-verify.** FActScore (EMNLP 2023, PR) takes the fraction of supported atomic facts. SAFE/LongFact (NeurIPS 2024, PR\*) checks facts against Google Search and reports F1@K. VeriScore (Findings EMNLP 2024, PR) verifies only claims judged verifiable. FacTool (2023, Pre) and RARR (ACL 2023, PR) use tools and retrieval. FENICE (Findings ACL 2024, PR) aligns claims to source sentences or larger blocks with NLI.
- **Claim-level uncertainty.**
  - Claim-Conditioned Probability (CCP) (Fadeeva et al., Findings ACL 2024, PR) is a white-box method; its authors state that the scores are **not calibrated** **[A]**.
  - Graph-centrality uncertainty (Jiang et al., NeurIPS 2024, PR) reports a 6.8% average relative gain in AUPRC.
  - Conformal factuality (Mohri & Hashimoto, ICML 2024, PR; Cherian et al., NeurIPS 2024, PR\*) filters out claims whose scores fall below a calibrated threshold.
- **Granularity studies.**
  - WiCE (EMNLP 2023, PR): decomposing claims improves entailment models.
  - RefChecker (2024, Pre): subject-relation-object triplets outperform response, sentence and sub-sentence units.
  - Wanner et al. (*SEM 2024, PR): the choice of decomposition method changes FActScore.
  - Molecular Facts (Findings EMNLP 2024, PR): fully atomic facts lose the context needed to verify them.
  - Claimify (ACL 2025, PR\*): proposes measures of extraction coverage and decontextualization.

**Limitation.** Claim-level verdicts are only as good as the decomposition, and decomposition is unstable and loses context. Each claim is scored in isolation. Claim scores are aggregated with fixed rules.

### 1.5 Span- and token-level methods

- Zhou et al. (Findings ACL 2021, PR) introduced token-level hallucination labeling.
- FAVA (COLM 2024, PR\*) detects and edits typed spans.
- LettuceDetect (2025, Pre) is a ModernBERT token classifier with 79.22% example-level F1 on RAGTruth.
- Lookback Lens (EMNLP 2024, PR) uses attention-map features over 8-token windows.

These methods localize errors well, but they need a rule to lift token decisions to a response decision.

### 1.6 Explicitly multi-level and hierarchical work (critical for novelty)

| Work | Levels | Aggregation | Status |
|---|---|---|---|
| Factcheck-Bench (Wang et al.) | Claim, sentence, document **labels** | Benchmark. Detectors evaluated mainly at claim level; best F1 for false-claim detection is 0.63. | Findings EMNLP 2024, PR |
| FactSelfCheck (Sawczyn et al.) | Fact (triplet) → sentence → passage | Sampling consistency; aggregation details to be confirmed in the PDF | Findings EACL 2026, PR\* |
| Bouchard et al. | Sentence vs claim → response | Compares mean, min, geometric and rank-weighted rules. **Mean beats min.** Claim-level generally beats sentence-level. | TMLR 2026, PR\* |
| RT4CHART (Yu et al.) | Claim → span → answer; local then global verification | Hierarchical pipeline; answer F1 0.776 on RAGTruth++ | Pre (Mar 2026) |
| HallDetect (Oukelmoun et al.) | Atomic claim vs **multi-scale** source chunks → response | Asymmetric rule: flag if any claim is confidently contradicted | Pre (Aug 2026) |
| Enoki (Rykov et al.) | Claim + span + entity ("multi-level") | OpenIE facts projected to spans; releases EnokiQA | Pre (Sep 2026) |
| Mycelium (Belikova & Rykov) | Meta-study of benchmark granularity | Taxonomy; proposes Span Coverage F1 | Pre (Oct 2026) |

**Key observation.** "Multi-level hallucination detection" already exists as a term (Enoki) and as hierarchical pipelines (RT4CHART, HallDetect). **The three levels proposed in the original brief are therefore not a novel contribution by themselves.**

---

## 2. Research comparison table (35 core papers)

Legend:
- **Gran.** R = response, S = sentence, C = claim, Sp = span, T = token.
- **Ev.** Whether external evidence or context is used: Ctx = provided context, Web = search, KB = knowledge base, ✗ = none (sampling or internal).
- **Agg.** How unit scores become a response score.

| # | Paper (first author) | Year | Venue / status | Gran. | Paradigm | Ev. | Agg. | Main limitation |
|---|---|---|---|---|---|---|---|---|
| 1 | Survey of Hallucination in NLG (Ji) | 2023 | ACM CSUR, PR | all | Survey | – | – | Mostly pre-LLM [O] |
| 2 | Survey on Hallucination in LLMs (Huang) | 2025 | ACM TOIS, PR | all | Survey | – | – | Coverage ends around late 2024 [O] |
| 3 | FactCC (Kryściński) | 2020 | EMNLP, PR | S (+Sp) | Weakly-supervised classifier | Ctx | – | Narrow synthetic error types [O] |
| 4 | SummaC (Laban) | 2022 | TACL, PR | S→R | NLI matrix | Ctx | max/mean, learned conv | Misses sub-sentence errors [O] |
| 5 | QAFactEval (Fabbri) | 2022 | NAACL, PR | answer span→R | QA (+NLI) | Ctx | mean | Expensive multi-model pipeline [O] |
| 6 | LMs (Mostly) Know What They Know (Kadavath) | 2022 | Pre | R | P(True), P(IK) | ✗ | – | RLHF models miscalibrated [A] |
| 7 | Semantic Uncertainty (Kuhn) | 2023 | ICLR, PR\* | R | Semantic entropy | ✗ | – | Short answers only [A/O] |
| 8 | SelfCheckGPT (Manakul) | 2023 | EMNLP, PR | S→R | Sampling consistency | ✗ | mean | Mixed-fact sentences [A] |
| 9 | AlignScore (Zha) | 2023 | ACL, PR | chunk×S→R | Unified alignment | Ctx | fixed heuristic | No localization [O] |
| 10 | WiCE (Kamoi) | 2023 | EMNLP, PR | C, sub-S | Entailment dataset + decomposition | KB (Wiki) | – | Human-written claims [O] |
| 11 | FActScore (Min) | 2023 | EMNLP, PR | C→R | Retrieve + LM verify | KB | mean | Precision only; depends on decomposer [O] |
| 12 | Factcheck-Bench (Wang) | 2024 | Findings EMNLP, PR | C, S, R labels | Benchmark + pipeline | Web | – | Small, costly annotation [O] |
| 13 | Semantic entropy, Nature (Farquhar) | 2024 | Nature, PR | R, C | Semantic entropy + claim questions | ✗ | mean over claims | Fails on consistent errors [A] |
| 14 | INSIDE / EigenScore (Chen) | 2024 | ICLR, PR\* | R | Internal-state consistency | ✗ | – | White-box; short QA [A] |
| 15 | CCP token-level UQ (Fadeeva) | 2024 | Findings ACL, PR | C | Claim-conditioned probability | ✗ | – | **Scores uncalibrated** [A] |
| 16 | FENICE (Scirè) | 2024 | Findings ACL, PR | C vs S/blocks | NLI + claim extraction | Ctx | – | Summarization only [O] |
| 17 | SAFE / LongFact (Wei) | 2024 | NeurIPS, PR\* | C→R | Search-augmented LLM | Web | F1@K | Commercial API drift [O] |
| 18 | MiniCheck / LLM-AggreFact (Tang) | 2024 | EMNLP, PR | S/C | Small trained checker | Ctx | – | No localization; needs a grounding document [O] |
| 19 | Closer Look at Claim Decomposition (Wanner) | 2024 | *SEM, PR | C | Decomposition analysis | KB | – | Decomposer changes scores [A] |
| 20 | Molecular Facts (Gunjal) | 2024 | Findings EMNLP, PR | between C and S | Decontextualization | KB | – | Extra LLM step [O] |
| 21 | VeriScore (Song) | 2024 | Findings EMNLP, PR | verifiable C→R | Search + LLM | Web | ratio | LLM decides what is verifiable [O] |
| 22 | RefChecker (Hu) | 2024 | Pre | triplet (compared to R/S/sub-S) | Extractor + checker | Ctx/KB | – | Triplets lose context [O] |
| 23 | FAVA (Mishra) | 2024 | COLM, PR\* | typed Sp | Retrieval-augmented detect + edit | Web | – | Synthetic training data [O] |
| 24 | LUQ (Zhang) | 2024 | EMNLP, PR | S→R | Long-text sampling UQ | ✗ | mean | Details unverified |
| 25 | Graph-based uncertainty (Jiang) | 2024 | NeurIPS, PR | C | Claim-response graph centrality | ✗ | – | Labels from an LLM judge [O] |
| 26 | Lookback Lens (Chuang) | 2024 | EMNLP, PR | Sp (8-token windows) | Attention-ratio probe | Ctx | – | Needs 1–2k labelled examples [A] |
| 27 | Conformal Factuality (Mohri) | 2024 | ICML, PR | C→R guarantee | Conformal claim filtering | ✗/KB | threshold | Marginal coverage only [A] |
| 28 | LettuceDetect (Kovács) | 2025 | Pre | T→R | ModernBERT token classifier | Ctx | rule | Trained on RAGTruth only [O] |
| 29 | FactCG (Lei) | 2025 | NAACL, PR | C | NLI-style checker, graph data | Ctx | – | No sub-claim localization [O] |
| 30 | Claimify (Metropolitansky) | 2025 | ACL, PR\* | C extraction | Extraction evaluation | – | – | Extraction only, not detection [O] |
| 31 | FactSelfCheck (Sawczyn) | 2026 | Findings EACL, PR\* | fact→S→R | Sampling knowledge graph | ✗ | to confirm | Needs multiple samples [O] |
| 32 | Fine-grained UQ comparison (Bouchard) | 2026 | TMLR, PR\* | S vs C→R | Taxonomy + comparison | ✗ | mean/min/geo/rank | Two levels only; fixed rules [A/O] |
| 33 | RT4CHART (Yu) | 2026 | Pre | C→Sp→R | Hierarchical verification | Ctx | pipeline | Benchmarks re-annotated by the authors [O] |
| 34 | HallDetect (Oukelmoun) | 2026 | Pre | C vs multi-scale→R | Encoder entailment | Ctx | any-contradiction | Asymmetric hand-set rule [O] |
| 35 | Enoki (Rykov) | 2026 | Pre | C + Sp + entity | OpenIE verification | Ctx | projection | No sentence or response consistency [O] |

**Further verified entries, cited where needed** (full records in the notes files): Zhou et al. 2021 (Findings ACL, PR); RARR (ACL 2023, PR); FacTool (2023, Pre); SAPLMA (Findings EMNLP 2023, PR); LM-Polygraph (EMNLP 2023 demo, PR); FELM (NeurIPS 2023 D&B, PR\*); Kernel Language Entropy (NeurIPS 2024, PR); Semantic Entropy Probes (2024, Pre); Cherian et al. conformal (NeurIPS 2024, PR\*); Dense X Retrieval (EMNLP 2024, PR); Lynx (2024, Pre); Mycelium (2026, Pre).

### 2.1 Datasets: which ones support which levels

| Dataset | Venue | Label unit | Evidence provided | Human gold? | License | Fit for R / S / C |
|---|---|---|---|---|---|---|
| Factcheck-Bench | Findings EMNLP 2024 | Claim + sentence + document | Web evidence | Yes | see repo | **R ✓ S ✓ C ✓** (only aligned 3-level set; small) |
| RAGTruth | ACL 2024 | Word span + response, 4 types | Retrieved context | Yes (91.8% response, 78.8% span agreement) | MIT | R ✓; S derivable from spans; C needs mapping |
| LLM-AggreFact | EMNLP 2024 | Claim/sentence binary | Grounding document | Yes (from 11 sources) | CC BY-ND 4.0, **eval only** | S/C ✓ (cannot be used for training) |
| WikiBio GPT-3 (SelfCheckGPT) | EMNLP 2023 | Sentence (3-way), with 20 samples per passage | Wikipedia passage | Yes | CC BY-SA 3.0 | S ✓, R by aggregation |
| FELM | NeurIPS 2023 D&B | Segment + error type | Reference links | Yes | CC BY-NC-SA 4.0 | S ✓, R ✓ |
| FRANK | NAACL 2021 | Sentence + error type | Source article | Yes | MIT | S ✓ (summarization) |
| ExpertQA | NAACL 2024 | Claim | URL + passage per claim | Yes | repo MIT; data license unverified | C ✓ |
| EnokiQA | 2026 preprint | Claim + span | yes | to check | to check | C ✓ (new; verify release) |
| HaluEval | EMNLP 2023 | Response binary | Knowledge / document | Partly synthetic | MIT | R only |
| TruthfulQA | ACL 2022 | Response | Reference answers | Yes | Apache-2.0 | R only (tests "consistently wrong" cases) |
| FEVER | NAACL 2018 | Claim (S/R/NEI) | Wikipedia sentences | Yes | unverified | C-verifier pre-training only (not LLM outputs) |
| HaluEval 2.0 / LongFact / FactBench / HalluLens | 2024–2025 | Statement or fact | Auto (LLM or search judge) | **No human gold at scale** | mixed | Only as auxiliary data |

**Implication.** Datasets with aligned *response + sentence + claim* gold labels are rare. Factcheck-Bench is the only verified one, and it is small. RAGTruth spans can be deterministically projected to sentences, but claim-level gold labels would require **new annotation of a subset**. That is a Stage 3 decision and is not assumed here.

---

## 3. Summary of existing methodologies

| Family | Core signal | Typical encoder or model | Strength | Weakness |
|---|---|---|---|---|
| Embedding similarity | Cosine similarity of context and response embeddings (Sentence-BERT) | Bi-encoder | Fast | Insensitive to negation and number swaps; "similar but contradictory" text passes |
| NLI / cross-encoder | P(entail / neutral / contradict) | DeBERTa/RoBERTa-MNLI, AlignScore, MiniCheck | Strong, cheap, local | Granularity mismatch; long-context limits |
| QA-based | Answer agreement on generated questions | QG + QA models | Interpretable | Costly; QG errors (claim-QA rarely exceeds 0.6 AUROC per Bouchard) |
| Decompose-then-verify | Claim support rate | LLM extractor + retriever + verifier | Localizes partial errors | Decomposition instability; context loss; fixed aggregation |
| Sampling consistency | Agreement across N samples | NLI/BERTScore over samples; semantic entropy | No evidence needed | N× generation cost; fails on consistent errors |
| Internal-state probes | Hidden states / attention | Linear or MLP probes | Single pass | White-box only; distribution shift |
| Conformal / calibration | Thresholds with coverage guarantees | Any claim scorer | Formal guarantees | Only as good as the score; marginal coverage |
| Hierarchical / multi-level | Claim → span/sentence → response | Pipelines (RT4CHART, HallDetect, Enoki) | Localization + verdict | Fixed rules; levels used as a pipeline, not as complementary evidence |

---

## 4. Identified limitations (cross-cutting)

1. **L1: Aggregation is hand-designed.** Every multi-unit method found uses a fixed rule. Examples: FActScore's mean, SelfCheckGPT's mean, SummaC-ZS's max/mean, SAFE's F1@K, HallDetect's any-contradiction rule, and Bouchard's mean/min/geometric/rank comparison. SummaC-Conv learns a convolution, but only over sentence-pair scores at a single level. No verified work *learns* how to combine response-, sentence- and claim-level evidence.
2. **L2: Levels are used as a pipeline, not as complementary evidence.** RT4CHART and Enoki use finer levels to *replace* coarser judgements and project the results back to spans. None of them asks whether the coarser judgement adds information the finer one lacks, for example context lost in decomposition.
3. **L3: Decomposition errors propagate unchecked.** Wanner et al. and Molecular Facts show that claim-level scores depend on the decomposer and that atomic claims lose context. No method uses *disagreement between a claim and its parent sentence* as a signal of a decomposition error.
4. **L4: Calibration is rarely measured.** Most papers report AUROC, AUPRC or F1 only. CCP's authors state its scores are uncalibrated. Bouchard et al. report ECE and Brier score but do not optimize for them. Calibrated output is needed for thresholding and for conformal use.
5. **L5: Evidence findings conflict about the best granularity.** RefChecker favours triplets, Bouchard favours claims over sentences, Molecular Facts favours an intermediate unit, and SummaC favours sentence pairs. This conflict suggests the optimal granularity varies by *instance*, which is an argument for adaptive or fused levels.
6. **L6: Cost.** Claim-level pipelines call an LLM several times per response, and sampling methods need N generations. Small encoder checkers such as MiniCheck, FactCG and LettuceDetect show that small models can compete, but none of them fuses granularities.
7. **L7: Evaluation.** Aligned multi-level gold labels are scarce. Several recent benchmarks use LLM-judge labels, and benchmark construction choices strongly affect scores (Mycelium). Results on a single benchmark are fragile.

---

## 5. Potential research gaps

| Gap | Description | Addressed by prior work? | Feasible on a 4 GB GPU? |
|---|---|---|---|
| G1 | Learned fusion of response-, sentence- and claim-level consistency evidence, compared with fixed aggregation rules | No (fixed rules only: L1) | Yes (frozen encoders + small aggregator) |
| G2 | Cross-level disagreement as a feature for decomposition errors and partial errors | No (L3) | Yes |
| G3 | Calibrated multi-level hallucination scores (ECE/Brier as primary metrics) | Partly (calibration reported, not optimized: L4) | Yes |
| G4 | Instance-adaptive granularity: decompose into claims only when needed | Partly (HallDetect is lightweight but not adaptive) | Yes |
| G5 | A small aligned R/S/C-labelled evaluation subset (e.g., a RAGTruth subset) | Partly (Factcheck-Bench, EnokiQA) | Annotation effort; no GPU needed |
| G6 | Evidence-based plus sampling-based fusion for "consistently wrong" errors | Partly (separate lines of work) | Harder: needs sampled generations (WikiBio GPT-3 has them pre-computed) |

---

## 6. Five research hypotheses

All five are **hypotheses to be tested**, not findings.

**H1: Complementarity of granularities.** A detector that fuses response-, sentence- and claim-level NLI consistency features outperforms the best single-level detector (AUPRC and MCC). The gain is largest on *partially hallucinated* responses, where most content is correct.
*Falsified if* fusion does not beat the best single level by more than the seed-to-seed variance (paired bootstrap, p < 0.05).

**H2: Cross-level disagreement detects decomposition failure.** When a claim is judged "supported" but its parent sentence is judged "contradicted", or the reverse, the claim-level verdict is unreliable more often than chance. Adding explicit disagreement features (differences in the entailment and contradiction probabilities of a claim and its parent sentence) improves claim-level precision on unsupported claims.
*Falsified if* the disagreement rate does not differ between correct and incorrect claim verdicts.

**H3: Learned aggregation outperforms fixed rules.** A lightweight learned aggregator outperforms mean, min, max, geometric-mean and any-contradiction rules for claim → sentence → response aggregation. The candidate is monotone or attention-based pooling over claims and sentences, with fewer than 1M parameters on top of frozen encoders. Bouchard et al. found mean beats min among *fixed* rules; H3 tests whether learning helps beyond that.
*Risk:* small training sets may cause overfitting, so the aggregator must be evaluated across datasets.

**H4: Calibrated multi-level scores.** Post-hoc calibration (temperature or isotonic scaling) of the fused score lowers ECE and Brier score compared with raw NLI probabilities and uncalibrated claim scores, without lowering AUROC. Calibrated claim scores also retain more claims under conformal filtering at the same target factuality level, following Mohri & Hashimoto.

**H5: Adaptive granularity reduces cost.** A cascade that triggers claim decomposition only for sentences whose sentence-level score is uncertain keeps at least 90% of the full multi-level F1 while reducing claim-extraction calls substantially. The proportion of calls saved is reported, not assumed.

---

## 7. Recommended research gap

### Recommendation: G1 + G2 + G3, a calibrated, learned cross-granularity evidence fusion

**Working title (proposed revision):**
*"Beyond Fixed Aggregation: Calibrated Cross-Granularity Evidence Fusion for Detecting Partial Factual Hallucinations in LLM Responses"*

**Core claim to test.** Response-, sentence- and claim-level consistency are **complementary** rather than redundant. Specifically:
- Coarser levels supply context that decomposition loses.
- Finer levels expose partial errors that coarser levels average away.
- Disagreement between levels is itself informative.

A learned, calibrated fusion of the three levels should therefore beat both single-level detectors and the fixed-rule hierarchical pipelines published in 2024–2026.

**Why this gap.**
1. **It survives the novelty check.** "Multi-level" alone is taken (Enoki, RT4CHART, HallDetect). The *aggregation and complementarity question* is open: every verified multi-unit method uses a fixed rule, and the most systematic comparison (Bouchard et al., TMLR 2026) covers two levels and fixed rules only.
2. **It is grounded in documented limitations:** decomposer sensitivity (Wanner et al.), context loss (Molecular Facts), uncalibrated claim scores (CCP, author-stated), conflicting granularity findings (RefChecker vs Bouchard vs Molecular Facts), and partial-error masking at sentence level (SelfCheckGPT, author-stated).
3. **It is falsifiable with clean ablations.** The ablations are R / S / C / R+S / S+C / R+S+C, learned vs fixed aggregation, with and without disagreement features, and calibrated vs uncalibrated. This matches the ablation plan in the original brief.
4. **It fits the compute budget.** Frozen NLI encoders (DeBERTa-v3 or MiniCheck-class, under 1B parameters, fp16) plus an aggregator of under 1M parameters can be trained on an RTX 2050 (4 GB). Claim extraction can be precomputed once, with a small 4-bit instruction model locally or on Colab, and cached.
5. **Its result is useful either way.** If fusion does not help, a careful negative result, showing that claim-level verification with mean aggregation is sufficient, is still a publishable contribution in its own right, and it extends Bouchard et al. to the evidence-grounded setting.

**Scope decision to confirm in Stage 2.** Restrict the work to the **evidence-grounded setting**: context plus response, as in RAGTruth, LLM-AggreFact, Factcheck-Bench and WikiBio GPT-3 with its reference passage. This setting matches the proposed pipeline ("Input Context + LLM-Generated Response"), avoids dependence on a web-search API, and keeps experiments reproducible. Sampling-based consistency (G6) becomes an optional extension.

**Risks to manage.**
- **The novelty window is closing.** Three of the closest papers appeared as preprints between March and October 2026. Re-run the literature search immediately before submission.
- **Aligned three-level labels are scarce.** Plan a small, carefully annotated subset (G5), with inter-annotator agreement reported.
- **H3 may fail.** Learned aggregation may not beat mean on small data. Report this honestly if so.
- **Baselines to reproduce or cite:** MiniCheck, AlignScore, SummaC, SelfCheckGPT-NLI, FActScore-style mean, HallDetect-style any-contradiction rule, and LettuceDetect on RAGTruth.

---

## 8. Remaining work before Stage 2

- [ ] Read the full PDFs of RT4CHART, HallDetect, Enoki and FactSelfCheck to confirm their aggregation mechanisms. The current descriptions rely on abstracts, and some details came from search snippets.
- [ ] Confirm the Factcheck-Bench and EnokiQA release format and license.
- [ ] Confirm the venues marked PR\* on OpenReview: Kuhn, INSIDE, Bouchard, LongFact, FAVA, Cherian.
- [ ] Fill the "unverified" metric and dataset fields (AlignScore, WiCE, MiniCheck, etc.) from the PDFs before citing numbers.
- [ ] Decide the scope: evidence-grounded only, or grounded plus sampling.
