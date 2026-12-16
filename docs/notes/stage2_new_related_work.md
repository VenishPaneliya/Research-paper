# Stage 2: novelty threat search (new related work, 2023 to Dec 2026)

Search date: 2026-12-16. Planned contribution under test:

> Context-grounded hallucination detection (context + response) that learns to integrate factuality evidence across response, sentence and atomic-claim levels, explicitly models cross-granularity disagreement, and outputs calibrated hallucination probabilities; optionally with adaptive (selective) claim decomposition.

Excluded (already catalogued): Enoki 2609.00581, RT4CHART 2603.27752, HallDetect 2608.05823, Bouchard et al. 2602.17431, FactSelfCheck, SummaC, AlignScore, MiniCheck, FENICE, FActScore, SAFE, VeriScore, RefChecker, Molecular Facts, Wanner et al., CCP, LettuceDetect, Lynx, FAVA, Jiang graph UQ, Mohri/Cherian conformal factuality, SelfCheckGPT, LUQ, Lookback Lens.

Method: web search (arXiv, ACL Anthology, AAAI OJS, Zenodo, OpenReview mirrors), then verification on the primary page. "Abstract only" means only the abstract or listing page was read. Full text was read where marked.

Sub-claim key used in the table:
- **G** = multi-granularity (response + sentence + claim) evidence integration
- **L** = learned aggregation/fusion
- **D** = explicit cross-granularity disagreement modeling
- **C** = calibrated probabilities (ECE etc.)
- **A** = adaptive / selective decomposition or cascade

---

## 1. Verified papers

### 1.1 EC-MHD: Evidence-Calibrated Multi-Signal Hallucination Detection in LLMs
- Authors: P. N. Pagare, O. S. Kute, M. P. Sonvane. 2026 (Zenodo v1, 21 Aug 2026), DOI 10.5281/zenodo.22048081; listed in *Journal of Interdisciplinary Science and Technology (Online)* 1(2):1-6. Peer review not evident; small, new journal.
- URL: https://zenodo.org/records/22048081
- What it does: decomposes the response into atomic claims. For each claim it computes 5 signals (evidence entailment, contradiction evidence, semantic entropy, self-consistency, confidence), calibrates each signal on held-out data (temperature scaling or isotonic), and fuses them with an L2-regularized logistic layer whose fused output is calibrated again. Claim risks are aggregated into a response risk by a fixed mix of weighted-mean and max claim risk, with a three-way decision (Reliable / Hallucinated / Abstain).
- Granularity: claim to response only. No sentence level. Fusion is across *signal types*, not across granularities.
- Aggregation: learned at the claim level (logistic). Fixed at the response level (mean/max mix).
- Disagreement: none across granularities. The abstention band is the only ambiguity handling.
- Calibration: yes, as a design (temperature/isotonic, ECE planned).
- Adaptive: no.
- **No empirical results.** The paper says results are left to future work.
- Read: full text (PDF text extracted; key sections 3.4-3.5 and the ablation plan).
- **Threat: Medium.** It is the closest conceptual overlap on "learned calibrated fusion of evidence for grounded hallucination detection with response-level aggregation". It does not cover G (sentence level), D, or A, and has no experiments. Cite it and distinguish it: our method fuses across *granularities*, theirs across *signal channels*.

### 1.2 HALT-RAG: Task-Adaptable Hallucination Detection with Calibrated NLI Ensembles and Abstention
- Authors: S. Goswami, S. Kurra. arXiv 2509.07475 (Sep 2025). Preprint, no venue listed.
- URL: https://arxiv.org/abs/2509.07475
- What it does: two frozen NLI models (RoBERTa-large-MNLI, DeBERTa-v3-large) score fixed 320-token windows. It applies max/mean pooling, adds lexical features (ROUGE-L, Jaccard, length ratios), and feeds them to a logistic regression / LinearSVC meta-classifier with 5-fold OOF training. Calibration uses Platt (QA) or isotonic (summarization, dialogue) and reports ECE of 0.005-0.013. Abstention uses a precision-constrained threshold.
- Granularity: fixed token windows to response. No sentences or claims.
- Aggregation: learned (stacking).
- Disagreement: none.
- Calibration: yes (ECE reported).
- Adaptive: no.
- Read: full text (HTML).
- Limits it states: evaluated only on HaluEval; errors at window boundaries.
- **Threat: Medium.** It already establishes "learned stacking of NLI scores + post-hoc calibration + ECE" for grounded detection, so C+L alone is not novel. It has no claim or sentence level and no disagreement modeling.

### 1.3 RAIM: Robust Aggregation of Inexpensive Models for Hallucination Detection
- Authors: E. Onofri, R. Di Pietro. arXiv 2609.39229 (30 Sep 2026). Preprint.
- URL: https://arxiv.org/abs/2609.39229
- What it does: a panel of cheap 4-9B LLM judges for faithfulness, combined with cross-fitted stacked logistic regression. An admissibility test, using the judges' outputs on a calibration set, decides when aggregation beats the best single member. The authors report about 93% of frontier-judge kappa at about 1/64 of the cost across 8 benchmarks.
- Granularity: single level (response or claim item, per benchmark). It aggregates across *detectors*, not granularities.
- Aggregation: learned. Disagreement among *members* (error diversity) is analysed as the condition for gains.
- Calibration: a calibration set is used for the admissibility test. ECE not confirmed.
- Adaptive: no (it notes cascades as an alternative).
- Read: abstract only.
- **Threat: Medium-Low.** It overlaps on learned stacking and on reasoning about disagreement, but the disagreement is between detectors at one granularity. It is a useful baseline and a useful framing ("aggregation helps only if members err on different items"). That framing applies directly to our cross-granularity motivation and should be cited.

### 1.4 Jev-as-a-Judge for RAG Claim Verification: Confidence-Gated Cascading
- Authors: A. Do Rosario, K. Atef. arXiv 2610.20634 (30 Sep 2026). Preprint.
- URL: https://arxiv.org/abs/2610.20634
- What it does: a confidence-gated cascade from a non-generative verifier to a frontier LLM on 495 LLM-AggreFact claims. It matches frontier accuracy at about 1/3 of the cost. A random-escalation control does equally well, which means the savings come from how much is escalated, not from which claims are chosen.
- Granularity: claim only. Aggregation: none (routing).
- Calibration: confidence gating; no ECE focus.
- Adaptive: yes (cascade over verifiers, not over decomposition).
- Read: abstract only.
- **Threat: Low-Medium for A.** Cost-aware cascades for grounded claim verification exist. It does not decide *whether to decompose*. Its negative result (random escalation is as good) is a warning that our selective-decomposition gate must beat a random-gating control.

### 1.5 Decision Models as Judges for Hallucination Detection
- Authors: H. Liu, Z. Xue, Z. Wang, J. Mu, Z. Ma, S. Feng, L. Li. arXiv 2610.37229 (27 Oct 2026). Preprint.
- URL: https://arxiv.org/abs/2610.37229
- What it does: five discriminative "decision models" vs a generative judge on 9,852 items across 5 hallucination types. It runs a calibration analysis (decision models are mildly overconfident) and a confidence cascade that gains 1.9-3.3 points at 1-3% of the cost.
- Granularity: single. Aggregation: cascade.
- Calibration: analysed. Adaptive: yes (cascade).
- Read: abstract only.
- **Threat: Low.** It is evidence that calibration and cascades of grounded detectors are being studied. There is no multi-granularity.

### 1.6 Optimizing Decomposition for Optimal Claim Verification (DyDecomp)
- Authors: Y. Lu, N. Ziems, H. Dang, M. Jiang. arXiv 2503.15354; ACL 2025 (long, 2025.acl-long.254). Peer-reviewed.
- URL: https://arxiv.org/abs/2503.15354 ; https://aclanthology.org/2025.acl-long.254/
- What it does: frames decomposition as bilevel optimization and learns an RL decomposition policy that adapts claim atomicity to what each verifier prefers, using verifier-confidence feedback. It reports +0.07 confidence and +0.12 accuracy.
- Granularity: claim atomicity (an adaptive granularity). Aggregation: not the focus.
- Disagreement: no. Calibration: no.
- Adaptive: **yes, adaptive decomposition granularity** (not "whether to decompose" for cost reasons).
- Read: abstract only.
- **Threat: Medium for sub-claim A.** "Adaptive decomposition" is not novel in itself. A selective *decompose vs. don't decompose* gate driven by cost and uncertainty, inside a cross-granularity detector, is still distinct. Cite it and position against it.

### 1.7 Atomic Calibration of LLMs in Long-Form Generations
- Authors: C. Zhang, R. Yang, Z. Zhang, X. Huang, S. Yang, D. Yu, N. Collier. arXiv 2410.13246; ACL 2025 KnowFM (oral) and AACL-IJCNLP 2025.
- URL: https://arxiv.org/abs/2410.13246
- What it does: calibration at the atomic-claim level vs the response (macro) level. It proposes two confidence-fusion strategies and finds that atomic calibration is worse and that atomic-level information improves macro calibration.
- Granularity: claim + response. Aggregation: fusion strategies (fusion of confidence-elicitation methods).
- Disagreement: no. Calibration: yes (core).
- Context-grounded: **no** (model's own confidence, not context grounding).
- Read: abstract only.
- **Threat: Medium-Low.** It covers "calibration across atomic vs response levels" for intrinsic confidence, not for context-grounded detection. Must cite.

### 1.8 FRANQ: Faithfulness-Aware Uncertainty Quantification for Fact-Checking RAG Output
- Authors: E. Fadeeva, A. Rubashevskii, D. Piatrashyn, R. Vashurin, S. Dhuliawala, A. Shelmanov, T. Baldwin, P. Nakov, M. Sachan, M. Panov. arXiv 2505.21072 (v5, Apr 2026); search results indicate ACL Findings 2026 (2026.findings-acl.338). I did not open the Anthology page.
- URL: https://arxiv.org/abs/2505.21072
- What it does: estimates faithfulness to the retrieved context first, then applies different UQ methods depending on the outcome. It separates factuality from faithfulness and builds a long-form QA dataset labelled for both.
- Granularity: statement/claim level. Aggregation: conditional (faithfulness-gated combination).
- Calibration: not stated in the abstract.
- Read: abstract only.
- **Threat: Low-Medium.** It is the main "evidence-aware UQ for RAG" work. Its conditioning on context support is a form of combining two evidence sources, but it involves no granularity fusion or disagreement modeling.

### 1.9 Mycelium: A Meta-Study of Hallucination Detection Across Provenance, Typology, and Granularities
- Authors: J. Belikova, E. Rykov. arXiv 2610.33608 (24 Oct 2026). The listing shows a Springer DOI (10.1007/978-3-032-41546-2_17), which may indicate a published proceedings version (unconfirmed).
- URL: https://arxiv.org/abs/2610.33608
- What it does: meta-study of benchmarks along three axes. It finds that transfer across units is asymmetric (spans or claims can be aggregated upward, but a response-level verdict cannot be pushed down). Projecting claim verdicts onto sentences reduces variation caused by the extractor. It also argues that the aggregation rule and calibration protocol must be reported, and proposes Span Coverage F1.
- Granularity: analysis across all levels. Fusion: **none proposed**. Disagreement: within the span level only (annotators). It explicitly does not study cross-granularity disagreement.
- Read: full text (HTML, targeted read).
- **Threat: Low (supportive).** It is a strong motivating citation: it states that decomposition is part of detection and that the aggregation rule matters, and it leaves cross-granularity disagreement unexamined.

### 1.10 SIRIN: Unified Toolkit for Detecting Contextual Hallucinations in RAG and Memory-Grounded Systems
- Authors: J. Belikova, R. Parchiev, M. Filimonov, K. Polev, A. Savchenko, M. Makarenko. arXiv 2608.00033 (Jul 2026). Preprint (demo toolkit).
- URL: https://arxiv.org/abs/2608.00033
- What it does: one interface covering probes, UQ and judge detectors, with response- and span-level outputs, an answerability check, and side-by-side comparison of detectors. It reports a LoRA Qwen3-4B judge at 91.8-93.5 AUROC on RAGTruth subsets (per search snippet).
- Granularity: response + span, reported separately. No fusion described.
- Read: abstract only.
- **Threat: Low.** Useful as infrastructure and a baseline.

### 1.11 ConfFuse: Global-Local Confidence Fusion for Hallucination Detection in Mathematical Reasoning
- Authors: Bo Zhang et al. AAAI 2026 (vol. 40). Peer-reviewed.
- URL: https://ojs.aaai.org/index.php/AAAI/article/view/40762 (the OJS page blocked the automated fetch; details come from search snippets of the abstract)
- What it does: a weighted fusion of a global (whole-chain) hallucination score and the lowest local (step-level PRM) score. The stated motivation includes cases where a local error is later *self-corrected*, which is a cross-granularity conflict.
- Granularity: response + step. Aggregation: weighted (fixed or tuned, not a learned network as far as the snippet shows).
- Disagreement: implicit (the motivation names global/local conflict).
- Context-grounded: **no** (math reasoning).
- Read: abstract only (snippet).
- **Threat: Low-Medium.** It is the closest published example of "global vs local level fusion motivated by conflict between levels", but it is in a different task family. Cite it as an analogous idea.

### 1.12 G2LDetect: A Global-to-Local Approach for Hallucination Detection
- Authors: X. Cheng, Z. Tan, Z. Zheng, W. Lu. AAAI 2025, 39(1):102-109. Peer-reviewed.
- URL: https://ojs.aaai.org/index.php/AAAI/article/view/31985
- What it does: converts the text into a tree, extracts local pieces along tree paths, and verifies them with global context. Gains are largest on long texts.
- Granularity: global and local, hierarchical. Aggregation: rule-based traversal. No calibration.
- Read: abstract only.
- **Threat: Low.**

### 1.13 Temporal Multi-Signal Fusion for Token-Level Hallucination Detection
- Author: a single independent researcher (per Zenodo). arXiv 2608.18115 (mid-2026). Preprint.
- URL: https://arxiv.org/abs/2608.18115
- What it does: a 33-dimensional per-token feature vector (text statistics, DeBERTa NLI, TinyLlama surprisal) with temporal derivatives, fed to a BiGRU sequence labeler. It reports 0.840 AUC on RAGTruth (per snippet).
- Granularity: token only. Aggregation: learned fusion across signal types.
- Read: abstract only (search snippets).
- **Threat: Low.**

### 1.14 TokenHD: Scalable Token-Level Hallucination Detection in LLMs
- Authors: R. Min, T. Pang, C. Du, M. Cheng, Y. R. Fung. arXiv 2605.12384 (May 2026). Preprint.
- URL: https://arxiv.org/abs/2605.12384
- What it does: token-level detector for reasoning text, with a data engine and importance-weighted training. A search snippet mentioned an adaptive ensemble of critics, but the abstract does not confirm it.
- Granularity: token. Not context-grounded RAG.
- Read: abstract only.
- **Threat: Low.**

### 1.15 GauntletScore: Auditable Fact-Checking Matching the Best Published Checkers on LLM-AggreFact
- Authors: E. Hobbs, J. Hinson. arXiv 2611.22027 (Nov 2026). Preprint. A follow-up, arXiv 2612.01008 (GauntletScore Sovereign, 79.55), appeared in the search but I did not open it.
- URL: https://arxiv.org/abs/2611.22027
- What it does: three LLM readers from different providers answer typed questions, combined by a **fixed Bayesian rule** (a contradiction needs 2 readers to agree). It reaches 79.51 BAcc on LLM-AggreFact vs nimble-v4-max at 79.45.
- Granularity: claim (the LLM-AggreFact unit). Aggregation: fixed. No calibration metrics.
- Read: abstract only.
- **Threat: Low.** Relevant to the leaderboard: top LLM-AggreFact systems in late 2026 (nimble-v4-max, GauntletScore, Granite Guardian 3.3 near the top per HalluGuard 2510.00880) are single-granularity claim-vs-document checkers. None of them reports multi-granularity fusion.

### 1.16 PROBE: PROcess-Based BEnchmark for Hallucination Detection
- Authors: Yu Zhang et al. (NVIDIA; co-authors include P. Molchanov and M. Mardani per Anthology people pages). Findings of ACL 2026 (2026.findings-acl.2099); also listed on the ICLR 2026 virtual site. Peer-reviewed.
- URL: https://aclanthology.org/2026.findings-acl.2099/
- What it does: splits detection into four stages (claim decomposition, evidence finding, evidence evaluation, localization) and scores each stage. It has 12k test cases and 118,628 annotated claims. Evidence finding is the main bottleneck.
- Read: abstract only.
- **Threat: Low.** It is a candidate resource for decomposition-error analysis. It treats decomposition quality as a separate, measurable step.

### 1.17 Decomposition-quality line (one entry, all abstract only)
- **DnDScore** (Wanner, Van Durme, Dredze), EMNLP 2025 main (2025.emnlp-main.1205), arXiv 2412.13175: verifies each subclaim together with its decontextualized form. *Low.*
- **DecMetrics**, arXiv 2509.04483 (2025): completeness, correctness and semantic-entropy metrics for decomposition quality, also used as RL rewards. *Low-Medium for "decomposition quality estimation"*: decomposition quality can already be scored, but not as an input to detection.
- **Decomposition Dilemmas** (Hu et al.), arXiv 2411.02400: decomposition helps weaker verifiers and hurts stronger ones, with an error taxonomy. *Low; motivates a selective gate.*
- **The Alignment Bottleneck in Decomposition-Based Claim Verification** (Akhter, Ruggeri, Bilal, Procter, Liakata), arXiv 2602.10380 (Feb 2026): decomposition helps only with fine-grained aligned evidence, and abstaining on noisy sub-claims limits error propagation. *Low; supports modeling when claim-level evidence is unreliable.*
- **A Closer Look at Claim Decomposition**, arXiv 2403.11903 (2024): decomposition itself introduces errors. *Low.*

### 1.18 Other verified context
- **FIZZ** (EMNLP 2024, arXiv 2404.11184): atomic facts with *adaptive expansion of the source-side granularity* and a min aggregation. *Low*, though "adaptive granularity" on the context side should be mentioned.
- **SemEval-2025 Task 3 Mu-SHROOM** (Vazquez et al., SemEval 2025, 2025.semeval-1.322): span-level detection in 14 languages, 43 teams. Top systems are at chance on the hardest items, and annotators disagree heavily. No multi-granularity fusion in the overview abstract. *Low.*
- **HalluciNot / HDM-2** (Paudel et al., AIMon; arXiv 2504.07069): context plus a common-knowledge check. Token, phrase and sentence outputs, with a sentence-level common-knowledge filter that adjusts the response score through a fixed rule. *Low.*
- **PARALLAX** (Hussain & Kantarcioglu, arXiv 2605.17028, May 2026): once benchmark artifacts are controlled, most detectors drop to near chance, and RAGTruth scores fall in 0.43-0.57 for all 22 methods. The ensemble claim is only from a search snippet and is unverified. *Low threat*, but it is an **evaluation risk**: we must control for these artifacts.

---

## 2. Unverified leads (seen only in snippets; not opened)
- **HA-GRM** (Qwen3-4B, response + span RAGTruth detector, response F1 78.08): title, ID and authors not found.
- **RAGTruth stacking paper** (LR/RF/HGB/XGB with a logistic meta-learner, then temperature scaling T=2.0 plus isotonic): ID not identified. 2604.02784 turned out to be EnsemHalDet (VLM), which is a different paper.
- **CHECK** (arXiv 2506.11129, medical): stacking meta-learner over detectors. Not opened.
- **Hierarchical Semantic Piece (HSP)**, Springer *Complex & Intelligent Systems* 2025 (s40747-025-01833-9): sentence- and entity-level consistency. Not opened.
- **OmniHallu** (arXiv 2609.11244, multimodal): the snippet says decomposition quality is the primary bottleneck, and a compact claim verifier cuts expert calls by 66%. Not opened.
- **Detecting and Repairing Hallucinations in RAG** (arXiv 2608.29307): claim-level repair on RAGTruth, with low kappa on response labels. Not opened.
- **GASP** (arXiv 2607.04223): sentence-level grounding sensitivity, with response AUC of about 0.73 on RAGTruth. Not opened.
- **"From Tokens to Semantics"** (arXiv 2609.02679, BNY): combines token-level and semantic signals for black-box detection. Not grounded.
- **The Semantic Illusion** (arXiv 2512.15068): conformal RAG guardrails. Embedding detectors fail on real hallucinations.
- **Conformal-RAG** (arXiv 2506.20978): conformal guarantees on sub-claims in RAG.
- **MACI** (arXiv 2602.01285): multi-LLM adaptive conformal inference with a product of claim scores.

---

## 3. Threat summary

| Paper | G | L | D | C | A | Grounded | Threat |
|---|---|---|---|---|---|---|---|
| EC-MHD (Zenodo 2026, no results) | claim to response | yes (claim level) | no | yes | no | yes | Medium |
| HALT-RAG 2509.07475 | windows | yes | no | yes (ECE) | no | yes | Medium |
| DyDecomp, ACL 2025 | claim atomicity | n/a | no | no | yes (granularity) | yes | Medium (A only) |
| RAIM 2609.39229 | single | yes | between detectors | partial | no | yes | Medium-Low |
| Atomic Calibration, ACL/AACL 2025 | claim + response | fusion | no | yes | no | **no** | Medium-Low |
| ConfFuse, AAAI 2026 | global + step | weighted | implicit | no | no | **no** | Low-Medium |
| Jev cascade 2610.20634 | claim | routing | no | gating | cascade | yes | Low-Medium |
| FRANQ 2505.21072 | claim | conditional | no | ? | no | yes | Low-Medium |
| Mycelium 2610.33608 | analysis | no | no | no | no | n/a | Low (supportive) |
| Others (1.5, 1.10, 1.12-1.18) | | | | | | | Low |

**No High-threat paper was found.** No verified work from 2023 to Dec 2026 jointly (i) fuses response-, sentence- and claim-level grounded evidence with a learned model, (ii) represents disagreement between those levels as an explicit feature or latent variable, and (iii) evaluates calibration of the fused probability. Together with the previously catalogued Enoki, RT4CHART, HallDetect and Bouchard et al., the closest prior work covers each piece separately.

## 4. Which sub-claims remain open
- **G + L (learned cross-granularity fusion, grounded):** open, but weakened. Learned stacking (HALT-RAG, RAIM), claim-level learned fusion of signals (EC-MHD), and fixed claim-to-response aggregation (RT4CHART, Bouchard) all exist. The novelty has to be framed as fusion across *granularities*, not across signals or detectors.
- **D (explicit cross-granularity disagreement modeling):** **the clearest open gap.** Only ConfFuse (math, global vs step) touches it, and only as motivation. Mycelium explicitly leaves it unexamined. RAIM's "members must err differently" result is the right theoretical hook.
- **C (calibration):** not novel on its own (HALT-RAG reports ECE, EC-MHD designs for it, atomic calibration exists). It is novel only as calibration *of the cross-granularity fused output*, measured per level and under disagreement strata.
- **A (adaptive / selective decomposition):** partially covered. DyDecomp adapts atomicity, and cascades (Jev, Decision Models) adapt verifier cost. A gate that decides *whether to decompose*, driven by cheap-level uncertainty or cross-level disagreement, appears open. It must beat a random-gating control (Jev shows random escalation matches confidence gating).
- **Evaluation risks to address:** PARALLAX artifacts (RAGTruth near chance once artifacts are controlled), weak RAGTruth response labels (kappa about 0.2-0.3 per 2608.29307, unverified), and decomposition-induced variance (Mycelium, DnDScore, DecMetrics).
