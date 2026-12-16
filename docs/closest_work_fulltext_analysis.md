# Closest Work: Full-Text Methodological Analysis

**Stage 2 deliverable, 2026-12-16.** This document condenses the full-text audits. The complete per-paper records, with section, table and equation references, are in:
- [notes/stage2_fulltext_closest_2026.md](notes/stage2_fulltext_closest_2026.md): RT4CHART, Enoki, HallDetect, Bouchard et al., FactSelfCheck, and the related UQLM papers
- [notes/stage2_fulltext_established.md](notes/stage2_fulltext_established.md): SummaC, AlignScore, MiniCheck, Molecular Facts, Wanner et al., DnDScore, CCP (Fadeeva et al.), FENICE
- [notes/stage2_new_related_work.md](notes/stage2_new_related_work.md): papers found in the Stage 2 novelty search

**Access legend.**
- **FT**: full text read (arXiv HTML or PDF; section references follow the arXiv version, which was not compared with the camera-ready).
- **FT-partial**: the relevant sections were read or searched.
- **Abs**: abstract only. Methodological conclusions from these are **unverified**.

**Corrections to the Stage 1 records**, found in Stage 2:
- HallDetect is now **peer-reviewed** at INLG 2026 (ACL Anthology 2026.inlg-long.26).
- DnDScore (Wanner, Van Durme, Dredze) is **EMNLP 2025 main** (2025.emnlp-main.1205; verified on the Anthology page). It is not a preprint.
- Bouchard et al. is **closed-book**: its evidence is sampled responses, not supplied context. Stage 1 did not make this explicit.

---

## A. Closest context-grounded competitors (2026)

### A1. RT4CHART: Retromorphic Testing with Hierarchical Verification for Hallucination Detection in RAG (FT)
1. **Bibliographic:** Yu, Zhang, Lin, Briand, Muñoz. arXiv 2603.27752 v2 (Jul 2026). **Preprint.** It cites an "ASE 2026" toolkit, but no acceptance was found.
2. **Architecture:** every step is a GPT-4o-mini prompt. The answer is decomposed into claims. Each claim is verified locally against context chunks, then globally against the full context, with the local label passed as a hint that can be overridden.
3. **Input/output:** (context, question, answer) in; per-claim labels {entailed, contradicted, baseless}, mapped back to answer spans with context evidence, out.
4. **Granularity:** claims are verified. Sentences are used only to map claims back to spans. Answer-level verdict.
5. **Aggregation:** fixed precedence rules. Chunks combine as Con > Ent > Nic; claims combine to the answer as Con > Nic > Ent, so any non-entailed claim flags the answer (§3.4, §3.6).
6. **Training:** none (prompting only).
7. **Uncertainty and calibration:** none. Outputs are labels, without scores, ECE or Brier.
8. **Evaluation:** RAGTruth++ (408) and RAGTruth-Enhance (2,675, re-annotated by the authors). Answer-level P/R/F1 (F1 0.776 on RAGTruth++) and span F1 (47.5%).
9. **Stated limitations:** cost and latency of LLM calls; dependence on the LLM.
10. **Overlap:** hierarchical claim-to-answer verification in the grounded setting. **No** learned aggregation, cross-level disagreement, calibration or adaptive decomposition. The local-vs-global re-check is the closest analogue to disagreement, but it is resolved by overriding, not modelled.

### A2. Enoki: Efficient Multi-Level Hallucination Detection (FT)
1. Rykov et al. arXiv 2609.00581 v2 (Sep 2026). **Preprint.**
2. **Architecture:** an Open Information Extraction extractor (LLM-, encoder- or rule-based) produces text-anchored subject-predicate-object facts. Each fact is verified by NLI against context chunks.
3. **Input/output:** (context, response) in; fact labels, span and entity localization, and a response decision out.
4. **Granularity:** fact (claim), span and entity. There is **no** separate sentence- or response-level verification signal.
5. **Aggregation:** max entailment over chunks, with a fixed threshold of 0.5. Hallucination probability is P(neutral) + P(contradiction). The paper gives no explicit formula from facts to sentence (unverified).
6. **Training:** only the fact extractor is trained, with a Hungarian-matching loss. The verifier is off the shelf.
7. **Calibration:** none; thresholds are tuned. The authors list verifier calibration as a limitation.
8. **Evaluation:** EnokiQA (automatically labelled), plus other benchmarks including ANAH.
9. **Limitations:** verifier calibration; dependence on extraction.
10. **Overlap:** the "multi-level" naming and claim-and-span localization. **Partial** disagreement modelling: coarse vs refined facts *within* one fact, not sentence vs claim. Its **Table 9 shows a plain sentence-level NLI baseline beating every Enoki variant on ANAH**, which is direct motivation that the levels are complementary.

### A3. HallDetect: Decomposed Entailment for Factuality Checking and Hallucination Detection (FT)
1. Oukelmoun, Semmar, De Chalendar. arXiv 2608.05823. **Peer-reviewed: INLG 2026.**
2. **Architecture:** atomic claims, each checked by a compact encoder NLI model against a multi-scale library of 31 context chunks at 5 scales.
3. **Input/output:** (source, response) in; a binary response flag plus a claim-to-span audit trail out.
4. **Granularity:** claim checked against multi-scale context, then response.
5. **Aggregation:** claim score $= \max P(\mathsf E) - \max P(\mathsf X)$ over chunks. Response score FED $= 1 - \text{geomean}(\text{claim scores})$, forced to 1 if any claim score is ≤ 0. Fixed.
6. **Training:** none for the aggregation.
7. **Calibration:** none. Fixed 0.5 threshold; **no AUROC, ECE or Brier** reported.
8. **Evaluation:** 4 benchmarks with consumer-hardware (4-bit) backbones.
9. **Limitations:** "Claim Grouping" is listed as future work.
10. **Overlap:** an encoder-NLI, claim-level, multi-scale-evidence design, close to our verifier layer. **No** learned fusion, sentence/response signals, disagreement modelling or calibration.

## B. Closed-book fine-grained uncertainty (closest on aggregation and calibration)

### B1. Bouchard, Chauhan, Bajaj, Skarbrevik, Fine-Grained UQ for Long-Form LM Outputs (FT)
1. arXiv 2602.17431 v2. **TMLR 2026** (journal-ref).
2. **Architecture:** a taxonomy of decomposition (sentences vs claims) × unit scorer (NLI, matched-unit, QA, graph) × aggregation. Evidence is **sampled responses** from the same LLM, so the setting is closed-book.
3. **Input/output:** prompt and sampled responses in; unit-level and response-level confidence out.
4. **Granularity:** sentence **or** claim (compared, never combined), then response.
5. **Aggregation:** mean, min, geometric mean, rank-weighted. **Not learned.** Mean beats min.
6. **Training:** none.
7. **Calibration:** ECE and Brier **measured** (Tables 15–18); most claim-level scorers rarely reach ECE < 0.1. **No recalibration.**
8. **Evaluation:** FactScore-Bio and FactScore-STEM-Geo, five LLMs, AUROC/AUPRC/ECE/Brier.
9. **Limitations:** one NLI model, one decomposer, two granularities, closed-book only.
10. **Overlap:** a systematic sentence-vs-claim comparison. Our study would extend it to the grounded setting, a third level, learned fusion and disagreement.

### B2. Chauhan, Gyanchandani, Bouchard, *When Do Supervised UQ Ensembles Improve LLM Hallucination Detection? A Robustness Study* (FT-partial)
1. arXiv 2608.24492. **AACL 2026 Findings** (per arXiv comment; Anthology page not opened).
2. **Architecture:** supervised ensembles (ℓ2 logistic regression, random forest, gradient-boosted trees, constrained weighted average) over a vector of K uncertainty scores.
3. **Granularity:** short-form at response level. Long-form uses **claim-level feature vectors only** (§3.1).
4. **Calibration:** **ECE reported.** The best ensemble has the lowest ECE in 29 of 32 settings, never above 0.06 (§4.2, Tables 12–15).
5. **Grounding:** **none** (closed-book).
6. **Overlap:** **this is the strongest precedent for "learned fusion + calibration".** It removes those two components as stand-alone novelty claims. It does **not** use context-grounded evidence, sentence- or response-level features fused with claim features, or disagreement features.
- Related: Bouchard & Chauhan, arXiv 2504.19254 (TMLR 2025). A tunable weighted ensemble with weights learned by Optuna, at response level and short-form; no ECE found (FT-partial).

### B3. FactSelfCheck (FT-partial)
Sawczyn et al. arXiv 2503.17229. **Findings of EACL 2026.** Closed-book sampling. Fact scores are combined into a sentence score by a fixed mean or max (Eq. 11). No calibration and no disagreement modelling.

## C. Established single-level checkers (FT, all eight)

| Paper | Venue (verified) | Aggregation (exact) | Learned? | Calibration | Notes relevant to us |
|---|---|---|---|---|---|
| **SummaC-Conv** (Laban et al.) | TACL 10:163–177 (2022) | For each summary sentence, a 50-bin histogram of NLI entailment scores over document sentences, passed through a learned 1-D convolution (about 50 weights); sentence scores are then **averaged** | **Yes, within one level** | Threshold tuned on validation; no ECE | Trained with cross-entropy on 10K synthetic FactCC pairs with NLI frozen (§3.3). Table 5 tests granularity pairs but never combines them. **§6 names "combining multiple granularity levels" as future work.** |
| **AlignScore** (Zha et al.) | ACL 2023 | Max over about 350-token context chunks, mean over claim sentences (Eq. 3) | No | Threshold tuned; no ECE; scores cluster near 0 and 1 (§3.2) | RoBERTa with 3 heads; joint cross-entropy/MSE over 4.7M examples. A strong frozen verifier candidate. |
| **MiniCheck** (Tang et al.) | EMNLP 2024 | Max over chunks; decomposition variant = AND over atomic facts | No | Fixed 0.5 (tuned results in Table 7); scores cluster near 0 and 1 (§4.1) | **Decomposition gave no consistent gain** (FT5 −1.4) at 2–4× the cost (Table 5); decontextualization did not help either. A key counter-argument to the value of claim-level verification. |
| **FENICE** (Scirè et al.) | Findings ACL 2024 | Claim score = best (E − X) over source sentences; **if < 0.8, falls back to 5-sentence windows and the whole document** (Eq. 5–7); summary = mean over claims (Eq. 8) | No | Threshold tuned | Multi-granularity on the **evidence side only**. Ablation: sentences → claims +2.9 BAcc; multi-granular source +10.1. Its fallback is a form of **adaptive computation** (evidence side). |
| **Molecular Facts** (Gunjal & Durrett) | Findings EMNLP 2024 | n/a (definition paper) | n/a | n/a | Simple decontextualization 76.2% vs molecular 74.7% overall accuracy. Its minimality argument rests on a 25-claim human check. Disambiguation is applied only when ambiguity is flagged (partial adaptivity). Explicitly sets decomposition errors aside. |
| **Wanner et al.** | *SEM 2024 | FActScore (mean); DecompScore = mean number of supported subclaims | No | n/a | The decomposition method changes FActScore (their prompt scores 42.3 vs 20–32). Recommends filtering subclaims the sentence does not support. **Decomposition-error awareness.** |
| **DnDScore** (Wanner, Van Durme, Dredze) | **EMNLP 2025 main** | FActScore-style percentage; the verifier sees the subclaim plus its decontextualized form | No | n/a | **16–19% of subclaim labels flip**, mostly false → true. Evidence that decomposition and decontextualization choices change verdicts. |
| **CCP** (Fadeeva et al.) | Findings ACL 2024 | Claim score = 1 − ∏ word-level CCP (Eq. 7); product beat the alternatives | No | **Limitation 5: calibration not considered; "could be post-calibrated"** | White-box and closed-book (needs token probabilities); not context-grounded. |

## D. Stage 2 additions with Medium threat (details in the new-related-work notes)

- **HALT-RAG** (arXiv 2509.07475, **preprint**, FT): two frozen NLI models over 320-token windows, max/mean pooling plus lexical features, then a logistic regression or SVM stacker, then Platt or isotonic calibration (ECE 0.005–0.013). Tested on HaluEval only. **Learned stacking plus calibration of grounded NLI scores already exists**, but without sentences, claims or disagreement.
- **EC-MHD** (Zenodo 2026, peer review not evident, FT): five signals per claim, each calibrated, fused by a logistic layer; fixed mean/max mix to the response. **No experiments reported.** It fuses across signal types, not across levels.
- **DyDecomp** (ACL 2025, Abs): an RL policy that adapts claim atomicity to the verifier. Adaptive decomposition is not new in general.
- **RAIM** (preprint, Abs): a stacker over cheap LLM judges, with the finding that aggregation helps only when members err on different items. A theoretical hook for our disagreement argument.
- **Atomic Calibration** (ACL KnowFM / AACL 2025, Abs): claim-level vs response-level calibration of the model's *own* confidence; not grounded.
- **ConfFuse** (AAAI 2026, Abs from snippet): fuses a global and a local (step) score in math reasoning, motivated by conflicts between levels. The closest analogue to disagreement, in a different task.

---

## E. Synthesis: what the full texts establish

1. **Every grounded multi-unit detector found uses fixed aggregation:** precedence rules (RT4CHART), threshold-max (Enoki), geometric mean with veto (HallDetect), mean (AlignScore, FENICE), AND (MiniCheck-decomposition). The only learned aggregator among the established checkers, SummaC-Conv, operates **within one level**, and its authors name cross-granularity combination as future work.
2. **Learned fusion plus calibration exists**, but only (a) closed-book over uncertainty scores (Chauhan et al., AACL 2026 Findings), or (b) grounded at a single level over token windows (HALT-RAG, preprint). **Neither fuses response, sentence and claim evidence, and neither models disagreement between levels.**
3. **No paper explicitly models cross-granularity disagreement as a predictive signal.** The nearest analogues are RT4CHART's local-vs-global override, Enoki's within-fact refinement, and ConfFuse's global/local conflict in math reasoning.
4. **There is real counter-evidence that must be confronted, not hidden:**
   - MiniCheck: decomposition did not help a strong verifier.
   - Hu et al. (arXiv 2411.02400, Abs): decomposition helps weak verifiers and hurts strong ones.
   - Enoki Table 9: sentence-level NLI beats claim-based detection on ANAH.
   - Bouchard et al.: claims beat sentences (closed-book).

   These conflicting single-level findings are the **empirical motivation**. If no level dominates, the question becomes *when* each level is right, which is exactly what disagreement-aware fusion is designed to test.
5. **None of the three grounded 2026 competitors reports calibration.** HallDetect does not report AUROC either.
