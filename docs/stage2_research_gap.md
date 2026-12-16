# Stage 2: Research Gap and Novelty Validation

**Compiled 2026-12-16.** This document applies a critical, reviewer-style test to the provisional direction:

> *Learning to integrate contextual factuality evidence across response, sentence and claim levels while explicitly modeling cross-granularity disagreement and producing calibrated hallucination probabilities.*

Evidence: [closest_work_fulltext_analysis.md](closest_work_fulltext_analysis.md), [novelty_comparison_matrix.md](novelty_comparison_matrix.md), and the notes in `notes/`.

---

## 1. Novelty validation: attempting to invalidate the idea

### 1.1 What has already been investigated (so it cannot be claimed)

| Component | Already done by | Verdict |
|---|---|---|
| Multi-level / hierarchical grounded detection | RT4CHART (claim → span → answer), Enoki ("multi-level": claim + span + entity), HallDetect (claim vs multi-scale context, INLG 2026) | **Not novel** |
| Learned aggregation of verification scores | SummaC-Conv (within one level, 2022); HALT-RAG (stacking of NLI window scores, preprint) | **Not novel** as a technique |
| Learned fusion **with calibration** (ECE) | Chauhan, Gyanchandani & Bouchard (AACL 2026 Findings): LR/RF/GBT ensembles, ECE ≤ 0.06, closed-book; HALT-RAG: Platt/isotonic, grounded, single level | **Not novel** as a technique |
| Systematic comparison of sentence vs claim scoring | Bouchard et al. (TMLR 2026), closed-book | **Not novel** for the closed-book setting |
| Decomposition affects verdicts | Wanner et al. (*SEM 2024), DnDScore (EMNLP 2025; 16–19% label flips), DecMetrics, Hu et al. | **Known.** Usable as motivation. |
| Adaptive decomposition granularity | DyDecomp (ACL 2025, RL policy); FENICE evidence-side fallback | **Not novel** in general |
| Cost-aware cascades of verifiers | Jev cascade, Decision-models-as-judges (preprints) | **Not novel** |
| Claim vs response calibration (own confidence) | Atomic Calibration (ACL KnowFM / AACL 2025), not grounded | **Not novel** in that setting |

**Consequence.** The original Stage 1 framing, "a multi-level framework with learned aggregation and calibration", would be **rejected by a well-read reviewer as incremental**. Every ingredient exists.

### 1.2 What remains unresolved (verified against full texts where available)

1. **No paper models disagreement between response-, sentence- and claim-level grounded verdicts as a signal.** The closest analogues resolve such conflicts without using them as information:
   - RT4CHART's local→global override;
   - Enoki's within-fact refinement;
   - ConfFuse's global/local conflict, in math reasoning and not grounded.

   The Mycelium meta-study explicitly leaves this unexamined.
2. **No paper learns a fusion *across granularities* in the grounded setting.** Learned fusion exists across *signals* (EC-MHD, which has no experiments), across *detectors* (RAIM), across *uncertainty scores* (Chauhan et al., closed-book, claim features only) and across *windows* (HALT-RAG).
3. **None of the three grounded 2026 competitors reports calibration.** HallDetect does not report AUROC either.
4. **There is conflicting evidence about which granularity is best, and no account of *when* each level is right:**
   - MiniCheck: decomposition gives no gain for a strong verifier.
   - Enoki Table 9: sentence-level NLI beats claim-based detection on ANAH.
   - Bouchard: claims beat sentences (closed-book).
   - Hu et al.: decomposition helps weak verifiers and hurts strong ones.

   This conflict is the scientific opening.

### 1.3 Why existing methods fail (mechanistic argument; to be tested, not assumed)

Fixed aggregation rules, such as AND, veto, geometric mean, mean or precedence, implicitly assume three things:
- **(i)** the finest level is the most reliable;
- **(ii)** claim verdicts are conditionally independent;
- **(iii)** decomposition is faithful and complete.

Prior work documents violations of each:
- **(iii)** is violated by DnDScore's label flips, Wanner's decomposer sensitivity and Molecular Facts' context loss.
- **(i)** is violated by MiniCheck Table 5 and Enoki Table 9.
- **(ii)** is a known approximation.

When these assumptions fail, a fixed rule has no mechanism to fall back on a coarser level. Because verifiers produce saturated scores (AlignScore §3.2, MiniCheck §4.1), the resulting probabilities are also poorly calibrated.

### 1.4 Methodological improvement that targets these failures

A **reliability-aware fusion**. It learns, from data with human response labels, how much to trust each granularity **conditional on the pattern of agreement between levels** and on cheap **decomposition-quality signals**:
- claim faithfulness: NLI(sentence ⊨ claim);
- claim coverage: NLI(claims ⊨ sentence).

The output is then calibrated on a held-out split. The novelty lies in the *conditioning on disagreement and decomposition quality*. It is not a new network architecture.

### 1.5 Can the improvement be isolated experimentally?

**Yes.** All methods consume *the same cached score tensors* from the same frozen verifier, decomposer, segmenter and evidence selector. The comparisons are:
- learned vs fixed rules, including re-implementations of the RT4CHART, HallDetect and Enoki aggregation rules on our scores;
- with vs without disagreement features, against a **random-feature control** that matches the feature count;
- learning curves;
- two verifier backbones;
- calibrated vs uncalibrated.

Details are in [research_questions_hypotheses.md](research_questions_hypotheses.md) and [research_risks_and_mitigation.md](research_risks_and_mitigation.md).

### 1.6 Is the contribution substantial enough?

- **Honest assessment:** the *model* contribution alone is modest, since it is a learned, calibrated head over engineered multi-level features. On its own it risks being judged incremental.
- **What makes it substantial** is the combination of:
  - (a) a precise, testable question: *when and why do granularities disagree, and does modelling that improve grounded detection and calibration?*;
  - (b) a controlled study that isolates the fusion from backbone strength;
  - (c) a **disagreement taxonomy and a human-annotated diagnostic subset** linking disagreement to failure causes;
  - (d) results that are informative even if negative.
- **Probable venue level, not guaranteed:** an ACL/EMNLP Findings or main-track paper is plausible if H1–H4 hold with robust effects and the analysis is thorough. A workshop or analysis-track paper is plausible if the results are mixed. **No publication outcome is guaranteed.**

---

## 2. Cross-granularity disagreement taxonomy

**Notation:**
- For a sentence $s_i$: **S+ / S−** means the sentence-level verifier says supported / not supported.
- **C+ / C−** means all claims supported / at least one claim not supported.
- **R+ / R−** means the response-level verdict.
- $\mathcal D^+$ is S+ with C−; $\mathcal D^-$ is S− with C+ ([formal_problem_definition.md](formal_problem_definition.md) §4).

**Disagreement does not automatically mean a decomposition error.** Categories T1, T7, T9 and T13 are *genuine* hallucination phenomena; T2–T5 are *decomposition* failures; T6, T8, T10 and T11 are *verifier or evidence* failures; T12 is *label noise*. The **same direction** of disagreement ($\mathcal D^+$) can come from opposite causes (T1 vs T3). That ambiguity is the reason cause-discriminating features are needed.

*All examples are invented illustrations for exposition, not dataset items.*

| ID | Category (cause) | Definition | Illustrative example | Expected signature | Candidate detection mechanism | Validation strategy |
|---|---|---|---|---|---|---|
| T1 | **Genuine partial hallucination** | A sentence mixes correct and incorrect content | Ctx: "The plant in Ohio employs 400 people." Resp: "The plant in **Texas** employs 400 people." | $\mathcal D^+$ is likely: sentence-level NLI can be swayed by overlap; the claim "the plant is in Texas" is X | High-confidence claim X **and** high claim faithfulness (sentence ⊨ claim) | Annotated subset: claim gold X with a faithful decomposition; RAGTruth "Subtle Conflict" spans |
| T2 | **Decomposition omission** (D1) | The erroneous content is not in any claim | Resp: "Founded in 1998 in **Austin**, the firm..."; the claims omit the location | $\mathcal D^-$: S− (error visible), C+ (error dropped) | Low **coverage**: NLI(∧claims ⊨ sentence) | Human D1 labels; association of coverage with $\mathcal D^-$ |
| T3 | **Decomposer-introduced content** (D2) | A claim is not entailed by its sentence | The decomposer adds "the firm is a tech company" | $\mathcal D^+$ (spurious): the added claim is N | Low **faithfulness**: NLI(sentence ⊨ claim) | Human D2 labels |
| T4 | **Missing context / coreference failure** (D3) | A claim has an unresolved or incorrectly resolved referent | "**He** resigned in 2019" | $\mathcal D^+$ with N (not X) | Unresolved-pronoun heuristic; claim N while sentence E | Human D3 labels; compare with a decontextualized variant (DnDScore-style) |
| T5 | **Scope or modality loss** (D4) | Negation, hedge, conditional or temporal scope dropped | "The drug **may** reduce risk" → "The drug reduces risk" | $\mathcal D^+$ (claim N/X while sentence E) | Negation/modal token mismatch between claim and parent | Human D4 labels |
| T6 | **Evidence selection / multi-hop failure** | Claim-level evidence selection misses evidence spread across chunks, which the sentence-level check sees | The support needs context sentences 2 and 9 together | $\mathcal D^+$ (claim N) or $\mathcal D^-$, depending on the selector | Divergence between max-chunk and full-context scores; flag when the evidence spans several chunks | Annotators' evidence locations compared with the selected chunks |
| T7 | **Internal contradiction in the response** | Sentences contradict each other; each may look plausible alone | S1: "Revenue rose." S3: "Revenue fell." Ctx supports S1 | R vs S disagreement; one sentence X | Optional pairwise sentence–sentence NLI inside the response | Annotation flag; frequency on the subset (may be rare) |
| T8 | **Verifier error** at one level | The NLI model is wrong (numbers, dates, lists, negation) | "3.2 million" vs "3.2 billion" judged entailed | Either direction, without a pattern | Cross-verifier disagreement (V1 vs V2); entropy | Cases where gold contradicts the verifier despite a faithful decomposition |
| T9 | **Surface similarity misleading** | High lexical/embedding overlap hides a swapped entity or number | Same sentence with one date changed | R+ and S+ from similarity-driven judgement; claim X | Contrast an embedding-similarity feature with the claim contradiction probability | Stratify by TF-IDF similarity (the PARALLAX-style artefact baseline) |
| T10 | **Long-context truncation** | The response-level (or sentence-level) input exceeds the verifier window | Context of 2,000 tokens vs a 512-token encoder | R− (spurious N) while S+ and C+ | Context length relative to the window; position of the gold evidence | Stratify by context length; evidence offset beyond the window |
| T11 | **Overconfident / saturated verifier** | Scores cluster at 0/1, so the magnitude of disagreement is meaningless | AlignScore and MiniCheck report clustered scores | Large \|Δ\| with extreme probabilities | Calibrate each level *before* computing Δ; entropy features | Per-level reliability diagrams; Δ computed before and after calibration |
| T12 | **Gold label noise** | The dataset misses a hallucination (or over-labels one) | RAGTruth under-labelling (RT4CHART: 1.68× more cases) | The model's disagreement points to a real error that the gold label calls clean | n/a (an evaluation issue) | Re-check response labels on the annotated subset; RAGTruth++ comparison |
| T13 | **Compositional / relational error** (D6) | Each atomic claim is true, but their combination is false (comparatives, ordering, causation) | "A, the larger of the two, ..." where each fact holds but the comparison is wrong | $\mathcal D^-$: S− while C+ | Low coverage; relational-cue detector | Human D6 labels |

### 2.1 Does disagreement contain information beyond the scores?

- Formally, $\Delta$ is a function of the scores, so in the limit of infinite data and capacity it adds nothing (formal definition §4).
- **Operationally**, it can help in three ways:
  - (a) as an **inductive bias** for low-capacity, data-limited fusion;
  - (b) through **cause-discriminating companions**, namely faithfulness and coverage NLI. These are *new information*, not functions of the existing scores, and they separate T1 from T3, and T2 from verifier errors;
  - (c) as **interpretable diagnostics**.
- H2 tests (a) with learning curves and a random-feature control, and (b)/(c) on the annotated subset. **If $\Delta$ helps only through (c), we will report disagreement as diagnostic, not predictive.**

---

## 3. Alternative research directions

Ratings: H = high, M = medium, L = low. For "overlap risk" and "complexity", L is better.

| # | Direction | Methodological novelty | Scientific significance | Testability | Dataset availability | Compute feasibility (4 GB) | Implementation complexity | Publication potential* | Overlap risk |
|---|---|---|---|---|---|---|---|---|---|
| **A** | **Disagreement-aware, calibrated cross-granularity fusion** (controlled study, grounded): H1–H4, H5 secondary | M–H (disagreement + decomposition-quality conditioning is open) | H (explains conflicting granularity findings) | H (isolatable ablations) | M (response/sentence: yes; claim: needs about 300-response annotation) | H (frozen encoders; cached features; tiny head) | M | M–H | M (RT4CHART, Enoki, HallDetect, Chauhan nearby) |
| **B** | **Diagnostic / resource study**: disagreement taxonomy plus a human-annotated RAGTruth claim/decomposition-error subset plus a systematic evaluation of single-level and fixed-rule detectors (no new model) | M (resource plus analysis) | M–H | H | Same annotation as A | H | L–M | M (analysis or resource track) | L–M (Mycelium and PROBE are adjacent but different) |
| **C** | **Selective decompose-or-not gate** (cost-aware), grounded | L–M (DyDecomp, cascades exist) | M | H (vs a random gate) | H (no claim gold needed for the response metric) | H | M | L–M | M–H; the random-gate risk (Jev) |
| **D** | **Calibration of grounded detectors under task/generator shift** (benchmark study) | L–M | M | H | H | H | L | L–M | M (HALT-RAG, Chauhan, Decision Models) |
| **E** | **Artefact-robust evaluation of grounded detectors** | L | M | H | H | H | L | L | **H** (PARALLAX) |

\*Publication potential is an informed judgement, not a guarantee.

### 3.1 Ranking and reasoning

1. **A (primary).** It is the only direction that addresses a verified open gap (disagreement as a signal, fusion *across granularities*, calibrated in the grounded setting) *and* explains the conflicting single-level findings. Its main risk, overlap with RT4CHART, Enoki, HallDetect and Chauhan, is managed by positioning: they use fixed rules, single-level learned fusion or closed-book settings.
2. **B (fallback).** It needs the same annotation and features as A, so **B is a strict subset of A's work**. If H1/H3 fail (fusion does not help), the taxonomy, the annotated set and the diagnostic analysis still form a publishable contribution. This makes A low-regret.
3. **C** becomes H5 inside A (secondary). On its own it is too close to DyDecomp and the cascade work.
4. **D** is folded into H4's shift analysis.
5. **E** is dropped as a contribution (PARALLAX covers it) and kept as an **evaluation control**.

**Recommendation:** A as primary, B as fallback. See [stage2_final_recommendation.md](stage2_final_recommendation.md).
