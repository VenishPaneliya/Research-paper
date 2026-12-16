# Novelty Comparison Matrix

**Stage 2 deliverable, 2026-12-16.** Evidence sources: [closest_work_fulltext_analysis.md](closest_work_fulltext_analysis.md) and the notes in `notes/`.

**Legend**
- **✓**: present, verified in the full text.
- **(✓)**: present, but abstract-only evidence.
- **↑**: the level appears only as an *aggregate* of finer scores; it is not directly verified.
- **~**: partial or analogous capability (explained in the notes column).
- **✗**: verified absent (full text read).
- **?**: unknown (could not be determined from the evidence read).

**Ctx** = uses supplied supporting context.

**Status:** PR = peer-reviewed; PR\* = according to the arXiv comment or journal-ref; Pre = preprint; NR = not peer-reviewed by any evident process.

## 1. Main matrix

| Paper (year, status) | R | S | C | Ctx | Hier. integration | Learned agg. | Cross-gran. disagreement | Decomp.-error aware | Calibration | Adaptive comp. | Main limitation | Overlap with us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SummaC-Conv (2022, PR) | ↑ | ✓ | ✗ | ✓ | S→R mean | ✓ *within one level* (histogram conv) | ✗ | ✗ | ✗ (threshold tuned) | ✗ | One level; names cross-granularity fusion as future work | Low-Med: learned aggregation at one level |
| AlignScore (2023, PR) | ↑ | ✓ | ✗ | ✓ | max over chunks, mean over sentences | ✗ | ✗ | ✗ | ✗ (scores cluster near 0/1) | ✗ | Fixed heuristic aggregation | Low: candidate frozen verifier |
| MiniCheck (2024, PR) | ✗ | ✓ | ~ (decomposition variant) | ✓ | AND over facts | ✗ | ✗ | ✗ | ✗ (fixed 0.5) | ✗ | Decomposition no gain, 2–4× cost | Low: candidate frozen verifier; counter-evidence |
| FENICE (2024, PR) | ↑ | ✗ | ✓ | ✓ | claim→summary mean; multi-scale *evidence* | ✗ | ✗ | ✗ | ✗ | ~ (evidence fallback below 0.8) | Summarization only | Low-Med: multi-scale evidence, adaptive fallback |
| Wanner et al. (2024, PR) | ↑ | ✗ | ✓ | ✗ (KB) | mean | ✗ | ✗ | ✓ (DecompScore) | ✗ | ✗ | Analysis only | Low: decomposition-error motivation |
| DnDScore (2025, PR) | ↑ | ✗ | ✓ | ✗ (KB) | mean | ✗ | ~ (subclaim vs decontextualized form) | ✓ | ✗ | ✗ | 16–19% label flips | Low-Med: decomposition sensitivity |
| Molecular Facts (2024, PR) | ✗ | ✗ | ✓ | ✗ (KB) | n/a | ✗ | ✗ | ~ (decontextualization only) | ✗ | ~ (disambiguate when flagged) | Small human check | Low |
| CCP, Fadeeva (2024, PR) | ✗ | ✗ | ✓ | ✗ (white-box) | product | ✗ | ✗ | ✗ | ✗ (stated limitation) | ✗ | Uncalibrated; white-box | Low |
| Bouchard et al. (2026, PR\* TMLR) | ↑ | ✓ | ✓ | ✗ (sampling) | mean/min/geo/rank | ✗ | ✗ (compared, not combined) | ✗ | ✓ *measured only* | ✗ | Closed-book; fixed rules | **Med**: closest systematic granularity study |
| Chauhan et al. (2026, PR\* AACL-F) | ✓ (short-form) | ✗ | ✓ (features) | ✗ | n/a | ✓ (LR/RF/GBT) | ✗ | ✗ | ✓ (ECE ≤ 0.06) | ✗ | Closed-book; claim features only | **Med-High** for "learned + calibrated" |
| FactSelfCheck (2026, PR\* EACL-F) | ↑ | ↑ | ✓ | ✗ (sampling) | fact→sentence mean/max | ✗ | ✗ | ✗ | ✗ | ✗ | Needs samples | Low-Med |
| RT4CHART (2026, Pre) | ↑ | ~ (span mapping only) | ✓ | ✓ | claim→answer precedence rules | ✗ | ~ (local/global override) | ✗ | ✗ (labels only) | ✗ | LLM-only; re-annotated benchmarks | **Med-High**: hierarchical, grounded |
| Enoki (2026, Pre) | ↑ | ? (rule unspecified) | ✓ | ✓ | fact→span projection | ✗ (only extractor trained) | ~ (within-fact refinement) | ✗ | ✗ (stated limitation) | ✗ (cheap extractors instead) | No sentence/response signals | **Med-High**: "multi-level" name |
| HallDetect (2026, PR INLG) | ↑ | ✗ | ✓ | ✓ | geo-mean + veto | ✗ | ✗ | ✗ | ✗ (no AUROC) | ✗ | Fixed rule; weak evaluation reporting | **Med-High**: encoder-NLI, claim, grounded |
| HALT-RAG (2025, Pre) | ✓ (windows) | ✗ | ✗ | ✓ | window pooling | ✓ (stacking) | ✗ | ✗ | ✓ (Platt/isotonic, ECE) | ✗ | HaluEval only | **Med**: learned + calibrated, grounded, single level |
| EC-MHD (2026, NR) | ↑ | ✗ | ✓ | ✓ | claim→response fixed mix | ✓ (across signals) | ✗ | ✗ | ✓ (design) | ✗ | **No experiments** | Med: conceptual overlap |
| RAIM (2026, Pre) | single | — | — | ✓ | — | (✓) stacking | ~ (between detectors) | ✗ | ? | ✗ | Abstract only | Med-Low: error-diversity framing |
| DyDecomp (2025, PR) | ✗ | ✗ | ✓ | ✓ | — | (✓) RL decomposition policy | ✗ | (✓) | ✗ | (✓) atomicity | Abstract only | Med for adaptive comp. |
| Atomic Calibration (2025, PR) | (✓) | ✗ | (✓) | ✗ | confidence fusion | (✓) | ✗ | ✗ | (✓) | ✗ | Not grounded | Med-Low |
| ConfFuse (2026, PR AAAI) | (✓) | ✗ | (✓) steps | ✗ | weighted global+local | ? | ~ (motivation) | ✗ | ✗ | ✗ | Math only; snippet evidence | Low-Med: analogous idea |
| Jev cascade (2026, Pre) | ✗ | ✗ | (✓) | ✓ | — | ✗ | ✗ | ✗ | ~ (gating) | (✓) verifier cascade | Random gating as good | Low-Med for adaptive comp. |
| **Proposed (unvalidated)** | ✓ | ✓ | ✓ | ✓ | learned R+S+C | **proposed** | **proposed (core)** | **proposed (diagnostic)** | **proposed** (fused output, per stratum) | **proposed (secondary)** | — | — |

## 2. Reading the matrix

- **No row other than the proposed one combines** direct verification at all three levels, grounded context, learned cross-level fusion and explicit disagreement modelling. This conclusion covers the papers we found and read. It is *not* a claim of absolute novelty.
- **Already covered by others, so these will not be claimed as novel:**
  - Multi-level / hierarchical grounded verification (RT4CHART, Enoki, HallDetect).
  - Learned fusion with calibration (Chauhan et al.; HALT-RAG).
  - Learned aggregation within one level (SummaC-Conv).
  - Awareness of decomposition errors (Wanner et al., DnDScore).
  - Adaptive decomposition granularity (DyDecomp).
- **Still open, given the evidence:**
  1. Explicit modelling of **disagreement between response-, sentence- and claim-level grounded verdicts**, and a test of whether it carries predictive information beyond the scores.
  2. **Learned fusion across granularities**, as opposed to across signal types or detectors, in the grounded setting, compared with the fixed rules the competitors use, under identical frozen verifiers.
  3. **Calibration of the fused output, stratified by agreement vs disagreement**, in the grounded setting. None of RT4CHART, Enoki or HallDetect reports calibration.
  4. A selective **decompose-or-not** gate driven by cheap-level uncertainty or disagreement, which must beat a random gate (secondary).
- **Everything in the "Proposed" row is a hypothesis.** None of it has been implemented or tested.
