# Calibration Strategy

**Stage 3 deliverable.** Methodology references are verified in [notes/stage3_methods_references.md](notes/stage3_methods_references.md).

## 1. Goal and definitions

- **Target:** a predicted probability $\hat\eta$ of hallucination that satisfies $\Pr(Y=1\mid\hat\eta=p)=p$ at the response level, and also at the sentence level for the SET model.
- **Calibration is not discrimination.** A calibrator can improve reliability without changing the ranking of responses. Monotone calibrators, which include temperature scaling, Platt scaling and isotonic regression, leave AUROC unchanged except for ties: isotonic regression creates ties and can lower AUROC slightly. Even so, AUROC is still checked for non-inferiority, because ties and the choice of calibrator can change it slightly.

## 2. Where calibration happens (two stages, separate data)

| Stage | What | Fitted on | Why |
|---|---|---|---|
| **S1. Per-level score normalization** | Temperature $T_\ell$ for each verifier level (response, sentence, claim), applied *before* disagreement features are computed | **Fit split** | Makes levels comparable and reduces saturation (risk T11). This is part of feature construction. |
| **S2. Post-hoc output calibration** | A calibrator applied to the fused output | **Cal split only** | Produces calibrated final probabilities. It never touches the fit or test splits. |

The manually annotated test subset is **never** used in S1 or S2.

## 3. Calibrators compared (S2)

| Calibrator | Parameters | Applied to | Reference |
|---|---|---|---|
| None | 0 | All | — |
| Temperature scaling | 1 | Logit-output models (MLP-s, SET, LR logits) | Guo et al., ICML 2017 |
| Platt scaling | 2 | All, including fixed-rule scores | Platt, in *Advances in Large-Margin Classifiers* (MIT Press, 2000) |
| Isotonic regression | Non-parametric | All | Zadrozny & Elkan, KDD 2002 |

**Selection rule:** the calibrator for each detector is chosen by **dev log-loss** (NLL). Choosing on the cal split itself would overfit it, and the test split is never used for choices. Fixed-rule baselines and single-level baselines get **the same calibrator options**, so the proposed model is never compared against uncalibrated strawmen.

**Cal-split size check.** 15% of the 2,515 train sources is about 377 sources, or about 2.26k responses. This is above the size at which isotonic regression is usually considered stable. If dev shows isotonic overfitting, with dev NLL worse than Platt, Platt or temperature is used instead. This is decided on dev.

## 4. Metrics

Formulas are in [statistical_analysis_plan.md](statistical_analysis_plan.md).

- **Brier score** (primary calibration metric; a strictly proper scoring rule; Brier 1950; Gneiting & Raftery 2007).
- **NLL** (log loss).
- **ECE**, computed with 15 **equal-mass** bins (Nixon et al., CVPR-W 2019), with an equal-width variant also reported. Bootstrap CIs are reported because the ECE estimator is biased (Kumar et al., NeurIPS 2019).
- **Reliability diagrams** with bin counts. For the per-response diagrams, CIs are computed by cluster bootstrap over sources.

## 5. Stratified and shift analyses (pre-specified secondary)

1. **Agreement strata:**
   - Responses where all levels agree: every $|\delta^e_i| \le \tau$ and $|\Delta^{RS}_e| \le \tau$, with τ fixed on dev.
   - Responses with at least one $\mathcal D^+$ sentence.
   - Responses with at least one $\mathcal D^-$ sentence.

   Brier score and ECE are reported for each stratum. **Hypothesis:** the gain in calibration from disagreement-aware fusion is concentrated in the disagreement strata.
2. **Task shift:** leave one task out (QA, Data2txt, Summary). The fusion and calibrator are trained on two tasks and tested on the held-out task. Two settings are compared: (a) no recalibration; (b) recalibration on the held-out task's cal-split portion. Setting (b) is allowed because the cal split contains that task. Calibration under shift is known to degrade (Ovadia et al., NeurIPS 2019).
3. **Generator shift:** leave one generator out (six folds).
4. **External sets:** FaithBench and LLM-AggreFact (non-overlapping subsets) with **no recalibration**.

## 6. Sentence-level calibration

The SET model outputs sentence probabilities. These are calibrated on the cal split using sentence labels projected from spans, then evaluated on the test split and, separately, on the human-annotated subset. On that subset the gold labels are cleaner, and the evaluation is **only** an evaluation.

## 7. Optional extension: conformal filtering (O-C4)

Calibrated claim or sentence probabilities could feed a split-conformal filter, following Mohri & Hashimoto (ICML 2024). This is out of scope unless time allows.
