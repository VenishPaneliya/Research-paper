# Calibration Architecture

**Stage 4 deliverable. This document refines [calibration_strategy.md](calibration_strategy.md)** (Stage 3). It changes two things:
- Per-level normalization is now label-free.
- Platt scaling is the fixed primary calibrator.

## 1. Quantities

| Quantity | Definition |
|---|---|
| Uncalibrated logit | $z$ from Eq. 28, 29, 31 or 32. For a fixed rule with score $s\in[0,1]$ (a hallucination score), $z=\ell(s)$ (Eq. 11). |
| Uncalibrated probability | $\eta=\sigma(z)$ (Eq. 33) |
| **Primary calibrator** | **Platt scaling**: $\eta^{cal}=\sigma(az+b)$ (Eq. 36) |
| Calibration objective | NLL on the **cal split**, minimized with L-BFGS from $(a,b)=(1,0)$ plus a tiny ridge $10^{-6}(a-1)^2$ for numerical stability |
| Calibration data | The cal split: 15% of RAGTruth train sources, about 2.26k responses (estimate) |
| Final probability | $\eta^{cal}$ |
| Threshold | $\theta^*$, chosen to maximize MCC on **dev** using calibrated dev predictions (Eq. 38). The calibrated 0.5 threshold is also reported. |

## 2. Why Platt as the primary calibrator

- **Temperature scaling** ($b=0$) corrects only over- or under-confidence. A fusion model trained on the fit split can have a **bias shift** on new data, for example from differences in prevalence across splits. Platt's intercept $b$ absorbs that.
- **Isotonic regression** is more flexible but can create ties and overfit with about 2.26k points. It is kept as a secondary comparison.
- Fixing the primary method in advance removes one selection step, compared with Stage 3, which picked the calibrator on dev.

**Pre-declared secondary comparisons:** temperature (Eq. 37), isotonic (scikit-learn `IsotonicRegression(out_of_bounds="clip")`), and no calibration. These are reported for **every** detector.

## 3. Fairness

**The same Platt procedure is applied to every detector:**
- single-level learned models;
- every fixed rule, after logit transformation of its score;
- A, A-al, A-rf, B, B-shuf, C-noD, C, SET-* and D;
- the reference systems (LettuceDetect, HHEM) when they are reported.

## 4. Evaluation

Calibration and discrimination are reported separately.

| Aspect | Metrics |
|---|---|
| Calibration | **Brier score** (primary); NLL; ECE (15 equal-mass bins, plus an equal-width variant, with cluster-bootstrap CIs); reliability diagrams with per-bin counts and CIs |
| Discrimination | AUROC, AUPRC (unaffected by Platt and temperature scaling, which are monotone); MCC, F1, precision and recall at $\theta^*$ |

- **P4** tests the change in Brier score from calibration, with AUROC non-inferiority. Under Platt, AUROC is mathematically unchanged when $a>0$. Non-inferiority matters only for isotonic regression, which creates ties. A **negative $a$** would signal a broken model; it is a hard failure in gate G6.
- **Strata and shift:** agreement vs disagreement strata; leave one task out and leave one generator out (with and without recalibration on the held-out condition's share of the cal split); external sets **without** recalibration ([calibration_strategy.md](calibration_strategy.md) §5).

## 5. Sentence-level calibration (SET model only)

$\sigma(a_s t_i+b_s)$ is fitted on cal-split sentences with projected labels. It is evaluated on test sentences and on the human-annotated subset, which is evaluation only.

## 6. What calibration cannot do

- It cannot fix ranking errors.
- It does not transfer guarantees under distribution shift.
- With per-task prevalence differences (Data2txt vs QA), pooled calibration can hide per-task miscalibration. That is why ECE and Brier score are reported **per task** as well.
