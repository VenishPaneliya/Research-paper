# Statistical Analysis Plan (SAP)

**Stage 3 deliverable.** This plan is **frozen before any test-set evaluation**. Freezing means recording the git commit hash of this file in `PREREGISTRATION.md` at the start of Stage 6, before the test split is ever scored. Methodology references are verified in [notes/stage3_methods_references.md](notes/stage3_methods_references.md).

## 1. Units, splits and resampling

- **Evaluation unit:** the response, for the primary analyses; the sentence, for the secondary analyses.
- **Cluster:** the RAGTruth `source_id`. There are six responses per source, so responses are not independent. Every confidence interval uses a **cluster bootstrap** that resamples sources with replacement (Field & Welsh, JRSS-B 2007), with B = 10,000 replicates and percentile intervals. BCa intervals are a sensitivity check.
- **Paired design:** in each bootstrap replicate, every method is evaluated on the *same* resampled sources. The test statistic is the difference between methods.
- **Test split:** the official RAGTruth test split (450 sources, 2,700 responses). It is **scored once**, by a single script, after the SAP is frozen.
- **Selection on dev only.** These choices use only the dev split, never the test split:
  - the best single level;
  - the best fixed rule;
  - thresholds;
  - the choice of calibrator;
  - LR versus MLP for the proposed model.

## 2. Metrics

| Metric | Definition / estimator | Role |
|---|---|---|
| **AUPRC** | Average precision, with the hallucinated class as positive. Step-wise interpolation as implemented by sklearn `average_precision_score`. The no-skill baseline (= prevalence) is reported with it. | **Primary discrimination metric.** The positive class is about 35% of the test split and varies by task. AUPRC is informative under imbalance (Saito & Rehmsmeier 2015). Estimator choices are discussed in Boyd et al. 2013. |
| AUROC | Mann–Whitney estimator | Secondary; DeLong (1988) as a secondary test |
| Precision, recall, F1, **MCC**, balanced accuracy | At a threshold chosen on dev by maximizing MCC | Secondary; MCC is preferred over F1 and accuracy (Chicco & Jurman 2020) |
| **Brier score** | $\frac1N\sum(\hat\eta-y)^2$ | **Primary calibration metric** (strictly proper) |
| NLL | $-\frac1N\sum[y\log\hat\eta+(1-y)\log(1-\hat\eta)]$, with clipping at $10^{-6}$ | Secondary |
| ECE | 15 equal-mass bins; equal-width also reported | Secondary, with CI |
| Reliability diagram | With bin counts | Descriptive |
| FPR, FNR | At the dev-selected threshold | Descriptive, required by the brief |

The class prevalence is reported for every evaluation set and stratum.

## 3. Confirmatory (primary) family: Holm-corrected, α = 0.05 family-wise

| ID | Comparison | Metric | Test |
|---|---|---|---|
| **P1** (H1) | Proposed model vs best single-level learned detector (level chosen on dev) | ΔAUPRC | One-sided paired cluster bootstrap |
| **P2** (H2a) | **B vs A**, both MLP-s, capacity-matched | ΔAUPRC | One-sided paired cluster bootstrap |
| **P3** (H3) | Proposed model vs best dev-tuned fixed rule (each with its dev-selected calibrator) | ΔAUPRC | One-sided paired cluster bootstrap |
| **P4** (H4) | Proposed model, calibrated vs uncalibrated | ΔBrier (one-sided) **and** AUROC non-inferiority (margin 0.005) | Paired cluster bootstrap; non-inferiority by TOST logic (Lakens 2017): the lower 90% CI bound of ΔAUROC must exceed −0.005 |

- **Proposed model:** C + MLP-s + the calibrator selected on dev, using backbone V1 (pre-specified in [fusion_mechanism_comparison.md](fusion_mechanism_comparison.md) §5).
- **Holm–Bonferroni** (Holm 1979) is applied across the four p-values P1–P4. The adjusted CIs use the corresponding Holm-adjusted level for each test.
- **Replication requirement:** P1–P3 are repeated with backbone V2 as a **replication** family, with its own Holm correction. A result is called *robust* only if it is supported under both backbones.

## 4. Practical significance: SESOI justification

**Provisionally accepted SESOI:** ΔAUPRC = 0.02, ΔAUROC = 0.01, ΔBrier = −0.005.

### 4.1 Practical anchoring (judgement, stated as such)

- **0.02 AUPRC.** At a prevalence of about 35%, this is roughly a 3% relative gain over a detector at AUPRC ≈ 0.70. Gains smaller than this are within the range that changing the verifier checkpoint or the decomposer prompt could plausibly produce. That expectation will itself be tested by the decomposer-sensitivity analyses. Smaller gains would not justify the extra pipeline cost of a three-level system.
- **0.005 Brier.** Brier scores for detectors of this kind are plausibly in the 0.12–0.18 range in our synthetic scenarios, so 0.005 is roughly a 3–4% relative reduction. A smaller change would be invisible on reliability diagrams at this test-set size.

### 4.2 Statistical anchoring: a synthetic power simulation

- **Code:** [notes/stage3_power_simulation.py](notes/stage3_power_simulation.py).
- **What it is:** a simulation with synthetic scores only. **It contains no real data or model outputs.**
- **Setup:**
  - 450 clusters × 6 responses, a prevalence of about 0.35, and a cluster random effect on the labels.
  - Two detectors with *equal true performance*. Their scores are binormal, and their noise is correlated at ρ ∈ {0.6, 0.8, 0.9}.
  - Discrimination of AUROC ≈ 0.80 or ≈ 0.90.
  - 1,500 simulated test sets per setting.
- **Outputs:** the null SD of each paired difference, and the minimum detectable effect at 80% power (MDE80) $=(z_{1-\alpha}+z_{0.8})\cdot SD$.

**Simulated values (synthetic; not results of the study):**

| Scenario | ρ | MDE80 ΔAUPRC (α = .05 / α = .0125) | MDE80 ΔAUROC | MDE80 ΔBrier |
|---|---|---|---|---|
| AUROC ≈ 0.80 | 0.6 | 0.032 / 0.039 | 0.021 / 0.026 | 0.008 / 0.010 |
| AUROC ≈ 0.80 | 0.8 | 0.025 / 0.030 | 0.015 / 0.019 | 0.006 / 0.008 |
| AUROC ≈ 0.80 | 0.9 | 0.017 / 0.021 | 0.010 / 0.013 | 0.004 / 0.005 |
| AUROC ≈ 0.90 | 0.6 | 0.024 / 0.029 | 0.015 / 0.018 | 0.009 / 0.011 |
| AUROC ≈ 0.90 | 0.8 | 0.018 / 0.022 | 0.011 / 0.013 | 0.007 / 0.009 |
| AUROC ≈ 0.90 | 0.9 | 0.013 / 0.016 | 0.008 / 0.010 | 0.005 / 0.006 |

α = .0125 is the strictest Holm level for four tests.

**Interpretation:**
- **For nested fusion variants** (A vs B, calibrated vs uncalibrated), the score noise will be highly correlated (ρ ≈ 0.9 or more is plausible, because the models share most of their inputs). The test split can then detect the AUPRC and AUROC SESOIs with roughly 80% power. **The SESOIs are at, not far above, the limit of detectability.** They should not be made smaller.
- **For less correlated comparisons** (learned fusion vs a fixed rule, or vs a single level, where ρ may be 0.6–0.8), the MDE exceeds the SESOI. A true effect equal to the SESOI could be missed. Such outcomes must be reported as **Inconclusive**, not as evidence of no effect.
- **The Brier SESOI of 0.005** is detectable only with highly correlated comparisons. That is the expected situation for P4 (the same model before and after calibration), so 0.005 is retained.

**Decision.** The SESOIs are **retained unchanged** (0.02 / 0.01 / 0.005). They are practically motivated and roughly matched to the test set's resolving power for the nested comparisons that matter most (P2, P4).

### 4.3 Power check before the test set (on dev)

Before the test set is scored, the actual correlation ρ between the compared methods' errors is estimated **on the dev split**. Each primary comparison's MDE is then recomputed with the same simulation code, using the estimated ρ and the dev AUROC.
- If MDE > 2 × SESOI for P2 or P4, the user is told before testing (the NO-GO signal in [final_research_objectives.md](final_research_objectives.md) §4).
- Otherwise testing proceeds, with any underpowered comparison flagged in advance.

## 5. Outcome classification (fixed in advance)

| Outcome | Rule |
|---|---|
| **Supported** | Holm-adjusted one-sided CI lower bound > 0, **and** point estimate ≥ SESOI |
| **Significant, not practically meaningful** | CI excludes 0, but point estimate < SESOI |
| **Practically equivalent** | Two-sided 90% CI entirely within (−SESOI, +SESOI) |
| **Inconclusive** | Anything else, including any comparison flagged as underpowered in §4.3 |

Statistical significance is never reported alone. Every comparison is reported with the point estimate, its 95% CI, the relative change and the outcome category.

## 6. Seeds and variance

- 10 seeds per learned configuration. Primary tests use **seed-averaged probabilities**.
- **Sensitivity analysis:** per-seed differences, and the share of seeds in which each method beats the comparator (following Bouthillier et al., MLSys 2021).
- Fixed rules have no seed variance; this asymmetry is stated in the paper.
- **Single-seed sensitivity (added after the reviewer simulation):** every primary comparison is repeated with one pre-designated seed instead of the seed average. The designated seed is the one whose model has the median dev AUPRC. This shows that any advantage is not just an ensembling effect.

## 6a. Task composition (added after the reviewer simulation)

The test set mixes tasks with very different prevalences (test: Data2txt 579/900 hallucinated, QA 160/900). Pooled AUPRC can therefore be dominated by Data2txt. For P1–P4, the **macro-average of per-task AUPRC (and Brier score)** is reported as a **co-reported secondary statistic** alongside the pooled primary metric. Its CI comes from a cluster bootstrap stratified by task. A primary result whose sign reverses under macro-averaging is flagged in the paper.

## 7. Secondary and exploratory analyses

- **Secondary family:** H2c (C vs B; C-noD vs A); H2a controls (B vs A-al, B vs A-rf, A×4 vs B); single-level and two-level ablations; transfer (FaithBench, LLM-AggreFact subsets); leave-one-task-out; leave-one-generator-out; calibration strata. These use **Holm correction within the family**, and are reported as secondary.
- **Exploratory, uncorrected and labelled as such:** H5 (gating), Model D, GBT-mono, partial-hallucination strata, artefact analyses.
- **Annotated-subset diagnostics (H2b):**
  - Multinomial or binary logistic regression with cluster-robust standard errors by response; likelihood-ratio tests for the disagreement and reliability terms.
  - Fisher's exact test for contingency tables of cause × direction.
  - Odds ratios with 95% CIs.
  - Agreement statistics: Krippendorff's α (nominal; 4th edition, SAGE 2019), Cohen's κ (Cohen 1960), interpreted following Artstein & Poesio (2008), with bootstrap CIs.
  - The random stratum and the enriched stratum are analysed **separately**. Population frequencies are estimated from the random stratum only.

## 8. Effect sizes reported

- Δ metric with 95% CI.
- Relative change (%).
- For AUPRC, the change in **lift over prevalence**.
- For the diagnostics, odds ratios and Cramér's V.
- For seeds, the median and interquartile range.

## 9. Reporting conventions

Following Dror et al. (ACL 2018), Berg-Kirkpatrick et al. (EMNLP-CoNLL 2012) and Dodge et al. (EMNLP 2019), the paper reports:
- the exact tests used;
- the number of bootstrap replicates;
- the cluster definition;
- the hyperparameter search budget per model;
- all ablations, including null and negative results.

## 10. Prohibited practices (pre-committed)

- No test-set threshold tuning, model selection or calibrator fitting.
- No re-running of the test evaluation after changing a model, unless the change is reported as a **new, post-hoc** analysis.
- No dropping of seeds or datasets after seeing test results.
- No use of the annotated subset for training, tuning, thresholds or calibration.
