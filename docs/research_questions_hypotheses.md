# Research Questions and Hypotheses

**Stage 2 deliverable. Everything here is pre-specified; nothing has been tested.** Notation follows [formal_problem_definition.md](formal_problem_definition.md).

## 0. Shared experimental conditions (apply to all hypotheses)

- **Frozen components shared by every compared method:**
  - Sentence segmenter $\sigma$ (library and version pinned).
  - Claim decomposer $\delta$ (outputs cached once).
  - Verifier(s) $f_\theta$.
  - Evidence selector $\varepsilon$.
- **Two verifier backbones** to test robustness: **V1**, an NLI cross-encoder (DeBERTa-v3-large MNLI-family or the AlignScore-large class), and **V2**, a MiniCheck-class checker. The final choice is made in Stage 3 after checking the model cards for training-data overlap.
- **Splits:** RAGTruth train is split by `source_id` into a *fit* split (about 85%) and a *calibration* split (about 15%). The official **test** split (2,700) is never used for tuning.
- **Seeds:** 5 or more for every trainable component. The median and spread are reported.
- **Primary unit of statistical resampling:** the source item (`source_id`), using a cluster bootstrap with 10,000 resamples, because there are six responses per source.
- **Multiplicity:** Holm–Bonferroni across the **primary** tests of H1–H4 (α = 0.05 family-wise). H5 and all secondary analyses are exploratory and marked as such.
- **Smallest effect size of interest (SESOI):** fixed in advance at **ΔAUPRC = 0.02** and **ΔAUROC = 0.01** for discrimination, and **ΔBrier = 0.005** for calibration. These are provisional, to be confirmed in Stage 3. A difference that is statistically significant but below the SESOI is reported as *no practically meaningful improvement*.
- **Artefact controls (following PARALLAX):** TF-IDF context–response similarity, response length and generator identity are reported as baselines. Any method within 0.01 AUROC of them is flagged.

**Metrics:**
- **Discrimination:** AUROC, AUPRC (hallucinated = positive class), MCC and balanced accuracy at a threshold chosen on the calibration split.
- **Calibration:** Brier score (primary), ECE (equal-mass, 15 bins, with bootstrap CI), reliability diagrams.
- **Efficiency:** wall-clock latency per response, peak VRAM, number of verifier calls and number of decomposer calls. All are **measured**, never estimated, in Stage 6.

---

## RQ1 / H1: Multi-granularity effectiveness (core)

- **RQ1.** Does combining response-, sentence- and claim-level grounded verification evidence improve response-level hallucination detection compared with the strongest single granularity, under identical frozen verifiers?
- **H1₀ (null):** $\mathrm{AUPRC}(\text{R+S+C}) - \max_{\ell \in \{R,S,C\}} \mathrm{AUPRC}(\ell) \le 0$.
- **H1₁ (alternative):** the difference is greater than 0, with the lower 95% CI bound above 0 and the point estimate at or above the SESOI.
- **Independent variable:** the set of granularities fed to one fixed fusion model class: {R}, {S}, {C}, {R,S}, {S,C}, {R,C}, {R,S,C}.
- **Dependent variables:** response-level AUPRC (primary), AUROC, MCC, Brier score.
- **Controlled variables:** verifier, decomposer, segmenter, evidence selector, fusion model class and capacity, training data, seeds.
- **Datasets:** RAGTruth (primary); FaithBench (external); partial-hallucination strata defined by the span-coverage proxy $\tilde\rho$.
- **Baselines:** each single level with its best *fixed* aggregator; the best single level with the same learned head; artefact baselines.
- **Statistical test:** paired cluster bootstrap on the AUPRC difference (one-sided); DeLong as a secondary check for AUROC.
- **Secondary analysis (exploratory):** the effect size stratified by $\tilde\rho$, testing whether the gain is concentrated in partially hallucinated responses.
- **Rejection condition:** H1₀ is retained if the CI includes 0, or if the effect is below the SESOI with either verifier. If H1 holds with only one verifier, the result is reported as *backbone-dependent*.

## RQ2 / H2: Disagreement informativeness (core; headline question)

- **RQ2.** Does explicit cross-granularity disagreement carry predictive information about hallucination beyond the level scores? Is it associated with identifiable failure modes, namely genuine partial hallucination vs decomposition error vs verifier error?
- **Important framing.** Disagreement features $\Delta$ are deterministic functions of the scores. A sufficiently flexible model could learn them. H2 is therefore tested as an **inductive-bias / sample-efficiency** hypothesis plus a **diagnostic** hypothesis. It is not tested as an information-theoretic claim.
- **H2a₀:** for a fixed-capacity model class (ℓ2 logistic regression; a small MLP), adding explicit $\Delta$ features does not improve held-out log-loss or AUPRC at any training-set size $n \in \{10\%, 25\%, 50\%, 100\%\}$ of the fit split.
- **H2a₁:** it improves at least one primary metric beyond the SESOI at one or more sizes, and does not degrade the others.
- **H2b₀ (diagnostic, on the human-annotated subset):** the direction and magnitude of disagreement ($\mathcal D^+$, $\mathcal D^-$, $|\Delta_i|$) are independent of (i) gold sentence hallucination given the scores, and (ii) human-identified decomposition errors (D1–D7).
- **H2b₁:** a significant association exists.
- **Independent variables:** inclusion of $\Delta$ features (and of JS divergence); training-set size; disagreement category.
- **Dependent variables:** log-loss, AUPRC, Brier (H2a); odds ratios for hallucination and for decomposition error (H2b).
- **Controlled variables:** as for H1; the same model class with and without $\Delta$.
- **Datasets:** RAGTruth (H2a); the annotated RAGTruth-test subset (H2b), with random and enriched strata analysed separately.
- **Baselines:** the same model without $\Delta$; the same model with an *equal number* of random-projection features of the scores. This controls for "more features" rather than "disagreement".
- **Statistical tests:**
  - H2a: paired cluster bootstrap per training size, with Holm correction across sizes.
  - H2b: a logistic regression of the gold label (or decomposition-error indicator) on scores plus $\Delta$, with cluster-robust standard errors by response. A likelihood-ratio test for the $\Delta$ terms. Fisher's exact test for contingency tables of disagreement category × error type.
- **Rejection condition:** H2 is rejected if both H2a₀ and H2b₀ are retained. If only H2b₁ holds, disagreement is reported as **diagnostic but not predictive**. That is a legitimate and publishable outcome.

## RQ3 / H3: Learnable evidence fusion (core)

- **RQ3.** Does a learned fusion of multi-level features outperform fixed aggregation rules that use the identical verification scores?
- **H3₀:** the best learned fusion does not beat the best fixed rule (mean, min, max, product, geometric mean, any-contradiction veto, HallDetect-style FED, RT4CHART-style precedence) on response-level AUPRC.
- **H3₁:** it beats the best fixed rule beyond the SESOI.
- **Fair comparison requirement:** fixed rules get their threshold, and any single free parameter, tuned on the **same calibration split**. The learned models are limited to **simple, low-capacity** forms: ℓ2 logistic regression, monotone-constrained gradient-boosted trees, and a small MLP or attention pooling over claims and sentences. The simplest adequate one is preferred. A complex architecture is not the goal.
- **Independent variable:** aggregation method.
- **Dependent variables:** AUPRC (primary), AUROC, MCC, Brier.
- **Controlled variables:** identical score tensors, identical splits.
- **Datasets:** RAGTruth (primary); FaithBench and ANAH, with the learned head trained on RAGTruth and applied **without retraining**, to test transfer.
- **Baselines:** all fixed rules above; SummaC-Conv-style histogram convolution (learned, within one level); the HALT-RAG-style stacker (learned, window level, no claims or sentences).
- **Statistical test:** paired cluster bootstrap; Holm across verifier backbones.
- **Rejection condition:** H3₀ is retained in-domain, **or** the learned head loses to the best fixed rule under transfer. In the second case, report *learned fusion overfits the training distribution*.

## RQ4 / H4: Confidence calibration (core)

- **RQ4.** Does post-hoc calibration of the fused output make hallucination probabilities more reliable without materially degrading discrimination, including under disagreement and under domain shift?
- **H4₀:** calibrated fused probabilities do not have a lower Brier score than (a) the raw fused output and (b) the best calibrated single-level detector; **or** calibration lowers AUROC by more than the non-inferiority margin of 0.005.
- **H4₁:** the Brier score is lower beyond the SESOI, AUROC is non-inferior within 0.005, and ECE is reported with CIs.
- **Independent variables:** calibrator (none, temperature/Platt, isotonic); detector (fused vs single level).
- **Dependent variables:** Brier score (primary), ECE, reliability diagrams; AUROC (non-inferiority).
- **Controlled variables:** the calibration split is disjoint from fit and test; the same calibrators are applied to all detectors.
- **Stratified analyses (pre-specified, secondary):** agreement vs disagreement strata; per task; leave-one-task-out (calibration under shift).
- **Baselines:** raw verifier probabilities; calibrated single-level detectors. Calibrated fixed-rule aggregators are included so the comparison is not against uncalibrated strawmen.
- **Statistical test:** paired cluster bootstrap for the Brier difference; a TOST-style non-inferiority test for AUROC.
- **Rejection condition:** H4₀ is retained, or the calibration gains vanish under leave-one-task-out shift. In the second case, report *in-distribution only*.

## RQ5 / H5: Adaptive claim decomposition (secondary, exploratory)

- **RQ5.** Can a gate that triggers claim decomposition only for sentences with uncertain or conflicting cheaper-level evidence retain most of the detection performance at substantially lower cost?
- **H5₀:** at matched decomposition budgets $b$ (the share of sentences decomposed), the uncertainty-gated detector does not outperform a **random gate**. Prior work (Jev cascade, preprint) found random escalation matched confidence gating, so this control is essential.
- **H5₁:** at some budget $b \le 50\%$, the gated detector achieves at least 95% of the full-decomposition AUPRC and beats the random gate.
- **Independent variables:** gate type (random, sentence-entropy, response–sentence disagreement); budget $b$.
- **Dependent variables:** AUPRC versus **measured** decomposer calls and wall-clock time (cost–accuracy curve).
- **Baselines:** always decompose, never decompose, random gate.
- **Statistical test:** cluster bootstrap on the area under the cost–accuracy curve. Exploratory, so no family-wise correction, and labelled as exploratory.
- **Rejection condition:** H5₀ is retained at all budgets.

---

## Summary table

| H | Priority | Primary metric | Key control | Main risk |
|---|---|---|---|---|
| H1 | Core | ΔAUPRC vs best single level | same verifier and model class | effect only with one backbone |
| H2 | **Core (headline)** | Δlog-loss/AUPRC (learning curves); odds ratios (diagnostic) | random-feature control | Δ redundant with scores |
| H3 | Core | ΔAUPRC vs best tuned fixed rule | same scores; tuned baselines | overfitting / no transfer |
| H4 | Core | ΔBrier; AUROC non-inferiority | disjoint calibration split | gains vanish under shift |
| H5 | Secondary | AUPRC at budget vs random gate | random gate | random gate equally good |
