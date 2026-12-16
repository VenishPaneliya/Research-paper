# Worked Examples

**Stage 4 deliverable.**

> **All texts are invented, and all numbers are HYPOTHETICAL.** The verifier scores below were chosen by hand to illustrate the mechanics. They are **not model outputs and not experimental results**. The derived features were computed exactly from those hypothetical inputs by [notes/stage4_worked_examples_calc.py](notes/stage4_worked_examples_calc.py), using Eqs. 11 and 17–24. The descriptions of how Models A, B and C "behave" state **design intent only**. Actual models may behave differently, and that is what H2 tests.

Each score vector is written $(E, N, X)$ = (entailment, neutral, contradiction), aggregated over context chunks (Eqs. 7–8).

**Shared context** $\tilde C$ (one chunk):
> "Greenfield Bakery opened its first store in Leeds in 2011. The company now operates 14 stores and employs about 300 people. Its founder, Maria Costa, previously worked as a pastry chef in Lisbon. The company may open a store in Lisbon next year."

---

## Example A: genuine partial hallucination (the error is preserved in a claim)

**Response** $R$ (gold: hallucinated, because "41" conflicts with the context):

| | Sentence | Claims (correctly extracted) |
|---|---|---|
| $s_1$ | "Greenfield Bakery opened its first store in Leeds in 2011." | $a_{11}$ "Greenfield Bakery opened its first store in Leeds." · $a_{12}$ "Greenfield Bakery opened its first store in 2011." |
| $s_2$ | "Today the company runs 41 stores and employs about 300 people." | $a_{21}$ "Greenfield Bakery runs 41 stores today." · $a_{22}$ "Greenfield Bakery employs about 300 people." |

**Hypothetical scores:**

| Unit | E | N | X |
|---|---|---|---|
| $R$ (one window) | 0.62 | 0.18 | 0.20 |
| $s_1$ | 0.95 | 0.04 | 0.01 |
| $s_2$ | 0.71 | 0.11 | 0.18 |
| $a_{11}$ | 0.96 | 0.03 | 0.01 |
| $a_{12}$ | 0.94 | 0.04 | 0.02 |
| $a_{21}$ | **0.03** | 0.06 | **0.91** |
| $a_{22}$ | 0.90 | 0.08 | 0.02 |

**Decomposition reliability (hypothetical):**
- $\phi$ = 0.97, 0.96 for $s_1$'s claims and 0.95, 0.94 for $s_2$'s; $\phi^x\le 0.02$ throughout.
- $\kappa_1=0.93$, $\kappa_2=0.91$.
- $c^{num}_2=1$ (both 41 and 300 are preserved); $\mu=\omega=0$.

**Derived features (computed):**

| Feature | $s_1$ | $s_2$ |
|---|---|---|
| $\hat p_e$ / $\hat p_x$ | 0.94 / 0.02 | **0.03 / 0.91** |
| $\delta^e$ | 0.19 | **4.37** |
| $\delta^x$ | 0.70 | **3.83** |
| $D^+$ / $D^-$ | 0.057 / 0.047 | **0.689** / 0.009 |
| $J$ | 0.001 | 0.477 |
| $W$ | 0.02 | **0.87** |
| $D^{+\phi}$ / $D^{+\bar\phi}$ | 0.055 / 0.002 | **0.647** / 0.041 |

**Response level:**
- $\Delta^{RS}_e=-0.41$
- $\Delta^{RC}_e=3.97$
- $\Delta^{RC}_x=3.70$
- $\sigma_L=0.086$

**Key pooled inputs:** `s_e_min` = 0.71, `c_e_min` = 0.03, `c_x_max` = 0.91, `d_e_max` = 4.37, `Dp_max` = 0.689, `phi_min_min` = 0.94, `kappa_min` = 0.91, `Dp_phi_max` = 0.647, `Dp_nphi_max` = 0.041.

**Intended behaviour:**
- **Response-only rule:** $r_e=0.62$ is ambiguous, so it may miss the error.
- **Model A:** sees `c_x_max` = 0.91 (a strong claim-level contradiction) and `s_e_min` = 0.71. It can flag the response, but Example B below has a *similar raw pattern* and the opposite gold label.
- **Model B:** the large $\delta^e$, $D^+$ and $W$ mark a localized sentence–claim conflict, but disagreement alone looks the same in Example B.
- **Model C:** the conflict comes with **high faithfulness** ($D^{+\phi}$ = 0.647, $D^{+\bar\phi}$ = 0.041). That is the T1 signature, so C should trust the claim level and predict a high hallucination probability. *An illustrative calibrated output might be about 0.85. This is hypothetical.*

---

## Example B: claim-extraction error (the response is correct)

**Response** $R$ (gold: **not** hallucinated):

| | Sentence | Claims (with an extraction error) |
|---|---|---|
| $s_1$ | "Greenfield Bakery **may** open a store in Lisbon next year." | $a_{11}$ "Greenfield Bakery **will** open a store in Lisbon next year." ← **hedge lost (D4)** |
| $s_2$ | "It employs about 300 people." | $a_{21}$ "Greenfield Bakery employs about 300 people." |

**Hypothetical scores:**

| Unit | E | N | X |
|---|---|---|---|
| $R$ | 0.88 | 0.09 | 0.03 |
| $s_1$ | 0.90 | 0.08 | 0.02 |
| $s_2$ | 0.93 | 0.05 | 0.02 |
| $a_{11}$ | **0.15** | 0.30 | **0.55** |
| $a_{21}$ | 0.94 | 0.04 | 0.02 |

**Decomposition reliability (hypothetical):**
- $\phi_{11}$ = **0.10**, $\phi^x_{11}$ = 0.30 (the sentence does not entail "will").
- $\kappa_1$ = 0.62.
- **$\mu_1$ = 1** ("may" is lost).
- $\phi_{21}$ = 0.96; $\kappa_2$ = 0.92.

**Derived features (computed):**

| Feature | $s_1$ | $s_2$ |
|---|---|---|
| $\hat p_e$ / $\hat p_x$ | 0.15 / 0.55 | 0.94 / 0.02 |
| $\delta^e$ / $\delta^x$ | **3.93 / 4.09** | −0.16 / 0.00 |
| $D^+$ | **0.765** | 0.056 |
| $J$ | 0.485 | 0.000 |
| $D^{+\phi}$ / $D^{+\bar\phi}$ | 0.077 / **0.689** | 0.054 / 0.002 |

**Response level:**
- $\Delta^{RC}_e=3.73$
- $\Delta^{RC}_x=3.68$

**Key pooled inputs:** `c_e_min` = 0.15, `c_x_max` = 0.55, `d_e_max` = 3.93, `Dp_max` = 0.765, `phi_min_min` = **0.10**, `mu_share` = 0.5, `Dp_phi_max` = 0.077, `Dp_nphi_max` = **0.689**.

**Intended behaviour:**
- **A claim-min or veto rule** flags the response. That is a **false positive**.
- **Model A:** its raw pattern resembles Example A (a low claim minimum, a high sentence minimum), so it is likely to over-flag.
- **Model B:** disagreement is high, as in Example A, so on its own it cannot separate the two.
- **Model C:** the disagreement comes with **low faithfulness** and a qualifier flag ($D^{+\bar\phi}$ = 0.689, $\mu$ = 1). That is the T5 signature, so C should discount the claim level and rely on the sentence and response levels, giving a low probability. *Illustrative output about 0.15 (hypothetical).*

**Examples A and B together are the core scientific argument.** Raw scores and disagreement alone look alike in both; only decomposition reliability separates them. Whether this holds in the data is tested by the C vs B comparison (H2c) and by E12.

---

## Example C: incomplete coverage hides an error

**Response** $R$ (gold: hallucinated, because the context says she was a **pastry chef**):

| | Sentence | Claims (omission, D1) |
|---|---|---|
| $s_1$ | "Greenfield Bakery, founded in Leeds in 2011 by **former banker** Maria Costa, now runs 14 stores." | "Greenfield Bakery was founded in Leeds." · "Greenfield Bakery was founded in 2011." · "Maria Costa founded Greenfield Bakery." · "Greenfield Bakery runs 14 stores." ← **"former banker" omitted** |

**Hypothetical scores:**

| Unit | E | N | X |
|---|---|---|---|
| $R$ | 0.35 | 0.25 | 0.40 |
| $s_1$ | 0.30 | 0.25 | **0.45** |
| Claims | 0.95, 0.94, 0.93, 0.92 | — | about 0.02 |

**Decomposition reliability (hypothetical):**
- $\phi\approx$ 0.94–0.97 (each claim is faithful).
- **$\kappa_1$ = 0.18** (the claims do not cover the sentence).
- $c^{lex}_1<1$ ("banker" is missing); $c^{num}_1=1$.

**Derived features (computed):**
- $\hat p_e$ = 0.92
- $\delta^e$ = **−3.29**
- $\delta^x$ = −3.69
- $D^-$ = **0.644**
- $J$ = 0.339
- $D^{-\bar\kappa}$ = **0.528**, $D^{-\kappa}$ = 0.116
- Response level: $\Delta^{RC}_e$ = −3.06, $\sigma_L$ = 0.288

**Intended behaviour:**
- **Claim-only rule:** every claim is supported, so it **misses** the error. That is a false negative.
- **Model A:** sees `s_e_min` = 0.30 and `s_x_max` = 0.45, so it may flag the response. But low sentence support also occurs when the *sentence verifier* fails (T8 or T10), which makes A ambiguous.
- **Model B:** a strong $\mathcal D^-$ shows that the levels conflict.
- **Model C:** $\mathcal D^-$ together with **low coverage** ($D^{-\bar\kappa}$ high) is the T2 signature. C should trust the sentence level here. *Illustrative output about 0.80 (hypothetical).*
- **Caveat:** for compositional errors (T13), $\kappa$ may fail to drop ([decomposition_quality_architecture.md](decomposition_quality_architecture.md) §2.1). The design does not guarantee detection there.

---

## Summary of intended contrasts (not results)

| Example | Gold | Claim-min rule | Model A | Model B | Model C (intended) | Signal that matters |
|---|---|---|---|---|---|---|
| A | Hallucinated | Flags it ✓ | Likely flags it | Flags the disagreement | **Flags it** (disagreement + high φ) | $D^{+\phi}$ |
| B | Correct | **False positive** | Likely false positive | Ambiguous | **Does not flag it** (disagreement + low φ + μ) | $D^{+\bar\phi}$, μ |
| C | Hallucinated | **Misses it** | Maybe | Flags the disagreement | **Flags it** (D⁻ + low κ) | $D^{-\bar\kappa}$ |
