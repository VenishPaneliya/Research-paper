# Tensor and Feature Specification

**Stage 4 deliverable.** Equation numbers refer to [mathematical_formulation.md](mathematical_formulation.md). Feature sizes are given for **V1** (3-way). The V2 variant is described in §6.

**Model letters:** A = raw; B = +disagreement; C-noD = +quality; C = +disagreement +quality +interactions. Controls: A-al, A-rf49, A-rf71, B-shuf.

**General conventions:**
- All pooled features are `float32`.
- Indicators are stored as 0/1 floats.
- Every feature is **derived**: it is computed from frozen outputs and is never trained.
- Every feature is standardized by Eq. 27, using fit-split statistics.

## 1. Raw per-unit tensors (cached)

$K$ = number of chunks; $m_R$ = number of response windows; $n$ = number of sentences; $k_i$ = number of claims in sentence $i$; $N_c=\sum_i k_i$.

| Tensor | Shape | dtype | Range | Content |
|---|---|---|---|---|
| `P_resp` | $[m_R, K, 3]$ | float32 | simplex | V1 $(P_E,P_N,P_X)$ for each (window, chunk) |
| `P_sent` | $[n, K, 3]$ | float32 | simplex | V1, for each (sentence, chunk) |
| `P_claim` | $[N_c, K, 3]$ | float32 | simplex | V1, for each (claim, chunk) |
| `S_*` (V2) | $[\cdot, K]$ | float32 | $[0,1]$ | $P_{\text{sup}}$ |
| `P_faith` | $[N_c, 3]$ | float32 | simplex | V1 on $(P_i, a_{ij})$, Eq. 12 |
| `P_cov` | $[n, 3]$ | float32 | simplex | V1 on (concatenated claims, $s_i$), Eq. 13. A row is NaN if $k_i=0$. |
| `parent` | $[N_c]$ | int32 | $0..n-1$ | The parent map $\pi$ |
| `k` | $[n]$ | int32 | $\ge0$ | Claims per sentence |

## 2. Per-unit aggregated scores

| Name | Symbol | Shape | Equation |
|---|---|---|---|
| Response vector | $\mathbf r$ = (r_e, r_x, r_n, r_u) | [4] | 9 |
| Sentence matrix | $\mathbf p$ | [n, 4] | 7–8, 10 |
| Claim matrix | $\mathbf q$ | [N_c, 4] | 7–8, 10 |
| Claim-implied sentence | $(\hat p_e, \hat p_x)$ | [n, 2] (NaN where $m_i=0$) | 17 |

## 3. Pooled feature dictionary (V1)

**Missing values:**
- "fit-mean" means the value is imputed with the fit-split mean when the mask is empty ($\sum m_i=0$).
- Sentence-level (S) features are never missing, because $n \ge 1$. A response with $n=0$ (an empty response) is excluded and counted.

### G-R: response level (5) → all models

| # | Name | Symbol | Range | Missing |
|---|---|---|---|---|
| 1 | `r_e` | $r_e$ | [0,1] | never |
| 2 | `r_x` | $r_x$ | [0,1] | never |
| 3 | `r_n` | $r_n$ | [0,1] | never |
| 4 | `r_u` | $r_u$ | [0,1] | never |
| 5 | `r_trunc` | trunc$_R$ | {0,1} | never |

### G-S: sentence level, pooled over all $n$ sentences (12) → all models

| # | Name | Definition |
|---|---|---|
| 6–8 | `s_e_min`, `s_e_mean`, `s_e_max` | min, mean, max of $p_{i,e}$ |
| 9–10 | `s_x_max`, `s_x_mean` | max, mean of $p_{i,x}$ |
| 11–12 | `s_n_mean`, `s_n_max` | mean, max of $p_{i,n}$ |
| 13–14 | `s_u_mean`, `s_u_max` | mean, max of $p_{i,u}$ |
| 15 | `s_e_sd` | standard deviation of $p_{i,e}$ (0 if $n=1$) |
| 16 | `s_share_e_lt_.5` | share of sentences with $p_{i,e}<0.5$ |
| 17 | `s_share_x_gt_.5` | share of sentences with $p_{i,x}>0.5$ |

### G-C: claim level, pooled over all $N_c$ claims (13) → all models

| # | Name | Definition | Missing |
|---|---|---|---|
| 18–20 | `c_e_min`, `c_e_mean`, `c_e_max` | over $q_{ij,e}$ | fit-mean if $N_c=0$ |
| 21–22 | `c_x_max`, `c_x_mean` | over $q_{ij,x}$ | fit-mean |
| 23–24 | `c_n_mean`, `c_n_max` | — | fit-mean |
| 25–26 | `c_u_mean`, `c_u_max` | — | fit-mean |
| 27 | `c_e_sd` | — | fit-mean |
| 28 | `c_share_e_lt_.5` | — | fit-mean |
| 29 | `c_share_x_gt_.5` | — | fit-mean |
| 30 | `z0` | share of sentences with $k_i=0$ | never |

### G-AL: aligned raw pairs, no differences (4) → A-al only

`al_phat_e_mean`, `al_phat_e_max`, `al_phat_x_mean`, `al_phat_x_min`: masked pooling of $\hat p_{i,e}$ and $\hat p_{i,x}$ (Eq. 25).

### G-D: disagreement (19) → B, B-shuf, C

| # | Name | Definition (equation) | Missing |
|---|---|---|---|
| D1–D3 | `d_e_max`, `d_e_mean`, `d_e_min` | pooled $\delta^e_i$ (18) | fit-mean if $\sum m=0$ |
| D4 | `d_e_absmean` | mean of $\lvert\delta^e_i\rvert$ | fit-mean |
| D5–D6 | `d_x_max`, `d_x_mean` | pooled $\delta^x_i$ (18) | fit-mean |
| D7–D8 | `Dp_max`, `Dp_mean` | pooled $D^+_i$ (19) | fit-mean |
| D9–D10 | `Dm_max`, `Dm_mean` | pooled $D^-_i$ (19) | fit-mean |
| D11–D12 | `J_max`, `J_mean` | pooled $J_i$ (20) | fit-mean |
| D13–D14 | `W_max`, `W_mean` | pooled $W_i$ (21) | fit-mean |
| D15–D18 | `DRS_e`, `DRC_e`, `DRS_x`, `DRC_x` | Eq. 22 | `DRC_*` fit-mean if $N_c=0$ |
| D19 | `sigma_L` | Eq. 23 | Computed over the two available levels if $N_c=0$ |

### G-Q: decomposition quality (14) → C-noD, C

| # | Name | Definition | Missing |
|---|---|---|---|
| Q1–Q2 | `phi_min_min`, `phi_min_mean` | pooled $\phi^{\min}_i$ (16) | fit-mean |
| Q3–Q4 | `phix_max_max`, `phix_max_mean` | pooled $\phi^{x,\max}_i$ | fit-mean |
| Q5–Q6 | `kappa_min`, `kappa_mean` | pooled $\kappa_i$ (13) | fit-mean |
| Q7 | `kappax_max` | max of $\kappa^x_i$ | fit-mean |
| Q8–Q9 | `clex_min`, `clex_mean` | Eq. 14 | fit-mean |
| Q10 | `cnum_min` | Eq. 14 | fit-mean |
| Q11 | `mu_share` | mean of $\mu_i$ (15) | fit-mean |
| Q12 | `omega_share` | mean of $\omega_i$ (15) | fit-mean |
| Q13–Q14 | `rholen_mean`, `rholen_max` | Eq. 16 | fit-mean |

### G-QD: reliability-conditioned disagreement (8) → C only

`Dp_phi_{max,mean}`, `Dp_nphi_{max,mean}`, `Dm_kap_{max,mean}`, `Dm_nkap_{max,mean}`, all from Eq. 24.

### G-RF: random controls → A-rf49 (19), A-rf71 (41)

- Per-sentence raw vector $\mathbf u^{raw}_i\in\mathbb R^9$ (see §4), standardized.
- $\mathbf v_i=\tanh(\boldsymbol\Omega\,\tilde{\mathbf u}^{raw}_i)$, with $\boldsymbol\Omega\in\mathbb R^{9\times9}$ (A-rf49) or $\mathbb R^{20\times9}$ (A-rf71). Entries $\sim\mathcal N(0,1/9)$, fixed seed 7.
- Pooled by masked max and mean, giving 18 or 40 features.
- One more feature: $\tanh(\boldsymbol\omega^\top\tilde{\mathbf f}^{A})$, with $\boldsymbol\omega\sim\mathcal N(0,1/30)$.
- **Rationale:** the random features have the **same aligned per-sentence access** as G-D, but use random rather than designed functions.

## 4. Per-sentence and global vectors (SET models)

| Group | Per-sentence features $\mathbf u_i$ | $d$ |
|---|---|---|
| raw | $p_{i,e},p_{i,x},p_{i,n},p_{i,u},\hat p_{i,e},\hat p_{i,x},\bar q_{i,e},\bar q_{i,u},\mathbb 1[k_i=0]$ | 9 |
| D | $\delta^e_i,\lvert\delta^e_i\rvert,\delta^x_i,D^+_i,D^-_i,J_i,W_i$ | 7 |
| Q | $\phi^{\min}_i,\phi^{x,\max}_i,\kappa_i,\kappa^x_i,c^{lex}_i,c^{num}_i,\mu_i,\omega_i,\rho^{len}_i$ | 9 |
| QD | $D^{+\phi}_i,D^{+\bar\phi}_i,D^{-\kappa}_i,D^{-\bar\kappa}_i$ | 4 |

**Global vector $\mathbf g$:** G-R (5), plus for B and C the terms $\Delta^{RS}_e,\Delta^{RC}_e,\Delta^{RS}_x,\Delta^{RC}_x,\sigma_L$ (5).

| SET model | $d_s$ | $d_g$ |
|---|---|---|
| SET-A | 9 | 5 |
| SET-B | 16 | 10 |
| SET-C-noD | 18 | 5 |
| SET-C | 29 | 10 |

**Missing per-sentence values** (when $m_i=0$):
- $\hat p_{i,\cdot}\leftarrow p_{i,\cdot}$ (the claim-implied verdict defaults to the sentence verdict);
- $\bar q\leftarrow p$;
- D features ← 0;
- Q features ← fit-split means;
- the indicator $\mathbb 1[k_i=0]=1$.

## 5. Padding, masking and example shapes

**Batching rules:**
- Responses are padded to $n_{\max}$, the largest $n$ in the batch, and capped at $n_{\text{cap}}=64$. The train maximum was 55 with the naive splitter. Responses with more sentences keep their first 64 sentences, and this is flagged and counted.
- Padding rows are zeros, with $m'_i=0$ (Eq. 30).
- Pooled models need no padding, because pooling is done before batching.

**Example shapes (V1):**

| Response | $n$ | $k$ | $N_c$ | $K$ | `P_sent` | `P_claim` | SET input `U` | Pooled $\mathbf f^C$ |
|---|---|---|---|---|---|---|---|---|
| Short QA | 2 | [2,1] | 3 | 1 | [2,1,3] | [3,1,3] | [1, n_max, 29] | [1, 71] |
| Typical Summary | 6 | [3,2,2,3,1,2] | 13 | 4 | [6,4,3] | [13,4,3] | [1, n_max, 29] | [1, 71] |
| Data2txt with 1 failed extraction | 9 | [2,3,0,2,2,1,3,2,2] | 17 | 3 | [9,3,3] | [17,3,3] | Row 3 has $m=1$, indicator 1, D = 0 | [1, 71] |
| All extractions failed | 3 | [0,0,0] | 0 | 2 | [3,2,3] | [0,2,3] | Every row has its indicator = 1 | `z0` = 1; C/D/Q pools = fit-means |

A **batch of 128 responses** for SET-C has `U: [128, n_max ≤ 64, 29]`, `mask: [128, n_max]`, `G: [128, 10]` and output `z: [128]`, `t: [128, n_max]`. For MLP-C the input is `F: [128, 71]`.

## 6. V2 variant (2-way checker)

With V2, $x$ and $n$ do not exist, and $u$ is the binary entropy. The groups lose the $x$- and $n$-based features:

| Group | V1 size | V2 size | Removed for V2 |
|---|---|---|---|
| G-R | 5 | 3 | `r_x`, `r_n` |
| G-S | 12 | 7 | x and n features, `s_share_x_gt_.5` |
| G-C | 13 | 8 | the same |
| G-D | 19 | 15 | δˣ (2), `DRS_x`, `DRC_x` (J becomes the Bernoulli JS) |
| G-Q | 14 | 14 | unchanged, because it is always computed with **V1** |
| G-QD | 8 | 8 | unchanged |

**Totals for V2:** A = 18, B = 33, C-noD = 32, C = 55. Capacity matching follows the same rule ([fusion_model_architecture.md](fusion_model_architecture.md) §3), so the parameter counts are recomputed at configuration time.

**Note:** the Q features use V1 even in the V2 runs. This shared component is reported as a limitation.

## 7. Length and count bias controls

- **No raw count features enter any model:** $n$, $N_c$ and response length are excluded. Only means, extremes, shares and ratios are used.
- Max and min pools still correlate with length. Mitigations:
  - E1 runs a length-stratified evaluation;
  - a **sensitivity run** adds $\log(1+n)$ to *every* model equally.
- $z_0$ and $\rho^{len}$ are normalized quantities, not counts.
