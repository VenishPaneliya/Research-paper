# Fusion Model Architecture

**Stage 4 deliverable.** Parameter counts were computed by [notes/stage4_param_counts.py](notes/stage4_param_counts.py). They are exact for V1. For V2 the same matching rule is applied to the V2 feature sizes. **No model has been trained.**

## 1. Design principle

Use the **simplest learners that can test H1–H3**:
- **LR:** linear, and therefore interpretable.
- **MLP-s:** one hidden layer, enough to form non-linear interactions.
- **SET:** a per-sentence MLP with attention pooling. This is the **only** model that sees per-sentence *aligned* raw scores. It answers the question "could a network learn the disagreement features itself?"

There are no transformers or graph networks. The attention in SET is a single linear scoring vector, used for masked pooling over a variable number of sentences. It is not a self-attention block.

## 2. Models and inputs (V1)

| Model | Feature groups | $F$ (pooled) | Role |
|---|---|---|---|
| **A** | G-R, G-S, G-C | 30 | Conventional learned fusion |
| **A-al** | A + G-AL | 34 | Alignment without difference transforms |
| **A-rf49** | A + G-RF(19) | 49 | Random aligned features, same count as B |
| **B** | A + G-D | 49 | Disagreement-aware |
| **B-shuf** | A + G-D computed with **shuffled parent maps** | 49 | Is parent–child structure necessary? |
| **C-noD** | A + G-Q | 44 | Quality only (the factorial cell) |
| **A-rf71** | A + G-RF(41) | 71 | Random aligned features, same count as C |
| **C** | A + G-D + G-Q + G-QD | 71 | **Primary proposed model** |
| **D** (optional) | Eq. 32 | — | Reliability-gated fusion |
| **M0** | Level scores | — | Fixed rules ([experimental_design.md](experimental_design.md) E4) |

**B-shuf procedure.** Within each response with $n\ge2$, draw a random permutation $\psi$ of the sentence indices, using a seed fixed per response. Assign the claim set $A_{\psi(i)}$ to sentence $s_i$, then recompute Eqs. 17–24. The G-R, G-S and G-C features are unchanged, and only the pairing is destroyed. Responses with $n=1$ cannot be shuffled; their share is reported.

## 3. Learners, layer dimensions and exact parameter counts

**LR:** $z=\mathbf w^\top\tilde{\mathbf f}+b$, with $F+1$ parameters.

**MLP-s:**
- Layers: Linear($F$→$H$) → ReLU → Dropout($p$) → Linear($H$→1).
- Parameters: $H(F+2)+1$.
- **Capacity target:** $P^\star = 2{,}337$, the size of C with $H=32$. For every other model, $H$ is the integer closest to the target.
- **MLP-s×4** uses the target $4P^\star\approx 9{,}348$.

| Model | $F$ | LR params | $H$ (matched) | MLP-s params | Deviation from $P^\star$ | $H$ (×4) | MLP-s×4 params |
|---|---|---|---|---|---|---|---|
| A | 30 | 31 | 73 | 2,337 | 0.00% | 292 | 9,345 |
| A-al | 34 | 35 | 65 | 2,341 | +0.17% | 260 | 9,361 |
| A-rf49 | 49 | 50 | 46 | 2,347 | +0.43% | 183 | 9,334 |
| B | 49 | 50 | 46 | 2,347 | +0.43% | 183 | 9,334 |
| B-shuf | 49 | 50 | 46 | 2,347 | +0.43% | 183 | 9,334 |
| C-noD | 44 | 45 | 51 | 2,347 | +0.43% | 203 | 9,339 |
| A-rf71 | 71 | 72 | 32 | 2,337 | 0.00% | 128 | 9,345 |
| **C** | 71 | 72 | **32** | **2,337** | 0.00% | 128 | 9,345 |

**SET:**
- Per-sentence encoder Linear($d_s$→$H$) + ReLU.
- Sentence head Linear($H$→1).
- Attention scoring vector $\mathbf w_a\in\mathbb R^H$.
- Output Linear($H+1+d_g$→1).
- Parameters: $H(d_s+4)+d_g+3$. Target: SET-C with $H=16$, which gives 541.

| SET model | $d_s$ | $d_g$ | $H$ | Params | Deviation |
|---|---|---|---|---|---|
| SET-A | 9 | 5 | 41 | 541 | 0.00% |
| SET-B | 16 | 10 | 26 | 533 | −1.48% |
| SET-C-noD | 18 | 5 | 24 | 536 | −0.92% |
| **SET-C** | 29 | 10 | 16 | 541 | 0.00% |

**Model D:** gate weights (5) and bias (1), plus response LR weights (9) and bias (1), for **16** parameters in total.

**Every model has fewer than 10,000 trainable parameters.** The largest is the MLP-s×4 control at 9,361.

**Non-trainable state** (fitted, not learned by gradient):
- the standardization statistics ($2F$ values, from the fit split);
- the Platt parameters (2);
- the fixed random projection matrices for the A-rf models.

## 4. Initialization, normalization and regularization

- **Inputs:** standardized (Eq. 27). No batch or layer normalization is used, since the models are tiny and the inputs are already standardized.
- **Initialization:**
  - Hidden layers: PyTorch default (Kaiming-uniform).
  - Output bias initialized to $\mathrm{logit}(\bar Y_{\text{fit}})$, the prevalence of the fit split. This speeds up convergence and does not affect calibration after training.
  - SET attention vector $\mathbf w_a$ initialized to zero, so pooling starts as a mean.
- **Dropout:** $p\in\{0,0.1,0.2\}$, selected on dev. Justification: with roughly 10k training responses and 2.3k parameters, mild dropout may help. Dropout 0 is always a candidate.
- **Weight decay:** decoupled (AdamW), with $\lambda_{wd}\in\{0,10^{-4},10^{-3},10^{-2}\}$.
- **LR:** an ℓ2 penalty $\frac{1}{2C}\lVert\mathbf w\rVert^2$, with $C\in\{10^{-4},10^{-3.5},\dots,10^{2}\}$ (13 values).

## 5. Loss

Unweighted binary cross-entropy (Eq. 35). SET adds the sentence term with $\lambda_s\in\{0,0.5,1\}$. Details are in [training_objective_and_optimization.md](training_objective_and_optimization.md).

## 6. Complexity

| Model | Forward FLOPs per response | Notes |
|---|---|---|
| LR | about $2F$ | Negligible |
| MLP-s | about $2H(F+1)$, about 4.7k for C | Negligible |
| SET | about $2n\,H(d_s+2)+2(H+1+d_g)$, about 6.4k for SET-C at $n=10$ | Negligible |

**Training cost:** about 10.6k fit responses × 300 epochs at most, in milliseconds per epoch on CPU (a theoretical estimate). **The cost of the pipeline is dominated by the frozen components, not by fusion** ([computational_complexity_analysis.md](computational_complexity_analysis.md)).

## 7. Choosing the learner for the proposed model (dev data only)

**Rule L\***, applied before any test evaluation:
1. Train **C-LR** and **C-MLP-s** with the full tuning budget. Compute **seed-averaged dev AUPRC**.
2. If AUPRC(C-MLP) − AUPRC(C-LR) ≥ 0.02 (the SESOI) **and** NLL(C-MLP) ≤ NLL(C-LR) on dev, set $L^\star$ = MLP-s. Otherwise set $L^\star$ = LR, which is the simpler model.
3. $L^\star$ is used for **every** model in the confirmatory comparisons P1–P3 (A, B, C and the single-level learned baselines).
   - If $L^\star$ = LR, parameter matching is impossible, because LR has $F+1$ parameters. In that case the capacity control for P2 is **A-rf49-LR vs B-LR**, and the MLP-s results become a secondary robustness family.
4. The decision is logged in `PREREGISTRATION.md` with the dev numbers.

**SET** is reported as the key *secondary* test of the "a network can learn it" objection (SET-A vs SET-B), and as the sentence-level model. It is not part of P1–P4.

## 8. What each comparison isolates (summary)

| Comparison | Isolates |
|---|---|
| A vs best single level | Value of combining levels (H1, P1) |
| **B vs A** (matched) | Disagreement features, at equal capacity (H2a, P2) |
| B vs A-rf49 | Designed vs random aligned functions |
| B vs A-al | Difference transform vs alignment alone |
| B vs B-shuf | Necessity of correct parent–child pairing |
| A×4 vs B | Whether extra capacity replaces disagreement features |
| SET-B vs SET-A | Whether a per-sentence network learns disagreement itself |
| C vs B; C-noD vs A; interaction | New decomposition information (H2c) |
| C vs A-rf71 | Designed vs random features at C's size |
| Best learned vs best M0 | Learned vs fixed aggregation (H3, P3) |
