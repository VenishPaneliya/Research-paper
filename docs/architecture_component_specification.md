# Architecture Component Specification

**Stage 4 deliverable.** The **Status** column marks:
- **EXIST**: an established technique, reused and credited;
- **PROP**: a proposed methodological component, to be validated;
- **ADAPT**: an existing technique adapted to a new role.

Equations refer to [mathematical_formulation.md](mathematical_formulation.md), shapes to [tensor_and_feature_specification.md](tensor_and_feature_specification.md), and complexity to [computational_complexity_analysis.md](computational_complexity_analysis.md).

| # | Component | Status | Purpose | Input → output | Operation (eq.) | Shapes | Pretrained model | Trainable / frozen | Depends on | Complexity | Failure cases | Justification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Context linearization | EXIST (template) | Plain-text evidence | `source_info` → $\tilde C$ | Eq. 1 | text | — | None | Raw data | $O(\|C\|)$ CPU | Nested attributes; `None` values | NLI models are trained on prose; `None` → "not provided" |
| 2 | Sentence segmentation | EXIST | Sentence level; label projection | $R$ → $(s_i, b_i, e_i)$ | Alg. 2 | $n$ | spaCy `en_core_web_sm` 3.8.0 | Frozen | 1 | $O(\|R\|)$ CPU | Lists, abbreviations, truncated text | Parser-based segmentation; pinned rules |
| 3 | Atomic claim extraction | EXIST (VeriScore-style prompt) | Claim level | $(R,i,Q)$ → $A_i$ | Eq. 2, Alg. 3 | $k_i$ claims | Qwen3-4B-Instruct-2507 (Q4_K_M or official) | Frozen | 2 | $O(S)$ LLM calls (dominant cost) | Omissions, invented content, lost qualifiers, format errors | Best small open model in CoRefact; greedy decoding; grammar |
| 4 | Context chunking | EXIST | Fit the 512-token limit | $\tilde C$ → $\{c_k\}$; $R$ → $\{W_w\}$ | Eq. 3, Alg. 4 | $K$, $m_R$ | V1 tokenizer | — | 1, 2 | $O(\|\tilde C\|)$ | Evidence split across chunks (T6) | One shared chunking; one-sentence overlap |
| 5 | Evidence selection | EXIST | Choose premise chunks | $(h, \{c_k\})$ → $K(h)$ | Alg. 5 (exhaustive; BM25 cap at 16) | ≤ 16 | — (BM25 fallback) | — | 4 | $O(K)$ | Cap events (external data) | Contexts are short; retrieval would confound disagreement |
| 6 | Frozen verification V1 | EXIST | E/N/X per (chunk, hypothesis) | pairs → $[\cdot,K,3]$ | Eq. 5 | `P_*` | DeBERTa-v3-large NLI @ b3546ea | **Frozen** (435M) | 3, 4, 5 | $O(\text{pairs})$ GPU | Numbers, negation, long premises | Strong 3-way NLI; training data does not overlap our evaluation sets |
| 7 | Frozen verification V2 | EXIST | Support probability (replication) | pairs → $[\cdot,K]$ | Eq. 6 | `S_*` | MiniCheck-Flan-T5-L @ 96eafd0 | **Frozen** (about 783M) | 3, 4, 5 | $O(\text{pairs})$ GPU | Multi-sentence hypotheses outside its regime; fp16 overflow | Different architecture, so a real replication |
| 8 | Chunk aggregation | EXIST (max) / ADAPT (decisive chunk) | Hypothesis-level scores | $[\cdot,K,3]$ → $(e,x,n,u)$ | Eqs. 7–8 | [·,4] | — | None | 6/7 | $O(K)$ | Supported and contradicted in different chunks | Keeps E and X separate; proper distribution for entropy |
| 9 | Response / sentence / claim scores | EXIST | Three levels | → $\mathbf r,\mathbf p,\mathbf q$ | Eqs. 9–10 | [4], [n,4], [N_c,4] | — | None | 8 | $O(n+N_c)$ | Response windowing changes semantics slightly | Conjunctive semantics across windows |
| 10 | Per-level normalization | ADAPT | Comparable, de-saturated scales | $p$ → $\ell(p)$; z-score | Eqs. 11, 27 | scalar | — | None (fit-split statistics) | 9 | $O(1)$ | Clipping at ±9.21 | Label-free (claims have no labels) |
| 11 | Decomposition quality | **PROP** (as detection input); signals ADAPT | Reliability of the claim level | $(P_i,s_i,A_i)$ → $\phi,\phi^x,\kappa,\kappa^x,c^{lex},c^{num},\mu,\omega,\rho^{len}$ | Eqs. 12–16 | [n,9] | V1 + spaCy + lexicons | None | 2, 3, 6 | $O(N_c+n)$ short pairs | Shared NLI errors; weak on compositional content | NEW information not contained in the level scores |
| 12 | Disagreement modelling | **PROP** | Encode cross-level conflict | Level scores + $\pi$ → $\delta,D^\pm,J,W,\Delta,\sigma_L$ | Eqs. 17–23 | [n,7] + [5] | — | None | 9, 10 | $O(n+N_c)$ | Redundant with the scores; saturated inputs | Inductive bias and alignment; tested by controls |
| 13 | Reliability-conditioned disagreement | **PROP** | Separate genuine from artefactual conflict | → $D^{\pm,\phi/\kappa}$ | Eq. 24 | [n,4] | — | None | 11, 12 | $O(n)$ | Inherits φ and κ errors | Core of Model C (Examples A vs B) |
| 14 | Hierarchical aggregation | EXIST (masked pooling) | Fixed-size representation | per-sentence → $\mathbf f^M$ | Eqs. 25–27 | $F_M$ ∈ {30, 34, 44, 49, 71} | — | None | 9–13 | $O(n)$ | Empty masks; length correlation | Simple, length-normalized statistics |
| 15 | Learnable fusion | EXIST (LR, MLP, set pooling) | Combine evidence | $\tilde{\mathbf f}$ → $z$ | Eqs. 28–32 | scalar | — | **Trainable**: 31–9,361 params (C: 72 LR / 2,337 MLP / 541 SET) | 14 | Negligible | Overfitting; transfer | Lowest capacity that tests H1–H3 |
| 16 | Calibration | EXIST | Reliable probabilities | $z$ → $\eta^{cal}$ | Eq. 36 (Platt) | scalar | — | Fitted: 2 params (cal split) | 15 | Negligible | Shift degrades calibration | Handles both scale and bias |
| 17 | Prediction and diagnostics | EXIST (threshold) / PROP (pattern labels) | Decision and explanation | $\eta^{cal}$ → $\hat Y$ + JSON | Eq. 38, Alg. 14 | — | — | θ\* from dev | 16 | Negligible | Over-interpreting patterns as causes | Disclaimer; associations only |
