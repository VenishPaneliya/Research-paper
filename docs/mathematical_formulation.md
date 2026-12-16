# Mathematical Formulation

**Stage 4 deliverable.** This document gives the complete transformation from raw text to a calibrated hallucination probability. All equations are numbered. It **supersedes** the Stage 2 and Stage 3 formulations where they differ, and every change is listed in §10. **Nothing here has been implemented or measured.**

## 1. Notation

| Symbol | Meaning | Type / range |
|---|---|---|
| $C$ | Supporting context (raw, task-specific form) | text |
| $\tilde C$ | Linearized context (plain text) | text |
| $Q$ | Question (QA task only; otherwise $\varnothing$) | text |
| $R$ | LLM response | text |
| $\tau$ | Task $\in\{\text{QA},\text{D2T},\text{SUM}\}$ | categorical |
| $\sigma(\cdot)$ | Sentence segmenter (pinned) | function |
| $s_i$ | $i$-th response sentence, $i=1..n$ | text with character offsets $[b_i, e_i)$ |
| $A_i=\{a_{i1},\dots,a_{ik_i}\}$ | Atomic claims extracted from $s_i$ | text set, $k_i\ge 0$ |
| $\pi(a_{ij})=i$ | Parent map from a claim to its sentence | index |
| $m_i=\mathbb 1[k_i\ge1]$ | Claim-availability mask | {0,1} |
| $P_i$ | Permitted context for $s_i$: $Q$ (QA only) $\oplus\, s_{i-1}\oplus s_i$ | text |
| $c_1..c_K$ | Context chunks | text, at most $T_c$ tokens each |
| $W_1..W_{m_R}$ | Response windows (response-level hypotheses) | text, at most $T_h$ tokens each |
| $f^{(1)}$ | V1: 3-way NLI adapter, giving $(P_E,P_N,P_X)$ | $\Delta^2$ |
| $f^{(2)}$ | V2: 2-way grounded checker adapter, giving $P_{\text{sup}}$ | $[0,1]$ |
| $e(h),x(h),n(h),u(h)$ | Chunk-aggregated support, contradiction, neutral and uncertainty for hypothesis $h$ | $[0,1]$ |
| $\mathbf r,\ \mathbf p_i,\ \mathbf q_{ij}$ | Level score vectors $(e,x,n,u)$ for the response, sentence $i$ and claim $ij$ | $[0,1]^4$ |
| $\hat p_{i,e},\hat p_{i,x}$ | Claim-implied sentence support and contradiction | $[0,1]$ |
| $\ell(\cdot)$ | Clipped logit | $[-9.21, 9.21]$ |
| $\phi_{ij},\phi^x_{ij}$ | Claim faithfulness (entailment, contradiction) w.r.t. $P_i$ | $[0,1]$ |
| $\kappa_i,\kappa^x_i$ | NLI coverage (entailment, contradiction) of $s_i$ by $A_i$ | $[0,1]$ |
| $c^{lex}_i, c^{num}_i$ | Lexical and numeric coverage | $[0,1]$ |
| $\mu_i,\omega_i$ | Qualifier-mismatch flag and unresolved-reference flag | {0,1} |
| $\rho^{len}_i$ | Claim/sentence length ratio | $[0,5]$ |
| $\delta^e_i,\delta^x_i,D^\pm_i,J_i,W_i$ | Sentence–claim disagreement features | see §5 |
| $\Delta^{RS}_\cdot,\Delta^{RC}_\cdot,\sigma_L$ | Response-level disagreement features | see §5 |
| $\mathbf f^{M}$ | Pooled feature vector for model $M$ | $\mathbb R^{F_M}$ |
| $\mathbf u_i,\mathbf g$ | Per-sentence and global vectors (SET model) | $\mathbb R^{d_s},\mathbb R^{d_g}$ |
| $z$ | Uncalibrated hallucination logit | $\mathbb R$ |
| $\eta,\ \eta^{cal}$ | Uncalibrated and calibrated hallucination probability | $[0,1]$ |
| $Y_R, Y_{s_i}$ | Gold response and sentence labels (1 = hallucinated) | {0,1} |

## 2. Input processing

**Context linearization.** $\mathrm{Lin}_\tau$ is deterministic ([evidence_processing_architecture.md](evidence_processing_architecture.md) §2):

$$\tilde C = \mathrm{Lin}_\tau(C),\qquad \mathrm{Lin}_{\text{SUM}}=\text{id},\quad \mathrm{Lin}_{\text{QA}}(C)=\text{passages},\quad \mathrm{Lin}_{\text{D2T}}=\text{template} \tag{1}$$

The QA question $Q$ is **not** part of the evidence. It is used only for claim decontextualization and in $P_i$ (Eq. 4).

**Segmentation and claims:**

$$(s_1,\dots,s_n)=\sigma(R),\qquad A_i=\mathrm{Extract}_\theta(R, i, Q),\qquad k_i=|A_i|,\quad m_i=\mathbb 1[k_i\ge 1] \tag{2}$$

$\mathrm{Extract}_\theta$ is a frozen LLM with greedy decoding ([claim_extraction_architecture.md](claim_extraction_architecture.md)). Every claim satisfies $\pi(a_{ij})=i$.

**Chunks and windows.** Both are packed greedily from whole sentences (Eq. 3). $\mathrm{tok}_1$ is the V1 tokenizer, with $T_c=256$ and $T_h=240$. There is a one-sentence overlap between consecutive chunks.

$$\{c_k\}_{k=1}^{K}=\mathrm{Pack}\big(\sigma(\tilde C);T_c\big),\qquad \{W_w\}_{w=1}^{m_R}=\mathrm{Pack}\big((s_1..s_n);T_h\big) \tag{3}$$

**Permitted context** for decomposition-quality checks:

$$P_i = [\,Q\,]_{\tau=\text{QA}}\ \oplus\ s_{i-1}\ \oplus\ s_i \tag{4}$$

## 3. Frozen verification

**Adapters** (verifier-specific; [verification_architecture.md](verification_architecture.md)):

$$f^{(1)}(c,h)=\big(P_E,P_N,P_X\big)=\mathrm{softmax}\big(\mathrm{NLI}_1(\text{premise}=c,\ \text{hypothesis}=h)\big)\ \text{mapped by } \texttt{id2label} \tag{5}$$

$$f^{(2)}(c,h)=P_{\text{sup}}(c,h)\quad\text{(MiniCheck adapter; 2-way; no separate contradiction)} \tag{6}$$

**Chunk aggregation** (exhaustive over all $K$ chunks). The decisive chunk is the one with the most confident non-neutral verdict:

$$e(h)=\max_k P_E(c_k,h),\quad x(h)=\max_k P_X(c_k,h),\quad k^*(h)=\arg\max_k \max\{P_E,P_X\}(c_k,h) \tag{7}$$

$$n(h)=P_N(c_{k^*},h),\qquad u(h)=-\tfrac{1}{\log 3}\sum_{y\in\{E,N,X\}}P_y(c_{k^*},h)\log P_y(c_{k^*},h) \tag{8}$$

For V2: $e(h)=\max_k P_{\text{sup}}(c_k,h)$, $u(h)=H_2\big(P_{\text{sup}}(c_{k^*},h)\big)$ (binary entropy), and $x$ and $n$ are undefined.

**Level scores.** A response is supported only if every window is supported, so its support is the minimum over windows:

$$\mathbf r=\big(r_e,r_x,r_n,r_u\big)=\Big(\min_w e(W_w),\ \max_w x(W_w),\ \tfrac1{m_R}\textstyle\sum_w n(W_w),\ \max_w u(W_w)\Big),\quad \text{trunc}_R=\mathbb 1[m_R>1] \tag{9}$$

$$\mathbf p_i=(e,x,n,u)(s_i),\qquad \mathbf q_{ij}=(e,x,n,u)(a_{ij}) \tag{10}$$

**Clipped logit** (label-free normalization; replaces the Stage 3 per-level temperature, see §10):

$$\ell(p)=\log\frac{\bar p}{1-\bar p},\qquad \bar p=\min\{\max\{p,\varepsilon\},1-\varepsilon\},\quad \varepsilon=10^{-4} \tag{11}$$

## 4. Decomposition quality (independently computed; V1 only)

$$\phi_{ij}=P^{(1)}_E(P_i,\ a_{ij}),\qquad \phi^x_{ij}=P^{(1)}_X(P_i,\ a_{ij}) \tag{12}$$

$$\kappa_i=P^{(1)}_E\big(a_{i1}\oplus\cdots\oplus a_{ik_i},\ s_i\big),\qquad \kappa^x_i=P^{(1)}_X\big(a_{i1}\oplus\cdots\oplus a_{ik_i},\ s_i\big) \tag{13}$$

The following signals are **not** computed by NLI; they reduce the errors that would otherwise be shared with the verifier. $\mathrm{Lex}(\cdot)$ is the set of lemmatized content tokens (NOUN, PROPN, VERB, ADJ, NUM, plus negation particles). $\mathrm{Num}(\cdot)$ is the set of canonicalized numerals and dates. $\mathrm{Qual}(\cdot)$ is the set of qualifier lexemes, drawn from a frozen lexicon of negation, modal, hedge and quantifier words.

$$c^{lex}_i=\frac{|\mathrm{Lex}(s_i)\cap\mathrm{Lex}(A_i)|}{\max(1,|\mathrm{Lex}(s_i)|)},\qquad c^{num}_i=\begin{cases}\frac{|\mathrm{Num}(s_i)\cap\mathrm{Num}(A_i)|}{|\mathrm{Num}(s_i)|} & |\mathrm{Num}(s_i)|>0\\ 1&\text{otherwise}\end{cases} \tag{14}$$

$$\mu_i=\mathbb 1\big[\mathrm{Qual}(s_i)\ \triangle\ \textstyle\bigcup_j\mathrm{Qual}(a_{ij})\neq\varnothing\big],\qquad \omega_i=\max_j\mathbb 1\big[a_{ij}\text{ contains an unresolved pronoun or demonstrative}\big] \tag{15}$$

$$\rho^{len}_i=\min\Big\{5,\ \frac{\sum_j|\mathrm{tok}_1(a_{ij})|}{|\mathrm{tok}_1(s_i)|}\Big\},\qquad \phi^{\min}_i=\min_j\phi_{ij},\qquad \phi^{x,\max}_i=\max_j\phi^x_{ij} \tag{16}$$

## 5. Disagreement (deterministic transforms of level scores)

**Claim-implied sentence verdict** ("weakest link", following assumption A3 of the formal problem definition):

$$\hat p_{i,e}=\min_j q_{ij,e},\qquad \hat p_{i,x}=\max_j q_{ij,x}\qquad (m_i=1) \tag{17}$$

**Sentence–claim disagreement:**

$$\delta^e_i=\ell(p_{i,e})-\ell(\hat p_{i,e}),\qquad \delta^x_i=\ell(\hat p_{i,x})-\ell(p_{i,x}) \tag{18}$$

$$D^+_i=p_{i,e}\,(1-\hat p_{i,e}),\qquad D^-_i=(1-p_{i,e})\,\hat p_{i,e} \tag{19}$$

$$J_i=\mathrm{JS}_2\big(\boldsymbol\pi_i\,\|\,\hat{\boldsymbol\pi}_i\big),\quad \boldsymbol\pi_i\propto(p_{i,e},p_{i,n},p_{i,x})+\varepsilon,\quad \hat{\boldsymbol\pi}_i\propto\big(\hat p_{i,e},\ \max\{0,1-\hat p_{i,e}-\hat p_{i,x}\},\ \hat p_{i,x}\big)+\varepsilon \tag{20}$$

**Within-sentence claim disagreement:**

$$W_i=\max_j q_{ij,e}-\min_j q_{ij,e}\quad(=0\text{ if }k_i\le1) \tag{21}$$

**Response–sentence and response–claim disagreement, and level dispersion:**

$$\Delta^{RS}_e=\ell(r_e)-\ell(\min_i p_{i,e}),\quad \Delta^{RC}_e=\ell(r_e)-\ell(\min_{i,j}q_{ij,e}),\quad \Delta^{RS}_x=\ell(\max_i p_{i,x})-\ell(r_x),\quad \Delta^{RC}_x=\ell(\max_{i,j}q_{ij,x})-\ell(r_x) \tag{22}$$

$$\sigma_L=\mathrm{std}\Big(r_e,\ \tfrac1n\textstyle\sum_i p_{i,e},\ \tfrac1{\sum k_i}\sum_{i,j}q_{ij,e}\Big) \tag{23}$$

**Reliability-conditioned disagreement.** These are interactions between disagreement and decomposition quality, and they are given to Model C only:

$$D^{+\phi}_i=D^+_i\,\phi^{\min}_i,\quad D^{+\bar\phi}_i=D^+_i(1-\phi^{\min}_i),\quad D^{-\kappa}_i=D^-_i\,\kappa_i,\quad D^{-\bar\kappa}_i=D^-_i(1-\kappa_i) \tag{24}$$

**Information note.** Eqs. 17–23 are deterministic functions of $(\mathbf r,\mathbf p,\mathbf q,\pi)$. They add **no** information in the Shannon sense, only *inductive bias* (Section 4 of [disagreement_feature_specification.md](disagreement_feature_specification.md)). Eqs. 12–16 require **additional observations** (extra verifier calls or lexical analysis), so they can add information. Eq. 24 mixes both kinds.

## 6. Hierarchical aggregation

**Masked pooling.** For a per-sentence quantity $v_i$ and mask $m_i$:

$$\overline{v}=\frac{\sum_i m_iv_i}{\sum_i m_i},\quad v^{\max}=\max_{i:m_i=1}v_i,\quad v^{\min}=\min_{i:m_i=1}v_i,\quad v^{\text{top2}}=\text{mean of the 2 largest},\quad \mathrm{sd}(v) \tag{25}$$

**Empty-mask rule.** If $\sum_i m_i=0$, every pooled claim, disagreement and quality feature is set to its **fit-split mean**, and the indicator $z_0=1$. Sentence-level pools use all $n$ sentences, because sentence scores always exist.

**Feature vectors** (the groups are defined in [tensor_and_feature_specification.md](tensor_and_feature_specification.md)):

$$\mathbf f^{A}=[\mathbf g^{R};\mathbf g^{S};\mathbf g^{C}]\in\mathbb R^{30},\quad \mathbf f^{B}=[\mathbf f^A;\mathbf g^{D}]\in\mathbb R^{49},\quad \mathbf f^{C\text{-noD}}=[\mathbf f^A;\mathbf g^{Q}]\in\mathbb R^{44},\quad \mathbf f^{C}=[\mathbf f^B;\mathbf g^{Q};\mathbf g^{QD}]\in\mathbb R^{71} \tag{26}$$

**Standardization** uses the fit-split mean $\boldsymbol\mu$ and standard deviation $\boldsymbol s$ (with $s_d$ floored at $10^{-6}$):

$$\tilde{\mathbf f}=(\mathbf f-\boldsymbol\mu)\oslash\boldsymbol s \tag{27}$$

## 7. Fusion

$$\text{LR:}\quad z=\mathbf w^\top\tilde{\mathbf f}+b \tag{28}$$

$$\text{MLP-s:}\quad z=\mathbf w_2^\top\,\mathrm{Dropout}_p\big(\mathrm{ReLU}(\mathbf W_1\tilde{\mathbf f}+\mathbf b_1)\big)+b_2,\qquad \mathbf W_1\in\mathbb R^{H\times F} \tag{29}$$

$$\text{SET:}\quad \mathbf h_i=\mathrm{ReLU}(\mathbf W_s\tilde{\mathbf u}_i+\mathbf b_s),\quad t_i=\mathbf w_t^\top\mathbf h_i+b_t,\quad \alpha_i=\frac{m'_i\exp(\mathbf w_a^\top\mathbf h_i)}{\sum_j m'_j\exp(\mathbf w_a^\top\mathbf h_j)} \tag{30}$$

$$z=\mathbf w_o^\top\big[\textstyle\sum_i\alpha_i\mathbf h_i\ ;\ \max_{i:m'_i=1}t_i\ ;\ \tilde{\mathbf g}\big]+b_o \tag{31}$$

In the SET model, $m'_i=1$ for every real sentence. Padding rows have $m'_i=0$. Each $t_i$ is a sentence-level hallucination logit.

**Model D** (optional reliability-gated fusion):

$$g_i=\sigma\big(\mathbf w_g^\top[\phi^{\min}_i,\kappa_i,\omega_i,\mu_i,J_i]+b_g\big),\quad \bar p_i=g_i\,\hat p_{i,e}+(1-g_i)\,p_{i,e},\quad z=\mathbf w^\top[\min_i\bar p_i,\ \overline{\bar p},\ \max_i p_{i,x},\ \max_i\hat p_{i,x};\ \mathbf g^R]+b \tag{32}$$

**Uncalibrated probability:**

$$\eta=\sigma(z)=\frac{1}{1+e^{-z}} \tag{33}$$

## 8. Training and calibration

**Labels** (deterministic from RAGTruth spans; [training_objective_and_optimization.md](training_objective_and_optimization.md) §1):

$$Y_R=\mathbb 1\big[|\text{spans}(R)|>0\big],\qquad Y_{s_i}=\mathbb 1\big[\exists\,\text{span }[a,b):\ [a,b)\cap[b_i,e_i)\neq\varnothing\big] \tag{34}$$

**Loss** (unweighted BCE plus decoupled weight decay; the SET model adds a sentence term):

$$\mathcal L=-\frac1N\sum_{r=1}^N\Big[Y_r\log\eta_r+(1-Y_r)\log(1-\eta_r)\Big]\ +\ \lambda_s\,\frac{1}{\sum m'}\sum_{r,i}m'_{ri}\,\mathrm{BCE}\big(\sigma(t_{ri}),Y_{s_{ri}}\big) \tag{35}$$

**Calibration** is fitted on the cal split. The primary method is Platt scaling; temperature scaling is secondary:

$$\eta^{cal}=\sigma(a\,z+b),\qquad (a,b)=\arg\min_{a,b}\ \mathrm{NLL}_{\text{cal}}\big(\sigma(az+b),Y\big) \tag{36}$$

$$\eta^{temp}=\sigma(z/T),\qquad T=\arg\min_{T>0}\mathrm{NLL}_{\text{cal}} \tag{37}$$

**Decision threshold** (chosen on dev, using calibrated dev predictions):

$$\hat Y=\mathbb 1\big[\eta^{cal}\ge\theta^*\big],\qquad \theta^*=\arg\max_{\theta\in\{0.01,\dots,0.99\}}\mathrm{MCC}_{\text{dev}}(\theta) \tag{38}$$

## 9. The complete map

$$(C,Q,R)\xrightarrow{(1)\text{–}(4)}\big(\tilde C,\{s_i\},\{A_i\},\{c_k\},\{W_w\},\{P_i\}\big)\xrightarrow{(5)\text{–}(10)}\big(\mathbf r,\{\mathbf p_i\},\{\mathbf q_{ij}\}\big)\xrightarrow{(12)\text{–}(24)}\text{per-sentence features}\xrightarrow{(25)\text{–}(27)}\tilde{\mathbf f}\xrightarrow{(28)\text{–}(33)}\eta\xrightarrow{(36)}\eta^{cal}\xrightarrow{(38)}\hat Y$$

## 10. Changes from Stage 3 (documented, not silent)

| # | Stage 3 | Stage 4 | Reason |
|---|---|---|---|
| 1 | Per-level **temperature** fitted on the fit split | **Label-free clipped logit** (Eq. 11), plus z-scoring of all features (Eq. 27) | Claims have **no labels**, so a claim-level temperature cannot be fitted. The clipped logit spreads saturated probabilities without labels. |
| 2 | $n=1-\max(e,x)$ | $n$ and $u$ taken from the **decisive chunk** (Eqs. 7–8) | Gives a proper distribution for entropy and JS |
| 3 | Response truncated if too long | **Response windows**, with min over windows for support (Eq. 9) | Exact logical semantics; no silent truncation |
| 4 | Q signals mostly NLI-based | Adds **lexical, numeric and qualifier signals** (Eqs. 14–15) | Reduces errors shared with the verifier ([stage4_critical_review.md](stage4_critical_review.md)) |
| 5 | Calibrator chosen on dev among three | **Platt as the fixed primary**; temperature, isotonic and none as pre-declared secondary comparisons | Removes a selection step; Platt handles both scale and bias |
| 6 | Annotation pilot drawn from test | **Pilot drawn from the dev split** | Pilot results inform design choices, so they must not come from test ([stage4_critical_review.md](stage4_critical_review.md) R-4) |
