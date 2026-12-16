# Proposed Methodology

**Stage 3 deliverable: conceptual design.** Stage 4 finalizes the architecture. Nothing here has been implemented or run.

## 1. Conceptual architecture

```
 ┌──────────── INPUT ─────────────┐
 │ Context C   +   LLM response R │
 └──────────────┬─────────────────┘
                │
   [1] Sentence segmentation (spaCy, pinned) ─────────────► s_1 … s_n
                │
   [2] Atomic claim extraction (Qwen3-4B-Instruct, greedy, CACHED) ─► A_i = {a_i1 … a_ik}
                │                                                     (parent map a_ij → s_i)
   [3] Evidence selection: context → overlapping chunks c_1 … c_k (max over chunks)
                │
   [4] FROZEN verification (V1 3-way NLI; V2 grounded checker), CACHED
        ├─ response level  : (e,x)(R)
        ├─ sentence level  : (e,x)(s_i)
        └─ claim level     : (e,x)(a_ij)
                │
   [5] Per-level score normalization (temperature per level, fitted on the fit split)
                │
   [6] Decomposition-quality assessment (V1 used inside the response; no context)
        φ_ij  : sentence ⊨ claim?   κ_i : claims ⊨ sentence?   ω, μ flags, structure
                │
   [7] Cross-granularity disagreement modelling
        δ_i, D+_i, D−_i, J_i (sentence ↔ claims);  Δ^RS, Δ^RC (response ↔ lower levels)
                │
   [8] Learnable evidence fusion (A / B / C / D;  LR · MLP-s · SET;  < 10k parameters)
                │
   [9] Confidence calibration (temperature / Platt / isotonic, fitted on the cal split)
                │
  [10] Output: P(hallucinated | C,R)   (+ sentence probabilities from SET)
              + diagnostics (which level / which cause pattern triggered the decision)
```

The frozen parts, steps [1]–[4] and [6], run **once** and are cached. Only steps [5], [8] and [9] are trained, all on CPU-scale data.

## 2. Components

| # | Component | Purpose | Inputs → Outputs | Scientific justification | Limitations |
|---|---|---|---|---|---|
| 1 | **Sentence segmentation** | Defines the sentence level and the span-to-sentence label projection | $R$ → $(s_1,\dots,s_n)$ with character offsets | Needed for sentence verification and labels. A pinned splitter makes projection deterministic ([dataset_feasibility_analysis.md](dataset_feasibility_analysis.md) §2) | 6.9% of RAGTruth spans cross naive sentence boundaries. Data2txt list formatting needs extra rules. |
| 2 | **Claim extraction** | Defines the claim level | $(R, s_i)$ → $A_i$, as a JSON list | Fine-grained verification localizes partial errors (FActScore, WiCE) | Small models extract claims imperfectly (CoRefact F1 < 0.5). Errors are **measured**, not assumed away (steps 6, E12, E13). |
| 3 | **Evidence selection** | Fits context and hypothesis within the 512-token limit | $C$ → chunks (about 350 tokens, stride 300; response-level chunk length shrinks with response length). **Data2txt contexts are structured JSON.** They are linearized with a fixed, versioned template (for example "Business name: …; Rating: …; Review 1: …") before chunking, because the NLI models were trained on natural prose; added after the reviewer simulation. | Chunk-max is standard (AlignScore, MiniCheck). Contexts are short (train mean about 380 words), so retrieval is unnecessary. | Multi-hop evidence that spans chunks can be missed (T6). The response-level input may be truncated (T10, flagged). |
| 4 | **Frozen verification** | Scores at each level | (chunk, hypothesis) → $(P_E, P_N, P_X)$ for V1, $P_{sup}$ for V2; max over chunks | Frozen backbones isolate the effect of fusion from model strength (isolation principle) | Errors are correlated across levels (same model). Mitigated by the V2 replication. |
| 5 | **Per-level normalization** | Makes level scores comparable before differences are taken | Raw logits → $\tilde e, \tilde x$ | Verifier saturation is reported (AlignScore §3.2; MiniCheck §4.1) | Adds a fitted step; an ablation tests it (E8) |
| 6 | **Decomposition quality** | Estimates reliability of the claim level with no gold labels | $(s_i, A_i)$ → $\phi, \phi^x, \kappa, \omega, \mu$, structural statistics | Adds *new information* (not a function of the scores). Adapts DecompScore, DnDScore and DecMetrics as detection inputs. | NLI judging its own decomposition; crude lexicon flags. Validated against human error codes. |
| 7 | **Disagreement modelling** | Encodes where and how levels conflict | Level scores → δ, D±, J, Δ (pooled) | The central research question. The "no new information" concern is handled by design ([disagreement_modeling_strategy.md](disagreement_modeling_strategy.md) §4). | It is a deterministic transform, so it can only help through inductive bias or alignment |
| 8 | **Fusion** | Combines everything into one score | Feature vector (or per-sentence set) → logit | Fixed rules assume the finest level is always reliable and that claims are independent. Learning relaxes these assumptions. | Overfitting risk; controlled by low capacity, dev selection and transfer tests |
| 9 | **Calibration** | Makes probabilities reliable | Logit → $\hat\eta$ | Thresholding and downstream use need calibrated probabilities. No grounded 2026 competitor reports calibration. | Can degrade under shift (Ovadia et al. 2019); tested in E10 |
| 10 | **Prediction and diagnostics** | Final decision plus an explanation | $\hat\eta$, sentence probabilities, top contributing features | Interpretability for error analysis | Diagnostics are descriptive, not causal |

## 3. What is existing vs proposed

| Existing (credited) | Proposed (to be validated) |
|---|---|
| Sentence segmentation; LLM claim decomposition; chunk-max NLI verification; fixed aggregation rules; logistic, MLP and attention pooling; temperature, Platt and isotonic calibration | (i) The **cross-granularity disagreement features** and their pre-pooling alignment; (ii) **decomposition-reliability signals used as detection inputs**; (iii) the **factorial, capacity-controlled attribution design**; (iv) the **disagreement-cause taxonomy and annotated diagnostic subset** |

## 4. A concrete hallucination example

*This example is **invented for illustration**. All numbers are **hypothetical**, chosen to show the mechanics. They are **not model outputs or results**.*

**Context C (excerpt):**
> "Greenfield Bakery opened its first store in Leeds in 2011. The company now operates 14 stores and employs about 300 people. Its founder, Maria Costa, previously worked as a pastry chef in Lisbon."

**Response R:**
> s1: "Greenfield Bakery was founded by Maria Costa, a former pastry chef."
> s2: "It opened its first store in Leeds in 2011 and now runs 41 stores."
> s3: "The company may soon expand to Lisbon."

**Claims from step 2:**
- s1 → a11 "Greenfield Bakery was founded by Maria Costa"; a12 "Maria Costa was a pastry chef".
- s2 → a21 "Greenfield Bakery opened its first store in Leeds"; a22 "Greenfield Bakery opened its first store in 2011"; a23 "Greenfield Bakery runs 41 stores".
- s3 → a31 "Greenfield Bakery will expand to Lisbon". **The decomposer dropped "may soon", a qualifier loss (T5/D4).**

**Hypothetical scores (support $e$ / contradiction $x$):**

| Unit | e | x | Comment |
|---|---|---|---|
| R | 0.71 | 0.10 | The whole response "looks" supported, because of high lexical overlap (T9) |
| s1 | 0.93 | 0.02 | Supported |
| s2 | 0.78 | 0.12 | The sentence verifier is swayed by the correct date and city |
| a23 "runs 41 stores" | 0.03 | **0.91** | The claim level isolates the number swap (14 vs 41) |
| s3 | 0.20 | 0.05 | Hedged, so unsupported (N) |
| a31 "will expand to Lisbon" | 0.04 | 0.30 | Lost hedge: a stronger, unsupported claim |

**Features (hypothetical):**
- **s2:**
  - $\hat p_{2,e} = \min(0.95, 0.94, 0.03) = 0.03$, so $\delta^e_2 = 0.78-0.03 = +0.75$ and $D^+_2$ is high.
  - $\delta^x_2 = 0.91 - 0.12 = 0.79$.
  - φ(a23) is high (the sentence does say 41) and κ is high.
  - **Pattern:** a confident claim contradiction plus a faithful decomposition. That matches **T1 (genuine partial hallucination)**.
- **s3:**
  - The sentence is N, the claim is N or weakly X, and the disagreement is small. But φ(a31) is low (the sentence does not entail the un-hedged claim) and the qualifier flag μ = 1.
  - **Pattern:** a **decomposition artefact (T5)**. The fusion should rely on the *sentence-level* N here, not on the claim's spurious contradiction.
- **Response:** $\Delta^{RS}_e = 0.71 - 0.20 = 0.51$ and $\Delta^{RC}_e = 0.71-0.03 = 0.68$. The response-level verifier is overly optimistic.

**What each method would do:**
- A **response-only** detector (0.71 support) would likely miss the error.
- A **claim-min / veto rule** catches s2, but also treats s3's lost-hedge artefact as a contradiction. That is right for the wrong reason, and on other responses it causes false positives.
- **Model C** sees the disagreement in s2 *together with* high faithfulness (trust the claim) and the low faithfulness and qualifier flag in s3 (distrust the claim). It outputs a high, calibrated hallucination probability, with diagnostics pointing to s2/a23.

*Whether models actually behave like this is exactly what H2 and E12 test.*
