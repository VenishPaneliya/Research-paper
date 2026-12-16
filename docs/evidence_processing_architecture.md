# Evidence Processing Architecture

**Stage 4 deliverable.** Equations refer to [mathematical_formulation.md](mathematical_formulation.md) Eqs. 1, 3 and 7–9. The RAGTruth structure was inspected on **train** records only. Context-length statistics come from [notes/stage3_ragtruth_train_stats.py](notes/stage3_ragtruth_train_stats.py).

## 1. Decision: exhaustive verification, no retrieval model

Contexts are short. In train, the mean is about 380 words, the 90th percentile about 681 and the maximum 1,749 (Summary: mean 557). That is roughly 2–3 chunks of 256 tokens on average, and at most about 10 (an estimate). Every hypothesis is therefore verified against **every** chunk, which is **exhaustive verification**.

**Why exhaustive:**
- Retrieval (BM25 or dense) would add a component whose errors silently remove evidence. That is a confound for disagreement, because a claim could look unsupported only because its evidence was not retrieved.
- The cost is bounded: about 2.5× the number of hypotheses.

**Safety cap.** $K_{\max}=16$ chunks. If an external dataset exceeds it, BM25 (`rank-bm25`) ranks the chunks per hypothesis and the top 16 are kept, with the event flagged. RAGTruth is not expected to hit the cap (maximum about 10 chunks, estimated).

## 2. Context linearization (Eq. 1)

| Task | Raw `source_info` (verified on train) | Linearization $\tilde C$ |
|---|---|---|
| SUM | A string (news article) | Unchanged |
| QA | `{question, passages}`, where `passages` is a string such as "passage 1: … passage 2: …" | **Passages only.** The `question` is excluded from the evidence and kept as $Q$ for claim decontextualization and for $P_i$ |
| D2T | `{name, address, city, state, categories, hours{day: span}, attributes{key: value}, business_stars, review_info[{review_stars, review_date, review_text}]}` | The deterministic template below |

**D2T template, `lin_d2t_v1`** (applied in a fixed order; every field is preserved):

```
Business name: {name}.
Address: {address}, {city}, {state}.
Categories: {categories}.
Overall rating: {business_stars} stars.
Opening hours: {Day1}: {span1}; {Day2}: {span2}; ...        # weekday order as stored
Attributes: {Key1}: {v1}; {Key2}: {v2}; ...                  # key order as stored
Review 1 ({review_stars} stars, {review_date}): {review_text}
Review 2 (...): ...
```

**Value mapping rules:**
- `True` → "yes".
- `False` → "no".
- **`None` → "not provided".** It is never "no". An unknown attribute must not become a false negative, because that would plant spurious contradictions.
- Nested dictionaries (dictionary values, or strings starting with `{` that `ast.literal_eval` parses) are flattened as "Key (subkey): value; …". Parse failures keep the raw string verbatim.
- Hour strings are kept **verbatim** (e.g., "16:30-21:0"). They are not normalized, to avoid altering data.
- Attribute keys are kept verbatim (CamelCase). Whitespace is collapsed. No other changes are made.

**Invariants (unit-tested):**
1. Every scalar value of the raw JSON appears in $\tilde C$, up to the value-mapping rules.
2. The output is identical across runs and platforms.
3. The template version is stored with every cache.

## 3. Chunking (Eq. 3)

| Parameter | Value | Justification |
|---|---|---|
| Tokenizer | V1 tokenizer (DeBERTa-v3 SentencePiece) | All budgets are defined in V1 tokens |
| Unit | Whole context sentences from the same pinned segmenter as the response ([claim_extraction_architecture.md](claim_extraction_architecture.md) §2) | Sentences are never cut, so evidence sentences stay intact |
| Chunk budget $T_c$ | **256 tokens** | Combined with the hypothesis budget, fits in 512 |
| Overlap | **1 sentence** (the last sentence of $c_k$ starts $c_{k+1}$) | Reduces evidence split at chunk boundaries (T6) |
| Over-long single sentence (> 256 tokens) | Split into 256-token windows with a 32-token stride overlap; flagged | Rare in narrative text; possible in D2T reviews |
| Hypothesis budget $T_h$ | **240 tokens** | $T_c+T_h+3$ special tokens ≤ 499 < 512 |
| V2 inputs | **The same character spans** of chunks and hypotheses, re-tokenized by V2's own tokenizer. If V2's tokens exceed its limit, the V2 adapter re-splits internally (see [verification_architecture.md](verification_architecture.md)) and the event is logged. | Evidence identity across verifiers |

**One chunking of $\tilde C$ is shared by all levels** (response windows, sentences and claims). This is the fairness rule in §5.

## 4. Evidence aggregation (Eqs. 7–9)

- For each hypothesis, $e=\max_k P_E$ and $x=\max_k P_X$. These are computed **independently**, so "supported by chunk 1, contradicted by chunk 3" stays visible.
- The decisive chunk is $k^*=\arg\max_k\max(P_E,P_X)$; $n$ and $u$ are taken from it.
- A **chunk-conflict indicator** $\mathbb 1[e>0.5\wedge x>0.5]$ is stored for diagnostics only. It is not a model feature.
- **Response:** windows combine as min over windows for $e$, max for $x$ (Eq. 9). If $m_R>1$, the truncation flag is set to 1.
- **Missing evidence:** if $\tilde C$ is empty (a corrupt record), the response is **excluded** and counted. It is never imputed.

## 5. Fairness across granularities

- **Same evidence:** all three levels see the **identical chunk set** and aggregation rule. Only the hypothesis differs.
- **Hypothesis length:** responses can exceed $T_h$; sentences and claims rarely do. Responses are split into **windows**, never truncated, so no level loses content.
- **Window semantics:** the response verdict is the logical conjunction across windows (min support). This keeps the response level comparable to "all sentences supported".
- **Evidence requirements:** long hypotheses (responses) need more evidence. They may span chunks and score lower even when they are supported. This structural disadvantage of the response level is **real**, and it is exactly what $\Delta^{RS}$ measures. We record it as a known source of disagreement (T6, T10), not as an error to be engineered away.

## 6. Controls for truncation and retrieval errors

| Control | Where |
|---|---|
| `r_trunc` (windows > 1) is stored and analysed by stratum | Feature G-R #5; E1 stratification |
| Over-long context-sentence splits are flagged and counted | Cache metadata |
| **Gold-evidence location check:** annotators mark evidence sentences, and we compute whether they fall within one chunk or span chunks (multi-hop) | E12, annotated subset |
| **Chunk-size ablation**: $T_c\in\{256, 384\}$, with $T_h$ reduced to 120 when $T_c$ = 384 (responses windowed more finely) | E8 |
| **Short-context oracle:** for contexts of 256 tokens or fewer, chunking is a no-op; these responses are compared with the rest | E8 descriptive |
| BM25 cap events (external data only) are flagged and counted | E9 |

## 7. How evidence selection can distort labels and disagreement

- A gold-supported claim whose evidence spans two chunks can get a low $e$. That **creates artificial $\mathcal D^+$**, the evidence-selection failure T6.
- The one-sentence overlap reduces the problem but does not remove it, so its frequency is measured on the annotated subset.
- Evidence selection never changes **gold labels**, which come from human spans. It only changes the *scores*.
