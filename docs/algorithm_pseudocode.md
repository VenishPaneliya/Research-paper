# Algorithm Pseudocode

**Stage 4 deliverable: specification only.** Nothing has been implemented. Equations refer to [mathematical_formulation.md](mathematical_formulation.md).

**Conventions:**
- Every algorithm logs its configuration and input cache hashes, and writes a versioned output (`v{N}`).
- **Termination** means the algorithm finishes after one pass over its input list. Every loop is bounded.
- Errors are either *recoverable*, in which case a status is recorded and processing continues, or *fatal*, in which case the run aborts and no partial cache is published. Shards are written to a temporary location and moved atomically.

---

### Alg. 1 Dataset preprocessing
```
INPUT  raw RAGTruth files (response.jsonl, source_info.jsonl), data/MANIFEST.json (expected sha256)
OUTPUT data/interim/responses.parquet, sources.parquet, labels.parquet; split manifest
1  verify sha256 of raw files == MANIFEST            # fatal on mismatch
2  load sources; for each: tau ← task_type; C̃ ← Lin_tau(source_info)  (Eq.1)   # Alg.4 §linearize
   if C̃ empty → mark source invalid (recoverable; excluded, counted)
3  load responses; join source; Q ← question if QA
4  labels: Y_R ← 1[len(labels)>0]  (primary); Y_R^alt ← excluding implicit_true spans
   keep span list (start,end,label_type,implicit_true) for sentence projection (Alg. 2 step 6)
5  splits: official test kept; train sources → MinHash(5-gram, J≥0.8) groups →
   stratified (task) group split 70/15/15 with seed 20261216 → fit/dev/cal
   assert no source_id/group in two splits                 # fatal
6  write split manifest (source_id, group_id, split) + sha256
TERMINATION: single pass. ERRORS: schema mismatch → fatal.
```

### Alg. 2 Sentence segmentation (σ)
```
INPUT  text, segmenter config (spaCy en_core_web_sm 3.8.0, abbreviation list v1)
OUTPUT list of (idx, start, end, text, flags)
1  t ← normalize_newlines(text) with offset map back to the original
2  blocks ← split on \n+  (keep offsets)
3  for block: doc ← nlp(block); spans ← doc.sents
4  merge spans ending in a pinned abbreviation; merge fragments (<3 alphabetic tokens, no VERB/AUX) forward
   (backward if last)
5  flag incomplete (no terminal punctuation)
6  [responses only] sentence labels: Y_s ← 1[any gold span overlaps [start,end)]  (Eq.34)
   assert reconstruct(spans) == text (modulo whitespace); assert max_i Y_s == Y_R for ≥99.5% of responses
ERRORS: empty text → n=0 → response excluded (counted).
```

### Alg. 3 Atomic claim extraction
```
INPUT  response sentences, Q (QA), extractor config (model rev/hash, prompt v, decode params, grammar)
OUTPUT cache/claims/v{N}/claims.parquet (+raw.parquet)
1  for each response, for each sentence i (one call per sentence):
2     key ← sha256(response ‖ i ‖ window ‖ prompt_sha ‖ model_rev ‖ gguf_sha ‖ decode ‖ seg_ver)
3     if key in cache → skip
4     window ← VeriScore window (3 before, 1 after, lead sentence if n>5) with <SOS>s_i<EOS>
5     prompt ← render(template_v1, window, s_i, Q)   # explicit ChatML string
6     out ← generate(prompt, temperature=0, repeat_penalty=1.05, max_tokens=384, grammar=G_bullets)
7     parse: "No verifiable claim." → status no_claim; else lines → strip leading "- " only
8     validate each claim (statuses: valid, duplicate, empty_or_trivial, too_long, copy_of_sentence,
      novel_content, truncated)
9     if unparseable: retry once with template_v1_strict; if still → extraction_failed, k_i=0
10    write rows + raw output
TERMINATION: bounded by #sentences. ERRORS: OOM → fatal for the batch (resume from cache);
runtime crash → resume (idempotent by key).
```

### Alg. 4 Context chunking
```
INPUT  C̃, σ, V1 tokenizer, T_c=256
OUTPUT chunks (chunk_idx, start, end, text, n_tok)
1  sents ← σ(C̃); for each sentence > T_c tokens: split into 256-token windows (stride 224), flag
2  greedy pack: current ← []; for sentence in sents: if tok(current+sentence) ≤ T_c: append
   else: emit current; current ← [last sentence of current, sentence]   # 1-sentence overlap
   (if the overlap alone overflows, start with [sentence])
3  emit last; assert every context character is covered by ≥1 chunk
   if K > 16 (external data only): mark for BM25 ranking (Alg. 5)
```

### Alg. 5 Evidence selection
```
INPUT  chunks, hypothesis h
OUTPUT chunk index set K(h)
1  if K ≤ 16: K(h) ← all chunks         # exhaustive (default for RAGTruth)
2  else: K(h) ← top-16 by BM25(h, chunk); flag bm25_cap=1
```

### Alg. 6 Frozen verifier inference
```
INPUT  pair list (pair_type, premise, hypothesis), verifier adapter (V1 | V2), dtype, batch size
OUTPUT cache/scores_v{1|2}/v{N}/probs.parquet
1  build pairs: (chunk × window), (chunk × sentence), (chunk × claim) [V1, V2];
   (P_i × claim), (concat(A_i) × s_i) [V1 only]
2  dedupe by (premise_sha, hypothesis_sha)
3  sort by length; batch; for batch: with inference_mode + autocast(dtype):
      V1: logits ← NLI(tokenize(premise, hypothesis)); P ← softmax; map by id2label → (pE,pN,pX)
      V2: inp ← "predict: "+premise+"</s>"+hypothesis; one decoder step from id 0;
          psup ← softmax(logits[:,[3,209]])[:,1]
4  assert finite, sums to 1 (V1, tolerance 1e-3); log [UNK] rate
5  write shards; atomic move
ERRORS: OOM → halve the batch and retry (min 1); a length overflow beyond the budget → fatal (pipeline bug)
```

### Alg. 7 Multi-granularity score extraction
```
INPUT  probs cache, pair index
OUTPUT per response: r (Eq.9), p[n,4], q[N_c,4], parent[N_c]
1  for each hypothesis: e=max_k pE; x=max_k pX; k*=argmax_k max(pE,pX); n=pN[k*]; u=H(P[k*])/log3   (Eqs.7–8)
2  r ← (min_w e, max_w x, mean_w n, max_w u); trunc ← 1[m_R>1]
```

### Alg. 8 Decomposition-quality assessment
```
INPUT  claims, sentences, V1 faith/coverage probs, spaCy, qualifier lexicon v1, numeral canonicalizer v1
OUTPUT per sentence: φ_min, φx_max, κ, κx, c_lex, c_num, μ, ω, ρ_len  (Eqs.12–16)
1  if k_i = 0: set all to NaN (later imputed), indicator=1
2  compute φ, φx per claim; κ, κx per sentence (from the cache)
3  Lex, Num, Qual sets via spaCy lemmas/POS + lexicons; ω via pronoun/demonstrative rule
```

### Alg. 9 Disagreement feature construction
```
INPUT  r, p, q, parent, quality features; option shuffle_parent (B-shuf, seed per response)
OUTPUT per-sentence D, QD vectors; response-level Δ, σ_L  (Eqs.17–24)
1  if shuffle_parent and n≥2: permute the claim-set ↔ sentence assignment
2  for i with k_i≥1: p̂_e=min q_e; p̂_x=max q_x; δ^e, δ^x (clipped logit, Eq.11); D±; J; W; QD
   for i with k_i=0: p̂←p; D←0; QD←0
3  Δ^{RS}, Δ^{RC}, σ_L (Eqs.22–23)
```

### Alg. 10 Feature caching
```
INPUT  outputs of Algs. 7–9, fit-split statistics
OUTPUT cache/features/v{N}/{pooled.parquet, per_sentence.parquet, global.parquet}, feature_manifest.json
1  pooled groups G-R, G-S, G-C, G-AL, G-D, G-Q, G-QD, G-RF (Eq.25; empty-mask → NaN)
2  fit-split means → impute NaN; fit-split mean/sd → standardization parameters (stored, not applied in the cache)
3  manifest: feature names in order, group membership, score-cache sha, claims-cache sha, code commit
4  assert: no NaN after imputation; feature count per group == spec; ranges within spec
```

### Alg. 11 Fusion model training
```
INPUT  features (fit, dev), model spec M ∈ {A, A-al, A-rf49, B, B-shuf, C-noD, A-rf71, C, SET-*, D},
       learner L, hyperparameter grid (36 configs; LR: 13), seeds
OUTPUT trained models; dev predictions; selection log
1  standardize with fit statistics
2  for config in grid: for seed in {0,1,2}: train (AdamW, early stop on dev NLL, patience 25, max 300 epochs)
   select config* = argmin mean dev NLL
3  for seed in 0..9: train with config*; save model + dev/cal/test logits (test logits computed but
   SEALED: written to an encrypted/locked directory, not read until Alg. 15 after preregistration)
4  seed-averaged probability = mean_s σ(z_s)  → logit for calibration
TERMINATION: bounded grid × seeds × epochs. ERRORS: NaN loss → abort the config (logged, counted).
```

### Alg. 12 Calibration fitting
```
INPUT  cal-split logits z (seed-averaged), labels
OUTPUT Platt (a,b) [primary]; T [temperature]; isotonic map [secondary]
1  Platt: minimize NLL(σ(a z + b)) + 1e-6 (a−1)^2 via L-BFGS from (1,0); assert a>0 else flag model broken
2  temperature: minimize NLL(σ(z/T)), T∈(0.05, 20)
3  isotonic: fit on (σ(z), y), out_of_bounds="clip"
4  threshold θ* = argmax MCC on calibrated dev predictions (grid 0.01..0.99)
```

### Alg. 13 Hallucination inference
```
INPUT  (C, Q, R) new example; pinned caches/models; fitted fusion + calibrator
OUTPUT η_cal, ŷ, sentence probabilities (SET), diagnostics
1  Algs. 2,3,4,5,6,7,8,9 for this example (cache lookups by key)
2  f̃ ← standardize(pool(features)); z ← model(f̃); η ← σ(z); η_cal ← σ(a z + b); ŷ ← 1[η_cal ≥ θ*]
```

### Alg. 14 Diagnostic output generation
```
INPUT  per-sentence features, model, η_cal
OUTPUT JSON: {η_cal, ŷ, sentences:[{idx, p_e, p̂_e, δ^e, D±, φ_min, κ, μ, ω, t_i (SET), pattern}], top_features}
1  pattern(i) ← rule-based label from the taxonomy signatures (e.g., D⁺ & φ_min≥0.5 → "T1-like";
   D⁺ & (φ_min<0.5 or μ=1) → "decomposition-artefact-like"; D⁻ & κ<0.5 → "omission-like")
2  top_features ← LR coefficients × standardized values (if L*=LR) or gradient×input (MLP)
3  DISCLAIMER field: "descriptive association, not a causal explanation"
```

### Alg. 15 Baseline and ablation evaluation
```
INPUT  predictions of all methods (dev; test only after preregistration), labels, bootstrap seed
OUTPUT metrics tables, CIs, Holm-adjusted p-values, outcome categories (SAP §5)
1  assert PREREGISTRATION.md exists and its sha256 matches the frozen SAP/configs   # fatal otherwise
2  assert all compared methods cite the same score-cache sha                            # gate G9
3  pre-generate 10,000 cluster-bootstrap resamples of source_ids (shared by all methods)
4  per method: AUPRC, AUROC, Brier, NLL, ECE (15 equal-mass), MCC/F1/P/R/FPR/FNR @ θ*
5  paired differences for P1–P4 and secondary families; Holm; outcome categories; per-task + macro
6  write results with a timestamp; a re-run is labelled post-hoc
```
