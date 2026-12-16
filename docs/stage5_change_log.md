# Stage 5 Change Log (gate-driven changes; recorded before any pre-registration)

This document is required by the change-control rule in [stage5_validation_gates.md](stage5_validation_gates.md). Each entry names the triggering gate, the dev or permitted evidence, and the action taken. **No threshold was changed.**

| # | Gate | Evidence (measured, permitted data) | Action | Pre-defined fallback? | Needs your approval? |
|---|---|---|---|---|---|
| C1 | G3 (automatic part) and pilot | Grammar v1 forbade end-of-sequence; 100% of sentences ran to 384 tokens. A diagnostic on 3 dev sentences showed v2 output identical to unconstrained output. | Grammar v2; truncation detection fixed; stale cache records made unloadable (exact-key lookup) | Implementation bug fix | No (no design change); reported to you |
| C2 | **G10a** | V1 bf16 vs fp32 on 500 dev pairs: 98.4% within 0.02 (< 99%); 0 label flips | **V1 runs in fp32** (configured default; batch 8). Fits locally: 2.74 / 3.21 GiB, 11.4 pairs/s. | **Yes**: "run that verifier in fp32". Run locally rather than on Colab, because it fits. | Informational. It costs about 2.6× V1 time (+25 h on the full configuration). |
| C3 | G8 | V1 bf16 re-score differs by up to 0.043; **V1 fp32 by 5.8e-6** | Consistent with C2 | Yes | No |
| C4 | G8 | **V2 bf16 re-score differs by up to 0.0106** (> 1e-3), although G10a passed | Nondeterminism documented; the released cache is the reference | **Yes** ("document; cache is the reference") | **Decision offered:** keep V2 bf16 (default, per the fallback) or switch V2 to fp32 or batch-size-1 scoring |
| C5 | G2 | Full configuration about 179 GPU-hours (7.4 days) exceeds the default 7-day budget; minimum viable about 67 h | No change yet | Yes ("switch to the minimum viable configuration or move to Colab") | **Yes**: choose the configuration and time budget |
| C6 | G10c (descriptive) | MiniCheck scores depend on chunking (r = 0.80 between our 256-token chunks and 500-word chunks) | No change. The E13-native ablation becomes **essential** rather than optional. | — | **Yes**: confirm the promotion of the ablation |
