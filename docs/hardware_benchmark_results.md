# Hardware Benchmark Results (Stage 5)

**Machine:** RTX 2050 laptop GPU (4 GB; **3,305 MiB usable** under WDDM), i7-12650H, 15.7 GB RAM (1–4 GB free during runs), Windows 11.

**Legend:**
- **M** = measured in this stage (source file given).
- **E** = extrapolated from measurements.
- **A** = assumption (not measured).

## 1. Measured component performance (M)

| Component | Metric | Value | Source |
|---|---|---|---|
| llama.cpp server start (model load) | seconds | 8.1 (dev), similar for fit and cal | `outputs/pilots/*/extract_metrics_ctx4096_f16.json` |
| Claim extraction (Qwen3-4B Q4_K_M, greedy, grammar v2) | Seconds per sentence | **3.54 / 3.54 / 3.36** (dev / fit / cal); p90 4.61 (dev) | Same |
| | Mean prompt tokens | 3,342 (the VeriScore few-shot template dominates) | Same |
| | Generation speed (server log) | about 27 tokens/s; overall output ≈ 9.9 tokens/s including prefill | `llama_server.log`, metrics |
| | Peak GPU memory (device-level) | **3,185 / 3,124 / 3,122 MiB** | Same |
| | llama-server RAM (working set, observed) | about 2.0 GB | Task-manager snapshot during the run |
| | Output per sentence | 1.96 usable claims; 8.1% "no verifiable claim"; 0 failures, 0 truncations | Same |
| V1 DeBERTa-v3-large, **bf16**, batch 16 | Pairs per second | 29.6–30.7 | `verify_v1_bf16_cuda.json` |
| | Peak GPU allocated / reserved | 1,923 / 2,396 MiB | Same |
| | Load time | 9.7–12.6 s | Same |
| | Process peak RAM | 2.6 GB | Same |
| **V1, fp32, batch 8 (the configuration G10a requires)** | Pairs per second | **11.0–11.7** | `verify_v1_fp32_cuda.json` |
| | Peak GPU allocated / reserved | **2,738 / 3,208 MiB** | Same |
| | Process peak RAM | 3.3 GB | Same |
| V2 MiniCheck-Flan-T5-L, bf16, batch 8 | Pairs per second | **18.0–19.4** | `verify_v2_bf16_cuda.json` |
| | Peak GPU allocated / reserved | 2,015 / 2,134 MiB | Same |
| | Process peak RAM | **4.1–4.9 GB** | Same |
| V2 fp32 (batch 1, G10a reference) | Seconds for 500 pairs / peak GPU | 83.9 s (about 6 pairs/s) / 3,251 MiB | `outputs/gates/G10a_v2.json` |
| Data preparation (all splits, MinHash) | Wall time | 19.9 s | `outputs/logs/prepare_data.log` |
| Segmentation and label projection, 2,268 dev responses | Wall time | 75.3 s (about 30 responses/s) | `outputs/gates/G6_projection_dev.json` |
| Feature construction (CPU; spaCy and pooling) | Seconds per 30 responses | 9.7–10.5 (about 0.34 s per response) | `outputs/pilots/*/features_metrics_*.json` |
| Fusion training smoke run (8 models, about 30 responses) | Total wall time | 7.6 s CPU | `outputs/pilots/smoke/smoke_train_calibrate.json` |
| Platt fit | Seconds | 0.005 | Same |
| Cache storage for 75 responses | Claims / scores (3 caches) / features | 0.8 MB / 1.6 MB / 0.9 MB | Directory sizes |
| **End-to-end pilot, 30 dev responses** | Extraction 717 s + V1 fp32 230 s + V2 bf16 110 s + features 10 s | **about 1,067 s, so about 36 s per response** | The files above |

## 2. Extrapolated workload (E)

Linear extrapolation of the measured throughput (`outputs/benchmarks/workload_estimate.json`):

| Configuration | Responses | Extraction | V1 fp32 | V2 bf16 | **Total GPU** | CPU features | Cache storage |
|---|---|---|---|---|---|---|---|
| Minimum viable | 6,700 | 45.1 h | 15.0 h | 7.2 h | **67 h (2.8 days)** | about 0.6 h | About 0.3 GB |
| Full | 17,790 | 119.7 h | 39.9 h | 19.1 h | **179 h (7.4 days)** | about 1.7 h | About 0.8 GB |

**Caveats:**
- These are linear extrapolations from 75 responses, with a warm GPU.
- Long runs may slow down through thermal throttling, RAM paging (V2 peaks at about 4.9 GB RAM), or other applications.
- Extraction dominates. About 2.2 s of each 3.5 s goes to *prefilling* the 3,342-token prompt (**A**, inferred from 27 tokens/s generation and about 34 output tokens per sentence).

## 3. Local vs Google Colab

| Criterion | Local (RTX 2050) | Colab free T4 | Colab paid tier |
|---|---|---|---|
| Total processing time | **Measured basis:** full about 179 GPU-h; minimum viable about 67 h | **Not measured.** A T4 is plausibly faster for llama.cpp (**A**), but session limits break the work into many sessions. | Faster GPUs possible (**A**) |
| Reproducibility | **Measured:** extraction 60/60 byte-identical on rerun; V1 fp32 reproducible to 5.8e-6 | A different runtime (Linux build, different GPU), so a **separate cache key**. *All* claims of an experiment must then come from Colab. | Same as free tier |
| GPU availability | Always available (your machine) | **Not guaranteed**; usage limits; idle disconnects | Better, but still quota-based |
| Interrupted-session recovery | Resumable caches (tested) | Resumable caches on Drive, plus a 10–15 min llama.cpp rebuild per new VM unless the build is stored on Drive | Same |
| Financial cost | **None** (electricity) | None | **Paid.** Check current prices; I have not verified them. Requires your approval. |
| Other | Laptop occupied; RAM pressure (close other apps); thermal load | Data upload to Drive; Google account | Same as free tier |

### Recommendation

**Run everything locally**, as one runtime, in resumable overnight batches.
- The **minimum viable configuration** (about 2.8 GPU-days) is clearly practical.
- The **full configuration** (about 7.4 GPU-days) is practical over roughly 2–3 weeks of overnight runs.
- Reasons:
  - **Measured** perfect extraction reproducibility.
  - Zero cost.
  - No risk of mixing runtimes.
  - The caches resume after any interruption.
- Colab becomes preferable only if you need the full dataset in a few days. Even then, it must produce **all** claims for that experiment, and it needs a Colab benchmark first (Stage 6, with your approval).

### Optional speed-up (not applied; needs your approval)

The 3,342-token few-shot prefix is identical for every sentence. llama.cpp prompt caching (`cache_prompt=true`) could reuse it and cut extraction time substantially (**A**). It was disabled by design because of possible nondeterminism. Adopting it would require a new runtime configuration (a new cache) and a repeat of the G8-extractor reproducibility check.

## 4. Feasibility verdict

**Local execution is feasible** for both configurations:
- V1 fp32: 3.2 GiB reserved of the 3.3 GiB usable.
- V2 bf16: 2.1 GiB.
- Extractor: 3.1 GiB, device-level.

Each fits **when run alone**; **never run two of them at once**. The binding constraints are **wall-clock time** for the full configuration and **system RAM**: close browsers and other heavy applications during long runs.
