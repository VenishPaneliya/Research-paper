# Colab Execution Guide (fallback; prepared, not executed in Stage 5)

**Notebook:** `notebooks/colab/claim_extraction_colab.ipynb`

## When to use it

Use it only if gate G2 shows that local claim extraction is too slow for the chosen configuration. **The decision belongs to you**, and it must be made **before** any large-scale extraction: one runtime is used for all splits of an experiment.

## Steps

1. Upload the project code (`src/`, `scripts/`, `configs/`, `prompts/`, `data/splits/`, `requirements.txt`) to Google Drive as `MyDrive/hmg_project`. Do not upload `hmg_store`; Colab builds its own on Drive.
2. Open the notebook in Colab and select **Runtime → Change runtime type → T4 GPU** (free tier). No paid resources are used.
3. Run the cells in order:
   1. Check the GPU.
   2. Mount Drive and set `HMG_STORE=/content/drive/MyDrive/hmg_store`.
   3. Install the pinned packages.
   4. **Build llama.cpp b13346 with CUDA** (about 10–15 minutes; it is reused on Drive in later sessions if you copy the build folder there).
   5. Download the dataset, prompts and GGUF (sha256-verified).
   6. Write the Colab runtime ID `llama.cpp-b13346-linux-cuda-<GPU>`.
   7. Run `prepare_data.py`. **Check that the manifest sha equals** `fb52e9678158a8f342884db41c647fcc3b470d5042b065c4e59ba16fc37266d2`.
   8. Run the extraction.
4. **Disconnections.** Rerun the last cell. The append-only claim cache on Drive resumes automatically.
5. **Export.** Copy `MyDrive/hmg_store/cache/claims/v1/claims.jsonl` to `C:\Users\MSI\hmg_store\cache\claims\v1\` (merge by appending). The records carry the Colab runtime ID. To *use* them locally, the local `outputs/logs/download_llama_cpp.json` must declare that same `runtime_id`. This is a deliberate, explicit switch: it is how all experiment claims come from one runtime.

## Consistency guarantees

The following are identical to the local run:
- GGUF file (sha256);
- prompt version and template sha;
- decoding (greedy, `top_k 1`, `repeat_penalty 1.05`, 384 tokens, grammar);
- segmentation;
- data splits (hash-checked).

**Not identical:** the GPU and build platform. Greedy outputs can therefore differ slightly from local outputs. That is exactly why the runtime ID is part of the cache key.

## Not prepared

Verifier inference on Colab. V1 and V2 fit locally if gates G1 and G10 pass. If V2's fp32 agreement check needs a GPU, the same pattern applies: `run_pilot.py verify --verifier v2 --dtype fp32` on a Colab GPU, with the score cache exported.
