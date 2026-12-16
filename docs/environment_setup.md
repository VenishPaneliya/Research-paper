# Environment Setup (Stage 5, measured)

The values below were **recorded on this machine on 2026-12-16**. The raw record is `outputs/logs/env_report.json`.

## 1. Actual hardware

| Item | Measured value |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 (laptop), **compute capability 8.6** (Ampere), 4,096 MiB |
| VRAM usable by CUDA | **3,305 MiB free** of 4,095 MiB at idle (`torch.cuda.mem_get_info`). The Windows WDDM driver model reserves the remainder. |
| Driver | 621.24 (supports CUDA up to 13.5) |
| bf16 | `torch.cuda.is_bf16_supported()` = **True** |
| CPU | Intel Core i7-12650H, 10 cores / 16 threads |
| RAM | 15.7 GB total. **Only 1.9–2.6 GB available** during Stage 5, because other applications were open. |
| Disk | About 461 GB free on C: |
| OS | Windows 11 Home 10.0.26300 |

## 2. Structural decisions

| Decision | Reason |
|---|---|
| The project code stays in the OneDrive folder (`…\Desktop\TU9 research papare`) | It is small, versioned text |
| **Virtual environment at `C:\Users\MSI\.venvs\hmg`** (outside OneDrive) | Thousands of package files would otherwise be synced to OneDrive |
| **Large storage at `C:\Users\MSI\hmg_store`** (models, raw and processed data, caches, runtime) | About 7–8 GB of models plus caches must not be synced. The location is configurable with the `HMG_STORE` environment variable (Colab uses Drive). |
| Python **3.11.15**, installed by `uv` (the system Python 3.13 and 3.14 and Anaconda are untouched) | Stage 4 decision; wheel availability |
| PyTorch **2.14.1+cu126** | CUDA 12.6 wheels run on this driver |
| llama.cpp **b13346 Windows CUDA 13.5 binary** instead of `llama-cpp-python` | See [implementation_changes.md](implementation_changes.md) #1 |

## 3. Installed software (pinned)

`requirements.txt` holds the exact freeze. The key packages:

| Package | Version |
|---|---|
| torch | 2.14.1+cu126 |
| transformers | 5.27.1 |
| spacy | 3.8.21, with `en_core_web_sm` 3.8.0 (release wheel) |
| scikit-learn | 1.9.1 |
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| pyarrow | 26.0.1 |
| scipy | 1.17.1 |
| datasketch | 2.0.0 |
| huggingface-hub | 2.7.0 |
| llama.cpp | b13346 (sha256-verified release archives: `configs/assets.yaml`) |

## 4. Exact setup commands (Windows PowerShell)

```powershell
# 1. environment (outside OneDrive)
uv venv C:\Users\MSI\.venvs\hmg --python 3.11
$py = "C:\Users\MSI\.venvs\hmg\Scripts\python.exe"
uv pip install --python $py torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python $py -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
uv pip install --python $py "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# 2. CUDA check
& $py -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
& $py scripts\env_report.py

# 3. assets (hash-verified). If a Hugging Face download stalls, set $env:HF_HUB_DISABLE_XET="1"
& $py scripts\download_assets.py --what dataset prompts
& $py scripts\download_assets.py --what v1 llama_cpp extractor_gguf v2
```

## 5. Known environment issues

1. **Low free RAM** (about 2 GB). Running MiniCheck in **fp32 on the CPU** needs about 3.1 GB of weights, so its bf16-vs-fp32 agreement check (gate G10a, V2) may page heavily or fail. Close other applications before running it.
2. **Symlinks.** Windows without Developer Mode cannot create symlinks in the Hugging Face cache, so files are copied instead. This uses more disk but works correctly.
3. **The xet transfer can stall.** Disabling it with `HF_HUB_DISABLE_XET=1` switches to plain HTTP.
