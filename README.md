# When Granularities Disagree: research code (Stage 5)

*Disagreement-Aware Calibrated Fusion of Response-, Sentence- and Claim-Level Evidence for Context-Grounded Hallucination Detection.*

This repository holds the **research implementation** of the approved Stage 4 architecture. It contains no results yet. Stage 5 covers only the implementation and the small-scale feasibility pilots, all run on permitted (official RAGTruth **train**-derived) data. The official test set is **sealed**: test labels are removed at load time, and `scripts/score_test.py` refuses to run until Stage 6 pre-registration exists.

| Where | What |
|---|---|
| `docs/` | Research documents. Stage 5 reports: `docs/stage5_*.md`, `docs/validation_gate_results.md` |
| `src/hallucination_mg/` | The package: data, segment, decompose, evidence, verify, features, fusion, training, calibration, evaluation, annotation |
| `scripts/` | Command-line entry points (listed below) |
| `tests/` | Unit and integration tests |
| `configs/` | `default.yaml` (all parameters) and `assets.yaml` (pinned revisions and hashes) |
| `outputs/` | Logs, gate results, pilot measurements (small) |
| `C:\Users\MSI\hmg_store` | Models, raw data, caches. **Outside OneDrive**; override with `HMG_STORE`. |
| `notebooks/colab/` | Colab fallback for claim extraction |

## Commands (Windows PowerShell; run from the project root)

```powershell
$py = "C:\Users\MSI\.venvs\hmg\Scripts\python.exe"
```

| # | Task | Command |
|---|---|---|
| 1 | Create the environment | `uv venv C:\Users\MSI\.venvs\hmg --python 3.11` |
| 2 | Install dependencies | `uv pip install --python $py torch --index-url https://download.pytorch.org/whl/cu126` <br> `uv pip install --python $py -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126` <br> `uv pip install --python $py "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"` |
| 3 | Check CUDA and record the environment | `& $py scripts\env_report.py` |
| 4 | Download and verify the dataset and assets | `& $py scripts\download_assets.py --what dataset prompts` <br> `& $py scripts\download_assets.py --direct --what v1 extractor_gguf v2` <br> `& $py scripts\download_assets.py --what llama_cpp` |
| 5 | Prepare data and splits (gate G7) | `& $py scripts\prepare_data.py` |
| 6 | Run the unit tests | `& $py -m pytest -q` |
| 7a | Gate G6 (span projection on dev) | `& $py scripts\gate_g6_projection.py --split dev` |
| 7b | Gate G9 (fairness checklist) | `& $py scripts\gate_g9_fairness.py` |
| 7c | Gate G10 (verifier reliability) | `& $py scripts\gate_g10_verifier.py --part b` <br> `& $py scripts\gate_g10_verifier.py --part a --verifier v1` <br> `& $py scripts\gate_g10_verifier.py --part a --verifier v2` <br> `& $py scripts\gate_g10_verifier.py --part c` |
| 7d | Gate G8 (reproducibility) | `& $py scripts\gate_g8_repro.py --part cpu` <br> `& $py scripts\gate_g8_repro.py --part verifier` <br> `& $py scripts\gate_g8_repro.py --part extractor --n 60` |
| 8 | Sample a pilot (fit, dev or cal only) | `& $py scripts\run_pilot.py sample --name devpilot --split dev --per-task 10 --seed 20261217 --good-only` |
| 9 | Claim-extraction pilot (starts `llama-server`) | `& $py scripts\run_pilot.py extract --name devpilot` |
| 10 | Verification pilots (**one model at a time**) | `& $py scripts\run_pilot.py verify --name devpilot --verifier v1 --dtype fp32 --batch 8` (V1 must be fp32: gate G10a) <br> `& $py scripts\run_pilot.py verify --name devpilot --verifier v2 --dtype bf16` |
| 11 | Build and validate cached features | `& $py scripts\run_pilot.py features --name devpilot --v1-dtype fp32` <br> `& $py scripts\validate_features.py devpilot` |
| 12 | Fusion training smoke test | `& $py scripts\smoke_train_calibrate.py --fit fitpilot --dev devpilot --cal calpilot` |
| 13 | Calibration smoke test | Included in step 12 (Platt fitted on the cal pilot only) |
| 14 | Export annotation samples / validate / score G3 | `& $py scripts\export_annotation_pilot.py --name devpilot` <br> `& $py scripts\export_annotation_pilot.py --validate data\annotations\pilot_dev\phase1_A1.xlsx` <br> `& $py scripts\export_annotation_pilot.py --g3 data\annotations\pilot_dev\phase1_A1.xlsx` |
| 15 | Resume interrupted processing | Re-run the same command. The claim cache (append-only JSONL) and the score cache (atomic Parquet shards) skip finished items. |
| 16 | Reproduce feasibility measurements | Steps 8–12 write `outputs/pilots/<name>/*.json`; then `& $py scripts\estimate_workload.py` |
| 17 | Audits | `& $py scripts\cache_audit.py devpilot fitpilot calpilot` <br> `& $py scripts\analyze_novel_content.py devpilot fitpilot` |
| — | Official test scoring | `& $py scripts\score_test.py` → **REFUSED** until Stage 6 pre-registration |

Licences: code MIT. RAGTruth MIT. V1, V2 MIT. Qwen3-4B-Instruct-2507 Apache-2.0. The claim-extraction prompt is adapted from VeriScore (Apache-2.0; attribution in `src/hallucination_mg/decompose/prompt.py`).
