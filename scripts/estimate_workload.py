"""Recompute the computational budget from MEASURED pilot numbers (outputs/pilots/*/...json).
Extrapolations are labelled as such. Writes outputs/benchmarks/workload_estimate.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hallucination_mg.config import PROJECT_ROOT  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402

P = PROJECT_ROOT / "outputs" / "pilots"
PILOTS = ["devpilot", "fitpilot", "calpilot"]


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def main():
    ex = [jload(P / n / "extract_metrics_ctx4096_f16.json") for n in PILOTS]
    ex = [e for e in ex if e]
    import pandas as pd

    def with_n(fname):
        out = []
        for n in PILOTS:
            v = jload(P / n / fname)
            if v:
                v["_responses"] = len(pd.read_parquet(P / n / "sample.parquet"))
                out.append(v)
        return out
    v1, v2 = with_n("verify_v1_fp32_cuda.json"), with_n("verify_v2_bf16_cuda.json")
    n_resp = sum(e["responses"] for e in ex)
    n_sent = sum(e["sentences"] for e in ex)
    s_per_sent = sum(e["seconds_per_sentence_mean"] * e["fresh_sentences"] for e in ex) / sum(e["fresh_sentences"] for e in ex)
    meas = {"pilot_responses": n_resp, "sentences_per_response": n_sent / n_resp,
            "claims_per_sentence": sum(e["usable_claims"] for e in ex) / n_sent,
            "extract_seconds_per_sentence": s_per_sent,
            "extract_peak_gpu_mib": max(e["gpu_mem_used_peak_mib(device-level, nvidia-smi)"] or 0 for e in ex)}

    def per_resp(vs):
        roles = {}
        for v in vs:
            for k, c in v["pairs_by_role"].items():
                roles[k] = roles.get(k, 0) + c
        n = sum(v["_responses"] for v in vs)
        return {k: c / n for k, c in roles.items()}, sum(v["pairs_scored_now"] for v in vs) / max(1e-9, sum(v["seconds"] for v in vs))

    out = {"MEASURED": meas, "ESTIMATES": {}}
    if v1:
        pr1, pps1 = per_resp(v1)
        meas.update(v1_pairs_per_response=pr1, v1_pairs_per_second=pps1,
                    v1_peak_alloc_mib=max(v["peak_allocated_mib"] for v in v1))
    if v2:
        pr2, pps2 = per_resp(v2)
        meas.update(v2_pairs_per_response=pr2, v2_pairs_per_second=pps2,
                    v2_peak_alloc_mib=max(v["peak_allocated_mib"] for v in v2))
    configs = {"minimum_viable (fit 2,800 + dev 600 + cal 600 + test 2,700)": 6700,
               "full (all 15,090 train + 2,700 test)": 17790}
    for name, N in configs.items():
        e = {"responses": N, "extract_hours_local": N * meas["sentences_per_response"] * s_per_sent / 3600}
        if v1:
            e["v1_pairs"] = N * sum(pr1.values())
            e["v1_hours_local"] = e["v1_pairs"] / pps1 / 3600
        if v2:
            e["v2_pairs"] = N * sum(pr2.values())
            e["v2_hours_local"] = e["v2_pairs"] / pps2 / 3600
        e["total_gpu_hours_local"] = sum(v for k, v in e.items() if k.endswith("hours_local"))
        out["ESTIMATES"][name] = e
    out["NOTE"] = ("ESTIMATES are linear extrapolations of pilot throughput (small samples, warm GPU, current RAM "
                   "pressure). Throughput on long runs (thermal throttling, other apps) may differ.")
    atomic_write_json(PROJECT_ROOT / "outputs" / "benchmarks" / "workload_estimate.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
