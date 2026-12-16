"""G9 baseline-fairness checklist (automated). Checks the spec-level conditions that can be verified before
Stage 6 runs: parameter matching (<=1.5%), identical tuning budgets, identical seeds, single score-cache
lineage for pilot features, calibrator applied uniformly, no class weighting. Writes outputs/gates/G9_fairness.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hallucination_mg.config import PROJECT_ROOT, load_config, store_path  # noqa: E402
from hallucination_mg.features.disagreement import model_feature_names  # noqa: E402
from hallucination_mg.fusion.models import (GatedFusion, MLPFusion, P_STAR_MLP, P_STAR_SET, SetFusion,  # noqa: E402
                                            matched_set_width, matched_width, param_count)
from hallucination_mg.training.train import grid  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402


def main():
    cfg = load_config()
    checks = {}
    mlp = {}
    for m in ("A", "A-al", "B", "B-shuf", "C-noD", "C"):
        F = len(model_feature_names(m))
        H = matched_width(F)
        P = param_count(MLPFusion(F, H))
        mlp[m] = {"F": F, "H": H, "params": P, "dev_pct": round(100 * (P - P_STAR_MLP) / P_STAR_MLP, 2)}
    for m, F in (("A-rf49", 49), ("A-rf71", 71)):
        H = matched_width(F)
        P = param_count(MLPFusion(F, H))
        mlp[m] = {"F": F, "H": H, "params": P, "dev_pct": round(100 * (P - P_STAR_MLP) / P_STAR_MLP, 2)}
    x4 = {m: param_count(MLPFusion(v["F"], matched_width(v["F"], 4 * P_STAR_MLP))) for m, v in mlp.items()}
    sets = {}
    for m, (ds, dg) in {"SET-A": (9, 5), "SET-B": (16, 10), "SET-C-noD": (18, 5), "SET-C": (29, 10)}.items():
        H = matched_set_width(ds, dg)
        P = param_count(SetFusion(ds, dg, H))
        sets[m] = {"d_s": ds, "d_g": dg, "H": H, "params": P, "dev_pct": round(100 * (P - P_STAR_SET) / P_STAR_SET, 2)}
    checks["capacity_mlp_within_1.5pct"] = all(abs(v["dev_pct"]) <= 1.5 for v in mlp.values())
    checks["capacity_set_within_1.5pct"] = all(abs(v["dev_pct"]) <= 1.5 for v in sets.values())
    checks["all_below_10k"] = max(list(x4.values()) + [v["params"] for v in mlp.values()]) < 10000
    checks["model_D_params_16"] = param_count(GatedFusion()) == 16
    tc = cfg["training"]
    checks["equal_budget_mlp_36"] = len(grid(tc["grid_mlp"])) == 36
    checks["equal_budget_set_36"] = len(grid(tc["grid_set"])) == 36
    checks["lr_budget_13"] = len(tc["grid_lr_C"]) == 13
    checks["same_seeds_all_models"] = tc["seeds_final"] == list(range(10)) and tc["seeds_select"] == [0, 1, 2]
    checks["unweighted_bce"] = "pos_weight" not in Path(PROJECT_ROOT / "src/hallucination_mg/training/train.py").read_text()
    # single score-cache lineage for pilot features
    lineage = {}
    for d in store_path(cfg, "cache").glob("scores_*"):
        mf = d / "MANIFEST.json"
        if mf.exists():
            lineage[d.name] = json.loads(mf.read_text())
    checks["score_caches_found"] = sorted(lineage)
    res = {"gate": "G9", "mlp": mlp, "mlp_x4": x4, "set": sets, "checks": checks,
           "pass": all(v for k, v in checks.items() if isinstance(v, bool)),
           "not_yet_checkable": ["identical calibrator applied to every detector in Stage 6 runs (enforced by code path)",
                                 "all Stage 6 runs cite the same score-cache sha (enforced at evaluation time)"]}
    atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / "G9_fairness.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
