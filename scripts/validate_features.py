"""G6 (feature part): validate REAL pilot features against the Stage 4 specification.
 1. independent re-derivation (naive loops, separate code path) of r, sentence/claim levels and key disagreement
    features from the raw cached V1 probabilities, compared with the pipeline output (tol 1e-9);
 2. range checks per feature dictionary;
 3. dimensions per model; 4. B-shuf leaves non-pairing features unchanged;
 5. missing-value handling on a real response with claims artificially removed.
Writes outputs/gates/G6_features.json."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.features.disagreement import model_feature_names  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402
from run_pilot import load_units  # noqa: E402

EPS = 1e-4
L = lambda p: math.log(min(max(p, EPS), 1 - EPS) / (1 - min(max(p, EPS), 1 - EPS)))  # noqa: E731


def naive_agg(chunks, hyp, lookup):
    rows = [[float(v) for v in lookup(c, hyp)] for c in chunks]  # same float64 inputs as the pipeline
    e = max(r[0] for r in rows)
    x = max(r[2] for r in rows)
    k = max(range(len(rows)), key=lambda j: (max(rows[j][0], rows[j][2]), -j))
    return e, x, rows[k][1]


def main(name="devpilot", n_check=10):
    from hallucination_mg.verify.adapters import ADAPTER_VERSION
    from hallucination_mg.verify.runner import ScoreCache

    cfg, assets = load_config(), load_assets()
    units, _, tok = load_units(name, cfg)
    meta = {"model": assets["models"]["v1"]["repo_id"], "revision": assets["models"]["v1"]["revision"], "dtype": "bf16",
            "tokenizer_mode": "fast", "adapter_version": ADAPTER_VERSION["v1"], "n_out": 3}
    lookup = ScoreCache(store_path(cfg, "cache", "scores_v1_bf16_cuda"), meta).lookup
    feats = pd.read_parquet(store_path(cfg, "cache", "features", f"pilot_{name}", "pooled_v1.parquet")).set_index("response_id")
    res = {"gate": "G6-features", "pilot": name, "checks": {}}
    max_err = 0.0
    checked = 0
    for u in units[:n_check]:
        f = feats.loc[u.response_id]
        chunks = [c.text for c in u.chunks]
        if any(len(u.response[a:b]) and tok.count(u.response[a:b]) > cfg["evidence"]["window_tokens"] for a, b, _ in u.windows):
            continue  # over-long windows use piece splitting; skip in the naive check
        wins = [naive_agg(chunks, u.response[a:b], lookup) for a, b, _ in u.windows]
        r_e, r_x = min(w[0] for w in wins), max(w[1] for w in wins)
        sent = [naive_agg(chunks, s.text, lookup) for s in u.sentences]
        claims = [[naive_agg(chunks, c, lookup) for c in u.claims[i]] for i in range(len(u.sentences))]
        exp = {"r_e": r_e, "r_x": r_x, "s_e_min": min(s[0] for s in sent), "s_x_max": max(s[1] for s in sent)}
        allc = [c for cl in claims for c in cl]
        if allc:
            exp["c_e_min"] = min(c[0] for c in allc)
            exp["DRS_e"] = L(r_e) - L(exp["s_e_min"])
            exp["DRC_e"] = L(r_e) - L(exp["c_e_min"])
            de = [L(sent[i][0]) - L(min(c[0] for c in claims[i])) for i in range(len(sent)) if claims[i]]
            dp = [sent[i][0] * (1 - min(c[0] for c in claims[i])) for i in range(len(sent)) if claims[i]]
            dm = [(1 - sent[i][0]) * min(c[0] for c in claims[i]) for i in range(len(sent)) if claims[i]]
            exp.update(d_e_max=max(de), d_e_min=min(de), d_e_mean=float(np.mean(de)), Dp_max=max(dp), Dm_max=max(dm))
        for k, v in exp.items():
            err = abs(float(f[k]) - v)
            max_err = max(max_err, err)
            if err > 1e-9:
                res["checks"].setdefault("mismatches", []).append({"response_id": u.response_id, "feature": k,
                                                                    "pipeline": float(f[k]), "naive": v})
        checked += 1
    res["checks"]["independent_rederivation"] = {"responses_checked": checked, "max_abs_error": max_err,
                                                 "pass": max_err <= 1e-9}
    # ranges
    names = model_feature_names("C")
    prob_like = [n for n in names if n.startswith(("r_", "s_", "c_")) or n.startswith(("Dp", "Dm", "J_", "phi", "phix",
                 "kappa", "clex", "cnum", "mu_", "omega", "W_")) or n in ("z0", "sigma_L", "al_phat_e_mean")]
    lm = 2 * math.log((1 - EPS) / EPS) + 1e-9
    viol = {}
    for n in names:
        col = feats[n].astype(float)
        if n in prob_like and not col.between(0, 1).all():
            viol[n] = [float(col.min()), float(col.max())]
        if n.startswith(("d_", "DR")) and (col.abs() > lm).any():
            viol[n] = [float(col.min()), float(col.max())]
        if n.startswith("rholen") and not col.between(0, 5).all():
            viol[n] = [float(col.min()), float(col.max())]
    res["checks"]["ranges"] = {"violations": viol, "pass": not viol}
    res["checks"]["dimensions"] = {m: len(model_feature_names(m)) for m in ("A", "A-al", "B", "C-noD", "C")}
    res["checks"]["dimensions_pass"] = res["checks"]["dimensions"] == {"A": 30, "A-al": 34, "B": 49, "C-noD": 44, "C": 71}
    # B-shuf: non-pairing features identical
    shuf = [c for c in feats.columns if c.startswith("shuf__")]
    nonpair = [c[6:] for c in shuf if c[6:] in ("DRS_e", "DRC_e", "DRS_x", "DRC_x", "sigma_L")]
    same = all(np.allclose(feats[f"shuf__{c}"], feats[c]) for c in nonpair)
    changed = int((~np.isclose(feats["shuf__d_e_max"], feats["d_e_max"])).sum())
    res["checks"]["B_shuf"] = {"response_level_terms_identical": same, "responses_where_d_e_max_changed": changed,
                               "pass": same}
    # missing-value handling on a real response
    import spacy

    from hallucination_mg.pipeline import unit_features

    nlp = spacy.load("en_core_web_sm", exclude=["ner"])
    u = next(x for x in units if len(x.sentences) >= 3 and all(x.claims))
    u.claims = [[] if i == 1 else c for i, c in enumerate(u.claims)]
    f2, S2, _ = unit_features(u, tok, cfg["evidence"], nlp, lookup)
    u.claims = [[] for _ in u.claims]
    f3, _, _ = unit_features(u, tok, cfg["evidence"], nlp, lookup)
    res["checks"]["missing_values"] = {
        "one_sentence_without_claims_z0": f2["z0"], "row_defaults_ok": bool(S2[1, 8] == 1.0 and S2[1, 9] == 0.0 and S2[1, 4] == S2[1, 0]),
        "all_missing_nan_pools": bool(np.isnan(f3["c_e_min"]) and np.isnan(f3["d_e_max"]) and np.isnan(f3["phi_min_min"])),
        "all_missing_sentence_level_finite": bool(np.isfinite(f3["s_e_min"]) and np.isfinite(f3["DRS_e"])),
        "pass": bool(f2["z0"] == 1 / len(u.sentences) and S2[1, 8] == 1.0 and np.isnan(f3["c_e_min"]))}
    res["pass"] = all(v.get("pass", True) for v in res["checks"].values() if isinstance(v, dict)) and res["checks"]["dimensions_pass"]
    atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / "G6_features.json", res)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["devpilot"]))
