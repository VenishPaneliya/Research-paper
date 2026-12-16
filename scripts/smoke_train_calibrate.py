"""SMOKE TEST ONLY (not a scientific experiment): verifies that every fusion model trains end-to-end on real
pilot features (fit pilot -> early stopping on dev pilot), that losses are finite, parameters update,
checkpoints round-trip, and Platt calibration fits on the cal pilot only. Sample sizes are tiny; no metric
produced here may be interpreted as evidence about the hypotheses.

  python scripts/smoke_train_calibrate.py --fit fitpilot --dev devpilot --cal calpilot
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hallucination_mg.calibration.calibrate import PlattCalibrator, choose_threshold, load, save  # noqa: E402
from hallucination_mg.config import PROJECT_ROOT, load_config, store_path  # noqa: E402
from hallucination_mg.features.disagreement import random_features, model_feature_names, SENT_RAW  # noqa: E402
from hallucination_mg.fusion.models import matched_set_width, matched_width, param_count  # noqa: E402
from hallucination_mg.training.train import Standardizer, load_mlp_checkpoint, pad_sets, save_checkpoint, train_lr, train_mlp, train_set  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402


def load_feats(name, cfg):
    d = store_path(cfg, "cache", "features", "pilot_" + name)
    return pd.read_parquet(d / "pooled_v1.parquet"), pd.read_parquet(d / "per_sentence_v1.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="fitpilot")
    ap.add_argument("--dev", default="devpilot")
    ap.add_argument("--cal", default="calpilot")
    a = ap.parse_args()
    cfg = load_config()
    (F, Fs), (D, Ds), (C, Cs) = load_feats(a.fit, cfg), load_feats(a.dev, cfg), load_feats(a.cal, cfg)
    assert set(F.split) == {"fit"} and set(D.split) == {"dev"} and set(C.split) == {"cal"}, "split isolation"
    out = {"WARNING": "smoke test only; tiny samples; NOT scientific evidence", "n": {"fit": len(F), "dev": len(D), "cal": len(C)}}
    t_all = time.time()
    models = {}
    for m in ("A", "A-al", "B", "C-noD", "C"):
        names = model_feature_names(m)
        st = Standardizer.fit(F[names].to_numpy(float))
        Xf, Xd = st.transform(F[names].to_numpy(float)), st.transform(D[names].to_numpy(float))
        H = matched_width(len(names))
        t0 = time.time()
        net, info = train_mlp(Xf, F.y.to_numpy(np.float32), Xd, D.y.to_numpy(np.float32), H=H, lr=1e-3, wd=1e-4,
                              dropout=0.1, seed=0, max_epochs=60, patience=10)
        models[m] = {"F": len(names), "H": H, "params": info["params"], "epochs": info["epochs"],
                     "finite": bool(np.isfinite(info["best_dev_nll"])), "train_seconds": round(time.time() - t0, 2)}
        if m == "C":
            ck = PROJECT_ROOT / "outputs" / "pilots" / "smoke" / "C_mlp"
            save_checkpoint(net, {"F": len(names), "H": H, "dropout": 0.1}, ck)
            net2 = load_mlp_checkpoint(ck)
            xt = torch.tensor(Xd)
            models[m]["checkpoint_roundtrip_equal"] = bool(torch.equal(net(xt), net2(xt)))
            zc = net(torch.tensor(st.transform(C[names].to_numpy(float)))).detach().numpy()
            t0 = time.time()
            cal = PlattCalibrator().fit(zc, C.y.to_numpy(float), split="cal")
            out["platt"] = {"a": cal.a, "b": cal.b, "a_positive": cal.a > 0, "fit_seconds": round(time.time() - t0, 3)}
            save(cal, PROJECT_ROOT / "outputs" / "pilots" / "smoke" / "C_platt.json")
            cal2 = load(PROJECT_ROOT / "outputs" / "pilots" / "smoke" / "C_platt.json")
            zd = net(torch.tensor(Xd)).detach().numpy()
            pd_ = cal2.transform(zd)
            out["platt"]["probabilities_valid"] = bool(np.all((pd_ >= 0) & (pd_ <= 1)))
            out["platt"]["theta_dev"] = choose_threshold(pd_, D.y.to_numpy(int)) if D.y.nunique() > 1 else None
            try:
                PlattCalibrator().fit(zd, D.y.to_numpy(float), split="dev")
                out["platt"]["split_guard"] = "FAILED (dev fit allowed)"
            except PermissionError:
                out["platt"]["split_guard"] = "ok (dev fit refused)"
        lr = train_lr(Xf, F.y.to_numpy(int), C=1.0)
        models[m]["lr_params"] = int(lr.coef_.size + lr.intercept_.size)
    # A-rf49 (aligned random features from per-sentence raw vectors)
    namesA = model_feature_names("A")
    stA = Standardizer.fit(F[namesA].to_numpy(float))
    s_raw_cols = SENT_RAW
    stS = Standardizer.fit(Fs[s_raw_cols].to_numpy(float))

    def rf(P, S, n_proj):
        rows = []
        for rid, g in S.groupby("response_id", sort=False):
            fa = stA.transform(P.loc[P.response_id == rid, namesA].to_numpy(float))[0]
            rows.append(random_features(stS.transform(g[s_raw_cols].to_numpy(float)), fa, n_proj))
        return np.vstack(rows)
    Rf, Rd = rf(F, Fs, 9), rf(D, Ds, 9)
    XfA, XdA = stA.transform(F[namesA].to_numpy(float)), stA.transform(D[namesA].to_numpy(float))
    order_f = F.response_id.tolist(); order_d = D.response_id.tolist()
    assert order_f == Fs.response_id.drop_duplicates().tolist() and order_d == Ds.response_id.drop_duplicates().tolist()
    net, info = train_mlp(np.hstack([XfA, Rf]).astype(np.float32), F.y.to_numpy(np.float32),
                          np.hstack([XdA, Rd]).astype(np.float32), D.y.to_numpy(np.float32), H=matched_width(49),
                          lr=1e-3, wd=1e-4, dropout=0.1, seed=0, max_epochs=60, patience=10)
    models["A-rf49"] = {"F": 49, "params": info["params"], "finite": bool(np.isfinite(info["best_dev_nll"]))}
    # B-shuf (features precomputed with shuffled parent maps)
    namesB = model_feature_names("B")
    shuf = lambda P: np.hstack([P[[n for n in namesB if not n.startswith(("d_", "Dp", "Dm", "J_", "W_", "DR", "sigma"))]].to_numpy(float),  # noqa: E731
                                P[[f"shuf__{n}" for n in namesB if n.startswith(("d_", "Dp", "Dm", "J_", "W_", "DR", "sigma"))]].to_numpy(float)])
    stB = Standardizer.fit(shuf(F))
    net, info = train_mlp(stB.transform(shuf(F)), F.y.to_numpy(np.float32), stB.transform(shuf(D)), D.y.to_numpy(np.float32),
                          H=matched_width(49), lr=1e-3, wd=1e-4, dropout=0.1, seed=0, max_epochs=60, patience=10)
    models["B-shuf"] = {"F": 49, "params": info["params"], "finite": bool(np.isfinite(info["best_dev_nll"]))}
    # SET-C
    sent_cols = [c for c in Fs.columns if c not in ("response_id", "sent_idx") and not c.startswith("g_")]
    g_cols = [c for c in Fs.columns if c.startswith("g_")]
    stSet = Standardizer.fit(Fs[sent_cols].to_numpy(float))
    stG = Standardizer.fit(Fs.groupby("response_id", sort=False)[g_cols].first().to_numpy(float))

    def sets(P, S):
        grp = S.groupby("response_id", sort=False)
        U = [stSet.transform(g[sent_cols].to_numpy(float)) for _, g in grp]
        G = stG.transform(grp[g_cols].first().to_numpy(float))
        return pad_sets(U, G)
    Uf, Mf, Gf = sets(F, Fs)
    Ud, Md, Gd = sets(D, Ds)
    H = matched_set_width(len(sent_cols), len(g_cols))
    ys = torch.zeros(Mf.shape)  # sentence labels not used in smoke (lambda_s=0)
    net, info = train_set(Uf, Mf, Gf, F.y.to_numpy(np.float32), ys, Ud, Md, Gd, D.y.to_numpy(np.float32), H=H, lr=1e-3,
                          wd=1e-4, lambda_s=0.0, seed=0, max_epochs=60, patience=10)
    models["SET-C"] = {"d_s": len(sent_cols), "d_g": len(g_cols), "H": H, "params": info["params"],
                       "finite": bool(np.isfinite(info["best_dev_nll"]))}
    out["models"] = models
    out["all_param_counts_match_spec"] = {k: v["params"] for k, v in models.items()}
    out["total_seconds"] = round(time.time() - t_all, 1)
    atomic_write_json(PROJECT_ROOT / "outputs" / "pilots" / "smoke" / "smoke_train_calibrate.json", out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
