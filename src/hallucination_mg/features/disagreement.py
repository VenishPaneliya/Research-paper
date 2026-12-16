"""Cross-granularity disagreement (Eqs. 17-24), masked pooling (Eq. 25) and the exact
Stage 4 feature lists (tensor_and_feature_specification.md §3-4).

Inputs per response (V1):
  r      : (e, x, n, u) response level + trunc flag
  P      : [n,4] sentence (e,x,n,u)
  Q      : list of n arrays [k_i,4] claim (e,x,n,u)   (k_i may be 0)
  qual   : list of n dicts from quality.sentence_quality (NaN dict when k_i = 0)
For V2 pass has_x=False: x and n columns are ignored and the reduced feature list is produced.
Missing pooled values are NaN here; imputation with FIT-split means happens in build.py.
"""
from __future__ import annotations

import math

import numpy as np

from .levels import EPS, clipped_logit

G_R = ["r_e", "r_x", "r_n", "r_u", "r_trunc"]
G_S = ["s_e_min", "s_e_mean", "s_e_max", "s_x_max", "s_x_mean", "s_n_mean", "s_n_max", "s_u_mean", "s_u_max",
       "s_e_sd", "s_share_e_lt_.5", "s_share_x_gt_.5"]
G_C = ["c_e_min", "c_e_mean", "c_e_max", "c_x_max", "c_x_mean", "c_n_mean", "c_n_max", "c_u_mean", "c_u_max",
       "c_e_sd", "c_share_e_lt_.5", "c_share_x_gt_.5", "z0"]
G_AL = ["al_phat_e_mean", "al_phat_e_max", "al_phat_x_mean", "al_phat_x_min"]
G_D = ["d_e_max", "d_e_mean", "d_e_min", "d_e_absmean", "d_x_max", "d_x_mean", "Dp_max", "Dp_mean", "Dm_max",
       "Dm_mean", "J_max", "J_mean", "W_max", "W_mean", "DRS_e", "DRC_e", "DRS_x", "DRC_x", "sigma_L"]
G_Q = ["phi_min_min", "phi_min_mean", "phix_max_max", "phix_max_mean", "kappa_min", "kappa_mean", "kappax_max",
       "clex_min", "clex_mean", "cnum_min", "mu_share", "omega_share", "rholen_mean", "rholen_max"]
G_QD = ["Dp_phi_max", "Dp_phi_mean", "Dp_nphi_max", "Dp_nphi_mean", "Dm_kap_max", "Dm_kap_mean", "Dm_nkap_max",
        "Dm_nkap_mean"]
GROUPS = {"R": G_R, "S": G_S, "C": G_C, "AL": G_AL, "D": G_D, "Q": G_Q, "QD": G_QD}
SENT_RAW = ["p_e", "p_x", "p_n", "p_u", "phat_e", "phat_x", "qbar_e", "qbar_u", "k0"]
SENT_D = ["d_e", "d_e_abs", "d_x", "Dp", "Dm", "J", "W"]
SENT_Q = ["phi_min", "phix_max", "kappa", "kappax", "clex", "cnum", "mu", "omega", "rholen"]
SENT_QD = ["Dp_phi", "Dp_nphi", "Dm_kap", "Dm_nkap"]
GLOB_D = ["DRS_e", "DRC_e", "DRS_x", "DRC_x", "sigma_L"]

_X_FEATURES = {"r_x", "r_n", "s_x_max", "s_x_mean", "s_n_mean", "s_n_max", "s_share_x_gt_.5", "c_x_max", "c_x_mean",
               "c_n_mean", "c_n_max", "c_share_x_gt_.5", "al_phat_x_mean", "al_phat_x_min", "d_x_max", "d_x_mean",
               "DRS_x", "DRC_x"}


def group_names(group: str, has_x: bool = True) -> list[str]:
    names = GROUPS[group]
    return names if has_x else [n for n in names if n not in _X_FEATURES]


# ---- masked pooling (Eq. 25) -------------------------------------------------------------
def _pool(v: np.ndarray, how: str) -> float:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    if how == "min":
        return float(v.min())
    if how == "max":
        return float(v.max())
    if how == "mean":
        return float(v.mean())
    if how == "sd":
        return float(v.std()) if v.size > 1 else 0.0
    if how == "top2":
        return float(np.sort(v)[-2:].mean())
    raise ValueError(how)


def _js(p: np.ndarray, q: np.ndarray) -> float:
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(a / b), 0.0)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _norm(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64) + EPS
    return v / v.sum()


def sentence_disagreement(p: np.ndarray, q: np.ndarray, has_x: bool = True) -> dict:
    """p: (e,x,n,u) for the sentence; q: [k,4] its claims (k >= 1). Eqs. 17-21."""
    pe, px, pn = float(p[0]), float(p[1]), float(p[2])
    he = float(q[:, 0].min())
    hx = float(q[:, 1].max()) if has_x else float("nan")
    d = {"phat_e": he, "phat_x": hx}
    d["d_e"] = float(clipped_logit(pe) - clipped_logit(he))
    d["d_e_abs"] = abs(d["d_e"])
    d["d_x"] = float(clipped_logit(hx) - clipped_logit(px)) if has_x else float("nan")
    d["Dp"] = pe * (1 - he)
    d["Dm"] = (1 - pe) * he
    if has_x:
        d["J"] = _js(_norm([pe, pn, px]), _norm([he, max(0.0, 1 - he - hx), hx]))
    else:
        d["J"] = _js(_norm([pe, 1 - pe]), _norm([he, 1 - he]))
    d["W"] = float(q[:, 0].max() - q[:, 0].min()) if len(q) > 1 else 0.0
    return d


def response_features(r: tuple, P: np.ndarray, Q: list[np.ndarray], qual: list[dict], has_x: bool = True,
                      shuffle_seed: int | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return (pooled feature dict over ALL groups, per-sentence matrix [n, 29], global vector [10]).

    Per-sentence columns follow SENT_RAW + SENT_D + SENT_Q + SENT_QD; global = G_R + GLOB_D.
    shuffle_seed: B-shuf control -- permute claim-set <-> sentence assignment (and their quality dicts).
    """
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    Q = [np.asarray(q, dtype=np.float64).reshape(-1, 4) for q in Q]
    if shuffle_seed is not None and n >= 2:
        perm = np.random.default_rng(shuffle_seed).permutation(n)
        Q = [Q[j] for j in perm]
        qual = [qual[j] for j in perm]
    r_e, r_x, r_n, r_u, trunc = r
    f: dict[str, float] = {"r_e": r_e, "r_x": r_x, "r_n": r_n, "r_u": r_u, "r_trunc": float(trunc)}
    # G-S
    f.update({"s_e_min": _pool(P[:, 0], "min"), "s_e_mean": _pool(P[:, 0], "mean"), "s_e_max": _pool(P[:, 0], "max"),
              "s_x_max": _pool(P[:, 1], "max"), "s_x_mean": _pool(P[:, 1], "mean"), "s_n_mean": _pool(P[:, 2], "mean"),
              "s_n_max": _pool(P[:, 2], "max"), "s_u_mean": _pool(P[:, 3], "mean"), "s_u_max": _pool(P[:, 3], "max"),
              "s_e_sd": _pool(P[:, 0], "sd"), "s_share_e_lt_.5": float((P[:, 0] < 0.5).mean()),
              "s_share_x_gt_.5": float((P[:, 1] > 0.5).mean())})
    # G-C
    allq = np.concatenate([q for q in Q if len(q)], axis=0) if any(len(q) for q in Q) else np.zeros((0, 4))
    k = np.array([len(q) for q in Q])
    m = k >= 1
    f.update({"c_e_min": _pool(allq[:, 0], "min"), "c_e_mean": _pool(allq[:, 0], "mean"), "c_e_max": _pool(allq[:, 0], "max"),
              "c_x_max": _pool(allq[:, 1], "max"), "c_x_mean": _pool(allq[:, 1], "mean"), "c_n_mean": _pool(allq[:, 2], "mean"),
              "c_n_max": _pool(allq[:, 2], "max"), "c_u_mean": _pool(allq[:, 3], "mean"), "c_u_max": _pool(allq[:, 3], "max"),
              "c_e_sd": _pool(allq[:, 0], "sd") if len(allq) else float("nan"),
              "c_share_e_lt_.5": float((allq[:, 0] < 0.5).mean()) if len(allq) else float("nan"),
              "c_share_x_gt_.5": float((allq[:, 1] > 0.5).mean()) if len(allq) else float("nan"),
              "z0": float((~m).mean())})
    # per-sentence matrix
    rows = []
    for i in range(n):
        p = P[i]
        if m[i]:
            dd = sentence_disagreement(p, Q[i], has_x)
            qbar_e, qbar_u = float(Q[i][:, 0].mean()), float(Q[i][:, 3].mean())
            qq = qual[i]
            phi, kap = qq["phi_min"], qq["kappa"]
            qd = {"Dp_phi": dd["Dp"] * phi, "Dp_nphi": dd["Dp"] * (1 - phi), "Dm_kap": dd["Dm"] * kap, "Dm_nkap": dd["Dm"] * (1 - kap)}
            k0 = 0.0
        else:  # m_i = 0: claim-implied verdict defaults to the sentence verdict; D, QD = 0; Q = NaN (imputed later)
            dd = {"phat_e": p[0], "phat_x": p[1], "d_e": 0.0, "d_e_abs": 0.0, "d_x": 0.0, "Dp": 0.0, "Dm": 0.0, "J": 0.0, "W": 0.0}
            qbar_e, qbar_u, qq = p[0], p[3], {k_: float("nan") for k_ in SENT_Q}
            qd = {k_: 0.0 for k_ in SENT_QD}
            k0 = 1.0
        raw = [p[0], p[1], p[2], p[3], dd["phat_e"], dd["phat_x"], qbar_e, qbar_u, k0]
        rows.append(raw + [dd[c] for c in SENT_D] + [qq[c] for c in SENT_Q] + [qd[c] for c in SENT_QD])
    S = np.asarray(rows, dtype=np.float64)
    col = {c: j for j, c in enumerate(SENT_RAW + SENT_D + SENT_Q + SENT_QD)}
    Sm = S[m]
    # G-AL
    f.update({"al_phat_e_mean": _pool(Sm[:, col["phat_e"]], "mean"), "al_phat_e_max": _pool(Sm[:, col["phat_e"]], "max"),
              "al_phat_x_mean": _pool(Sm[:, col["phat_x"]], "mean"), "al_phat_x_min": _pool(Sm[:, col["phat_x"]], "min")})
    # G-D (sentence-claim pools over m_i = 1)
    f.update({"d_e_max": _pool(Sm[:, col["d_e"]], "max"), "d_e_mean": _pool(Sm[:, col["d_e"]], "mean"),
              "d_e_min": _pool(Sm[:, col["d_e"]], "min"), "d_e_absmean": _pool(Sm[:, col["d_e_abs"]], "mean"),
              "d_x_max": _pool(Sm[:, col["d_x"]], "max"), "d_x_mean": _pool(Sm[:, col["d_x"]], "mean"),
              "Dp_max": _pool(Sm[:, col["Dp"]], "max"), "Dp_mean": _pool(Sm[:, col["Dp"]], "mean"),
              "Dm_max": _pool(Sm[:, col["Dm"]], "max"), "Dm_mean": _pool(Sm[:, col["Dm"]], "mean"),
              "J_max": _pool(Sm[:, col["J"]], "max"), "J_mean": _pool(Sm[:, col["J"]], "mean"),
              "W_max": _pool(Sm[:, col["W"]], "max"), "W_mean": _pool(Sm[:, col["W"]], "mean")})
    # response-level disagreement (Eqs. 22-23)
    minq = float(allq[:, 0].min()) if len(allq) else float("nan")
    f["DRS_e"] = float(clipped_logit(r_e) - clipped_logit(P[:, 0].min()))
    f["DRC_e"] = float(clipped_logit(r_e) - clipped_logit(minq)) if len(allq) else float("nan")
    if has_x:
        f["DRS_x"] = float(clipped_logit(P[:, 1].max()) - clipped_logit(r_x))
        f["DRC_x"] = float(clipped_logit(allq[:, 1].max()) - clipped_logit(r_x)) if len(allq) else float("nan")
    else:
        f["DRS_x"] = f["DRC_x"] = float("nan")
    levels = [r_e, float(P[:, 0].mean())] + ([float(allq[:, 0].mean())] if len(allq) else [])
    f["sigma_L"] = float(np.std(levels))
    # G-Q and G-QD (pools over m_i = 1)
    f.update({"phi_min_min": _pool(Sm[:, col["phi_min"]], "min"), "phi_min_mean": _pool(Sm[:, col["phi_min"]], "mean"),
              "phix_max_max": _pool(Sm[:, col["phix_max"]], "max"), "phix_max_mean": _pool(Sm[:, col["phix_max"]], "mean"),
              "kappa_min": _pool(Sm[:, col["kappa"]], "min"), "kappa_mean": _pool(Sm[:, col["kappa"]], "mean"),
              "kappax_max": _pool(Sm[:, col["kappax"]], "max"), "clex_min": _pool(Sm[:, col["clex"]], "min"),
              "clex_mean": _pool(Sm[:, col["clex"]], "mean"), "cnum_min": _pool(Sm[:, col["cnum"]], "min"),
              "mu_share": _pool(Sm[:, col["mu"]], "mean"), "omega_share": _pool(Sm[:, col["omega"]], "mean"),
              "rholen_mean": _pool(Sm[:, col["rholen"]], "mean"), "rholen_max": _pool(Sm[:, col["rholen"]], "max")})
    for c in SENT_QD:
        f[f"{c}_max"] = _pool(Sm[:, col[c]], "max")
        f[f"{c}_mean"] = _pool(Sm[:, col[c]], "mean")
    glob = np.array([f[c] for c in G_R] + [f[c] for c in GLOB_D], dtype=np.float64)
    return f, S, glob


def model_feature_names(model: str, has_x: bool = True) -> list[str]:
    g = lambda name: group_names(name, has_x)  # noqa: E731
    base = g("R") + g("S") + g("C")
    spec = {"A": base, "A-al": base + g("AL"), "B": base + g("D"), "B-shuf": base + g("D"),
            "C-noD": base + g("Q"), "C": base + g("D") + g("Q") + g("QD"),
            "R": g("R"), "S": g("S"), "C-only": g("C"), "RS": g("R") + g("S"), "SC": g("S") + g("C"),
            "RC": g("R") + g("C")}
    return spec[model]


def random_features(S_raw_std: np.ndarray, fA_std: np.ndarray, n_proj: int, seed: int = 7) -> np.ndarray:
    """G-RF: tanh(Ω u_i) pooled by max & mean over sentences, plus tanh(ω·f^A). Fixed seed."""
    rng = np.random.default_rng(seed)
    d = S_raw_std.shape[1]
    omega = rng.normal(0, 1 / math.sqrt(d), size=(n_proj, d))
    w = rng.normal(0, 1 / math.sqrt(fA_std.shape[0]), size=fA_std.shape[0])
    v = np.tanh(S_raw_std @ omega.T)
    return np.concatenate([v.max(0), v.mean(0), [math.tanh(float(w @ fA_std))]])
