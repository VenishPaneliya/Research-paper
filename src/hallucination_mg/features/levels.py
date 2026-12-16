"""Chunk aggregation and level scores (Eqs. 7-11)."""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-4
LOGIT_MAX = math.log((1 - EPS) / EPS)  # 9.2102...


def clipped_logit(p):
    """Eq. 11: logit of p clipped to [eps, 1-eps]."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def entropy3(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / math.log(3))


def entropy2(p: float) -> float:
    if p <= 0 or p >= 1:
        return 0.0
    return float(-(p * math.log(p) + (1 - p) * math.log(1 - p)) / math.log(2))


def aggregate_v1(P: np.ndarray) -> tuple[float, float, float, float]:
    """P: [K,3] (E,N,X) per chunk -> (e, x, n, u)  (Eqs. 7-8)."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or P.shape[0] == 0:
        raise ValueError(f"bad shape {P.shape}")
    e, x = float(P[:, 0].max()), float(P[:, 2].max())
    k = int(np.argmax(np.maximum(P[:, 0], P[:, 2])))
    return e, x, float(P[k, 1]), entropy3(P[k])


def aggregate_v2(S: np.ndarray) -> tuple[float, float]:
    """S: [K] support probs -> (e, u); decisive chunk = most supportive chunk (V2 has no X channel)."""
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    k = int(np.argmax(S))
    return float(S[k]), entropy2(float(S[k]))


def response_from_windows(win: np.ndarray) -> tuple[float, float, float, float, int]:
    """win: [m_R,4] (e,x,n,u) per window -> r (Eq. 9) and trunc flag."""
    win = np.asarray(win, dtype=np.float64)
    return float(win[:, 0].min()), float(win[:, 1].max()), float(win[:, 2].mean()), float(win[:, 3].max()), int(len(win) > 1)
