"""Cluster (grouped) paired bootstrap, Holm correction and SAP outcome categories (SAP §1, §3, §5)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def cluster_bootstrap_indices(cluster_ids, B: int, seed: int) -> list[np.ndarray]:
    """Resample clusters (e.g. source_id) with replacement; returns row-index arrays. Shared by all methods."""
    cluster_ids = np.asarray(cluster_ids)
    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    rows_of = [np.flatnonzero(inv == c) for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([rows_of[c] for c in pick]))
    return out


def paired_diff(metric: Callable, pa, pb, y, idx_list, higher_is_better: bool = True, alpha: float = 0.05) -> dict:
    """Δ = metric(A) - metric(B) with percentile CI and one-sided bootstrap p-value (H1: Δ > 0 if
    higher_is_better else Δ < 0)."""
    pa, pb, y = map(np.asarray, (pa, pb, y))
    point = metric(pa, y) - metric(pb, y)
    diffs = []
    for idx in idx_list:
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(metric(pa[idx], yy) - metric(pb[idx], yy))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p_one = float(np.mean(diffs <= 0) if higher_is_better else np.mean(diffs >= 0))
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_one_sided": p_one,
            "n_boot": int(len(diffs)), "diffs": diffs}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def outcome_category(diffs: np.ndarray, sesoi: float, alpha_adj: float, higher_is_better: bool = True) -> str:
    """SAP §5 classification from bootstrap differences (sign-normalised so that improvement is > 0)."""
    d = np.asarray(diffs) if higher_is_better else -np.asarray(diffs)
    point = float(np.median(d))
    lo_one = float(np.quantile(d, alpha_adj))
    lo90, hi90 = np.quantile(d, [0.05, 0.95])
    if lo_one > 0 and point >= sesoi:
        return "Supported"
    if lo_one > 0 and point < sesoi:
        return "Significant, not practically meaningful"
    if lo90 > -sesoi and hi90 < sesoi:
        return "Practically equivalent"
    return "Inconclusive"
