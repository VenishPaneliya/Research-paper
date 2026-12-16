"""Metrics (SAP §2). Discrimination and calibration are reported separately."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def nll(p, y, eps: float = 1e-6) -> float:
    p, y = np.clip(np.asarray(p, float), eps, 1 - eps), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _bin_ids(p: np.ndarray, bins: int, scheme: str) -> np.ndarray:
    """Equal-width bins, or equal-mass bins with quantile edges (ties always share a bin)."""
    if scheme == "width":
        edges = np.linspace(0, 1, bins + 1)
    elif scheme == "mass":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    else:
        raise ValueError(scheme)
    return np.searchsorted(edges[1:-1], p, side="right")


def ece(p, y, bins: int = 15, scheme: str = "mass") -> float:
    """Expected Calibration Error. scheme='mass' (equal-mass bins, primary) or 'width'."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    n = len(p)
    ids = _bin_ids(p, bins, scheme)
    total = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            total += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_table(p, y, bins: int = 15, scheme: str = "mass"):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ids = _bin_ids(p, bins, scheme)
    rows = []
    for b in range(bins):
        m = ids == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "conf": float(p[m].mean()), "acc": float(y[m].mean())})
    return rows


def at_threshold(p, y, theta: float) -> dict:
    yhat = (np.asarray(p) >= theta).astype(int)
    y = np.asarray(y).astype(int)
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tp = int(((yhat == 1) & (y == 1)).sum())
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "mcc": matthews_corrcoef(y, yhat), "fpr": fp / max(1, fp + tn), "fnr": fn / max(1, fn + tp),
            "threshold": theta}


def all_metrics(p, y, theta: float = 0.5, bins: int = 15) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    out = {"n": int(len(y)), "prevalence": float(y.mean()),
           "auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
           "brier": brier(p, y), "nll": nll(p, y), "ece_mass": ece(p, y, bins, "mass"),
           "ece_width": ece(p, y, bins, "width")}
    out.update(at_threshold(p, y, theta))
    return out
