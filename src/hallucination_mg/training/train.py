"""Training (Alg. 11; training_objective_and_optimization.md).

Unweighted BCE (calibration-preserving), AdamW, early stopping on DEV NLL (patience 25, max 300
epochs), best checkpoint restored, gradient clipping 5.0, CPU float32, deterministic algorithms.
LR baseline: scikit-learn L2 logistic regression (lbfgs).
Stage 5 runs only SMOKE tests; the 36-setting grid is executed in Stage 6.
"""
from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from ..fusion.models import MLPFusion, SetFusion, param_count


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        mean = np.nanmean(X, axis=0)
        mean = np.where(np.isnan(mean), 0.0, mean)
        Xi = np.where(np.isnan(X), mean, X)
        std = np.maximum(Xi.std(axis=0), 1e-6)
        return cls(mean, std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xi = np.where(np.isnan(X), self.mean, X)  # impute with FIT means (Stage 4 §3)
        out = (Xi - self.mean) / self.std
        if not np.all(np.isfinite(out)):
            raise ValueError("non-finite standardized features")
        return out.astype(np.float32)

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def _bce():
    return nn.BCEWithLogitsLoss()


def _nll_np(z, y):
    p = 1 / (1 + np.exp(-z))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train_mlp(Xf, yf, Xd, yd, H: int, lr: float, wd: float, dropout: float, seed: int,
              max_epochs: int = 300, patience: int = 25, batch: int = 256, clip: float = 5.0):
    set_determinism(seed)
    prior = math.log(max(yf.mean(), 1e-3) / max(1 - yf.mean(), 1e-3))
    model = MLPFusion(Xf.shape[1], H, dropout, prior)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xf_t, yf_t, Xd_t = torch.tensor(Xf), torch.tensor(yf, dtype=torch.float32), torch.tensor(Xd)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xf_t), generator=g)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = _bce()(model(Xf_t[idx]), yf_t[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        model.eval()
        with torch.no_grad():
            dn = _nll_np(model(Xd_t).numpy(), yd)
        hist.append(dn)
        if dn < best - 1e-7:
            best, best_state, bad = dn, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_dev_nll": best, "epochs": len(hist), "history": hist, "params": param_count(model)}


def pad_sets(S_list, G, mask_list=None):
    n_max = max(len(s) for s in S_list)
    d = S_list[0].shape[1]
    U = np.zeros((len(S_list), n_max, d), np.float32)
    M = np.zeros((len(S_list), n_max), bool)
    for i, s in enumerate(S_list):
        U[i, :len(s)] = s
        M[i, :len(s)] = True
    return torch.tensor(U), torch.tensor(M), torch.tensor(np.asarray(G, np.float32))


def train_set(Uf, Mf, Gf, yf, Ysf, Ud, Md, Gd, yd, H: int, lr: float, wd: float, lambda_s: float, seed: int,
              dropout: float = 0.1, max_epochs: int = 300, patience: int = 25, batch: int = 128, clip: float = 5.0):
    """Ysf: [B,n_max] sentence labels (float; padding ignored by mask)."""
    set_determinism(seed)
    prior = math.log(max(yf.mean(), 1e-3) / max(1 - yf.mean(), 1e-3))
    model = SetFusion(Uf.shape[2], Gf.shape[1], H, dropout, prior)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    yf_t = torch.tensor(yf, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(yf_t), generator=g)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            z, t = model(Uf[idx], Mf[idx], Gf[idx])
            loss = _bce()(z, yf_t[idx])
            if lambda_s > 0:
                m = Mf[idx].float()
                loss = loss + lambda_s * (bce_none(t, Ysf[idx]) * m).sum() / m.sum().clamp(min=1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        model.eval()
        with torch.no_grad():
            dn = _nll_np(model(Ud, Md, Gd)[0].numpy(), yd)
        hist.append(dn)
        if dn < best - 1e-7:
            best, best_state, bad = dn, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_dev_nll": best, "epochs": len(hist), "params": param_count(model)}


def train_lr(Xf, yf, C: float) -> LogisticRegression:
    return LogisticRegression(C=C, solver="lbfgs", max_iter=10000, tol=1e-6).fit(Xf, yf)


def grid(cfg_grid: dict) -> list[dict]:
    keys = list(cfg_grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(cfg_grid[k] for k in keys))]


def save_checkpoint(model: nn.Module, meta: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load_mlp_checkpoint(path: str | Path) -> MLPFusion:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    m = MLPFusion(meta["F"], meta["H"], meta.get("dropout", 0.0))
    m.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    m.eval()
    return m
