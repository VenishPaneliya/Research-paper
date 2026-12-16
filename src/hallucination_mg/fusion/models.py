"""Fusion models (Eqs. 28-32; fusion_model_architecture.md). All tiny; trained on CPU.

MLP-s  : Linear(F,H) -> ReLU -> Dropout(p) -> Linear(H,1)          params = H(F+2)+1
SET    : per-sentence Linear(d_s,H)+ReLU; sentence head Linear(H,1); attention vector w_a (H, no bias);
         output Linear(H+1+d_g, 1)                                   params = H(d_s+4)+d_g+3
Gated D: gate Linear(5,1) ; response Linear(9,1)                     params = 16
LR     : scikit-learn LogisticRegression (F+1 params) -- see training/train.py
"""
from __future__ import annotations

import torch
from torch import nn

P_STAR_MLP = 2337
P_STAR_SET = 541


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mlp_params(F: int, H: int) -> int:
    return H * (F + 2) + 1


def matched_width(F: int, target: int = P_STAR_MLP) -> int:
    return min(range(1, 4000), key=lambda H: (abs(mlp_params(F, H) - target), H))


def set_params(d_s: int, d_g: int, H: int) -> int:
    return H * (d_s + 4) + d_g + 3


def matched_set_width(d_s: int, d_g: int, target: int = P_STAR_SET) -> int:
    return min(range(1, 1000), key=lambda H: (abs(set_params(d_s, d_g, H) - target), H))


class MLPFusion(nn.Module):
    def __init__(self, F: int, H: int, dropout: float = 0.0, prior_logit: float = 0.0):
        super().__init__()
        self.l1, self.act, self.drop, self.l2 = nn.Linear(F, H), nn.ReLU(), nn.Dropout(dropout), nn.Linear(H, 1)
        with torch.no_grad():
            self.l2.bias.fill_(prior_logit)

    def forward(self, x):  # x: [B,F] standardized
        return self.l2(self.drop(self.act(self.l1(x)))).squeeze(-1)


class SetFusion(nn.Module):
    def __init__(self, d_s: int, d_g: int, H: int, dropout: float = 0.1, prior_logit: float = 0.0):
        super().__init__()
        self.enc, self.act, self.drop = nn.Linear(d_s, H), nn.ReLU(), nn.Dropout(dropout)
        self.sent_head = nn.Linear(H, 1)
        self.w_a = nn.Parameter(torch.zeros(H))  # zero init -> masked mean pooling at start
        self.out = nn.Linear(H + 1 + d_g, 1)
        with torch.no_grad():
            self.out.bias.fill_(prior_logit)

    def forward(self, U, mask, G):
        """U: [B,n,d_s], mask: [B,n] bool (True = real sentence), G: [B,d_g] -> (z [B], t [B,n])."""
        h = self.drop(self.act(self.enc(U)))
        t = self.sent_head(h).squeeze(-1)
        a = (h @ self.w_a).masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(a, dim=1)
        pooled = (alpha.unsqueeze(-1) * h).sum(1)
        tmax = t.masked_fill(~mask, float("-inf")).max(1).values
        z = self.out(torch.cat([pooled, tmax.unsqueeze(-1), G], dim=-1)).squeeze(-1)
        return z, t


class GatedFusion(nn.Module):
    """Model D (Eq. 32). Inputs per sentence: gate features [phi_min,kappa,omega,mu,J], p_e, phat_e, p_x, phat_x."""

    def __init__(self, d_r: int = 5):
        super().__init__()
        self.gate = nn.Linear(5, 1)
        self.resp = nn.Linear(4 + d_r, 1)

    def forward(self, gate_x, p_e, phat_e, p_x, phat_x, mask, R):
        g = torch.sigmoid(self.gate(gate_x).squeeze(-1))
        pbar = g * phat_e + (1 - g) * p_e
        big = torch.finfo(pbar.dtype).max
        pmin = pbar.masked_fill(~mask, big).min(1).values
        pmean = (pbar * mask).sum(1) / mask.sum(1).clamp(min=1)
        pxmax = p_x.masked_fill(~mask, -big).max(1).values
        phxmax = phat_x.masked_fill(~mask, -big).max(1).values
        return self.resp(torch.cat([torch.stack([pmin, pmean, pxmax, phxmax], -1), R], -1)).squeeze(-1), g
