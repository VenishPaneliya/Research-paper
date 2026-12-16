"""Fixed aggregation baselines (E4). Each returns a HALLUCINATION score in [0,1] (higher = more likely
hallucinated) from cached level scores. These are re-implementations of the competitors' aggregation
RULES on our identical scores, not the original systems.

Inputs: r (e,x,n,u); P [n,4]; Q list of [k_i,4] (e,x,n,u).
"""
from __future__ import annotations

import numpy as np


def _claims(Q):
    q = [x for x in Q if len(x)]
    return np.concatenate(q) if q else np.zeros((0, 4))


def claim_mean(r, P, Q):          # FActScore-style: 1 - mean support
    q = _claims(Q)
    return 1 - float(q[:, 0].mean()) if len(q) else 1 - float(P[:, 0].mean())


def claim_min(r, P, Q):            # weakest claim
    q = _claims(Q)
    return 1 - float(q[:, 0].min()) if len(q) else 1 - float(P[:, 0].min())


def claim_product(r, P, Q):        # independence: P(all supported)
    q = _claims(Q)
    return 1 - float(np.prod(q[:, 0])) if len(q) else 1 - float(np.prod(P[:, 0]))


def claim_geomean(r, P, Q):
    q = _claims(Q)
    v = q[:, 0] if len(q) else P[:, 0]
    return 1 - float(np.exp(np.log(np.clip(v, 1e-6, 1)).mean()))


def any_contradiction(r, P, Q, tau: float = 0.5):  # veto rule (soft score = max contradiction)
    q = _claims(Q)
    return float(q[:, 1].max()) if len(q) else float(P[:, 1].max())


def halldetect_fed(r, P, Q):
    """HallDetect: claim score = max_k P_E - max_k P_X (here e - x); FED = 1 - geomean(scores), forced to 1
    if any score <= 0. (geomean over positive scores)."""
    q = _claims(Q)
    if not len(q):
        q = P
    s = q[:, 0] - q[:, 1]
    if np.any(s <= 0):
        return 1.0
    return float(1 - np.exp(np.log(s).mean()))


def rt4chart_precedence(r, P, Q):
    """RT4CHART-style precedence on argmax labels: any contradicted or baseless claim flags the answer.
    Soft version for ranking: max over claims of (1 - P_E) -> equals claim_min on labels; we keep the
    label rule: 1 if any claim argmax in {X, N}, else max(1-e) (tie-break for ranking)."""
    q = _claims(Q)
    if not len(q):
        q = P
    lab = np.argmax(q[:, [0, 2, 1]], axis=1)  # 0=E,1=X,2=N over (e,x,n)
    return 1.0 if np.any(lab != 0) else float((1 - q[:, 0]).max())


def enoki_max_threshold(r, P, Q):
    """Enoki-style: hallucination prob of a fact = P_N + P_X at the best chunk ~ 1 - e; response = max over facts."""
    q = _claims(Q)
    return float((1 - q[:, 0]).max()) if len(q) else float((1 - P[:, 0]).max())


def sentence_max(r, P, Q):
    return float((1 - P[:, 0]).max())


def response_only(r, P, Q):
    return 1 - float(r[0])


RULES = {f.__name__: f for f in (claim_mean, claim_min, claim_product, claim_geomean, any_contradiction,
                                  halldetect_fed, rt4chart_precedence, enoki_max_threshold, sentence_max, response_only)}
