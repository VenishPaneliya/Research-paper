"""Calibration (Eqs. 36-38). Primary: Platt σ(a z + b). Secondary: temperature, isotonic, none.
Fit ONLY on the calibration split (enforced by the caller passing split names; see check_split)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

_EPS = 1e-12


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def check_split(split: str) -> None:
    if split != "cal":
        raise PermissionError(f"calibrators may only be fitted on the 'cal' split (got {split!r})")


class PlattCalibrator:
    name = "platt"

    def __init__(self, ridge: float = 1e-6):
        self.a, self.b, self.ridge = 1.0, 0.0, ridge

    def fit(self, z, y, split: str = "cal"):
        check_split(split)
        z, y = np.asarray(z, float), np.asarray(y, float)

        def obj(t):
            p = _sigmoid(t[0] * z + t[1])
            return _nll(p, y) + self.ridge * (t[0] - 1) ** 2

        res = minimize(obj, x0=[1.0, 0.0], method="L-BFGS-B")
        self.a, self.b = map(float, res.x)
        self.converged = bool(res.success)
        return self

    def transform(self, z):
        return _sigmoid(self.a * np.asarray(z, float) + self.b)

    def state(self):
        return {"name": self.name, "a": self.a, "b": self.b}


class TemperatureCalibrator:
    name = "temperature"

    def __init__(self):
        self.T = 1.0

    def fit(self, z, y, split: str = "cal"):
        check_split(split)
        z, y = np.asarray(z, float), np.asarray(y, float)
        res = minimize(lambda t: _nll(_sigmoid(z / t[0]), y), x0=[1.0], bounds=[(0.05, 20.0)], method="L-BFGS-B")
        self.T = float(res.x[0])
        return self

    def transform(self, z):
        return _sigmoid(np.asarray(z, float) / self.T)

    def state(self):
        return {"name": self.name, "T": self.T}


class IsotonicCalibrator:
    name = "isotonic"

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, z, y, split: str = "cal"):
        check_split(split)
        self.iso.fit(_sigmoid(np.asarray(z, float)), np.asarray(y, float))
        return self

    def transform(self, z):
        return self.iso.predict(_sigmoid(np.asarray(z, float)))

    def state(self):
        return {"name": self.name, "x": self.iso.X_thresholds_.tolist(), "y": self.iso.y_thresholds_.tolist()}


class Identity:
    name = "none"

    def fit(self, z, y, split: str = "cal"):
        return self

    def transform(self, z):
        return _sigmoid(np.asarray(z, float))

    def state(self):
        return {"name": self.name}


def save(cal, path: str | Path) -> None:
    Path(path).write_text(json.dumps(cal.state()), encoding="utf-8")


def load(path: str | Path):
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    if s["name"] == "platt":
        c = PlattCalibrator()
        c.a, c.b = s["a"], s["b"]
    elif s["name"] == "temperature":
        c = TemperatureCalibrator()
        c.T = s["T"]
    elif s["name"] == "isotonic":
        c = IsotonicCalibrator()
        c.iso.fit(s["x"], s["y"])
    else:
        c = Identity()
    return c


def choose_threshold(p_dev, y_dev) -> float:
    """θ* = argmax MCC on calibrated DEV predictions (grid 0.01..0.99; ties -> smallest θ)."""
    from sklearn.metrics import matthews_corrcoef

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    scores = [matthews_corrcoef(y_dev, (np.asarray(p_dev) >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])
