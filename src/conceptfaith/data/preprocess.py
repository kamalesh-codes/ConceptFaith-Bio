"""Train-fold-only preprocessing: winsorization followed by z-scoring.

The exact recipe used for a run is stored in the config and in each checkpoint
so it can be replayed on new wells.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class Standardizer:
    lower: np.ndarray
    upper: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    winsor: tuple[float, float] | None = None
    clip_sd: float | None = None
    n_fit: int = 0

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xw = np.clip(X, self.lower, self.upper)
        Z = (Xw - self.mu) / self.sd
        if self.clip_sd is not None:
            Z = np.clip(Z, -float(self.clip_sd), float(self.clip_sd))
        return Z

    def to_dict(self) -> dict:
        return {
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "winsor": list(self.winsor) if self.winsor is not None else None,
            "clip_sd": self.clip_sd,
            "n_fit": int(self.n_fit),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        winsor = d.get("winsor")
        return cls(
            lower=np.asarray(d["lower"], dtype=np.float64),
            upper=np.asarray(d["upper"], dtype=np.float64),
            mu=np.asarray(d["mu"], dtype=np.float64),
            sd=np.asarray(d["sd"], dtype=np.float64),
            winsor=tuple(winsor) if winsor is not None else None,
            clip_sd=d.get("clip_sd"),
            n_fit=int(d.get("n_fit", 0)),
        )


def fit_standardizer(
    X: np.ndarray,
    winsor: Sequence[float] | None = (1.0, 99.0),
    clip_sd: float | None = None,
) -> Standardizer:
    """Fit winsor bounds and mean/SD on training rows only."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"expected 2-D array, got shape {X.shape}")
    if len(X) == 0:
        raise ValueError("cannot fit preprocessing on zero rows")
    n_features = X.shape[1]
    if winsor is None:
        lower = np.full(n_features, -np.inf)
        upper = np.full(n_features, np.inf)
    else:
        lo, hi = float(winsor[0]), float(winsor[1])
        lower = np.percentile(X, lo, axis=0)
        upper = np.percentile(X, hi, axis=0)
    Xw = np.clip(X, lower, upper)
    mu = Xw.mean(axis=0)
    sd = Xw.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    return Standardizer(
        lower=lower,
        upper=upper,
        mu=mu,
        sd=sd,
        winsor=tuple(winsor) if winsor is not None else None,
        clip_sd=clip_sd,
        n_fit=len(X),
    )


def preprocess_spec(preprocess_cfg: dict | None) -> dict:
    """Normalise the Hydra preprocess config into kwargs for fit_standardizer."""
    cfg = preprocess_cfg or {}
    winsor = cfg.get("winsor", [1.0, 99.0])
    if winsor is not None:
        winsor = [float(winsor[0]), float(winsor[1])]
    return {"winsor": winsor, "clip_sd": cfg.get("clip_sd")}
