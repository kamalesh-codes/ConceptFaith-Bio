"""Profile-level models: black-box MLP, vanilla CBM, two-stage CBM encoder,
information-bottleneck CBM and a concept-only MLP head.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPBB(nn.Module):
    """Two-layer black-box MLP (516/517 -> 256 -> 128 -> n_classes)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, int] = (256, 128), dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CBMEncoder(nn.Module):
    """Encoder ``in_dim -> hidden -> n_concepts`` plus a linear concept head."""

    def __init__(self, in_dim: int, n_concepts: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_concepts))
        self.head = nn.Linear(n_concepts, n_classes)

    def concepts(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.encoder(x)
        return self.head(c), c


class IBConceptBottleneck(nn.Module):
    """Information-bottleneck CBM.

    Encoder ``in_dim -> hidden -> 2 * n_concepts`` predicts a diagonal Gaussian
    posterior over the concept vector. Concepts are sampled with the
    reparameterisation trick during training and set to the posterior mean at
    evaluation. A linear head maps the 14 concepts to the 13 classes.
    """

    def __init__(self, in_dim: int, n_concepts: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * n_concepts))
        self.head = nn.Linear(n_concepts, n_classes)

    def forward(self, x: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu, logvar = h[:, : self.n_concepts], h[:, self.n_concepts :]
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        if sample and self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        return self.head(z), z, mu, logvar

    def concepts(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic concept output (posterior mean)."""
        h = self.encoder(x)
        return h[:, : self.n_concepts]

    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.mean(torch.sum(mu**2 + logvar.exp() - 1.0 - logvar, dim=1))


class ConceptMLP(nn.Module):
    """Concept-only MLP head used in the linear-vs-MLP head ablation."""

    def __init__(self, n_concepts: int, n_classes: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_concepts, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


PROFILE_MODELS = {"BB-MLP", "CO-TRUE", "vCBM", "mCBM", "IB-CBM", "BB-LR", "PG-CBM"}


def build_profile_model(kind: str, in_dim: int, n_concepts: int, n_classes: int, cfg: dict | None = None):
    cfg = cfg or {}
    kind_l = kind.lower()
    if kind_l in ("bb_mlp", "bb-mlp", "mlp"):
        return MLPBB(in_dim, n_classes, hidden=tuple(cfg.get("hidden", (256, 128))), dropout=float(cfg.get("dropout", 0.2)))
    if kind_l in ("vcbm", "mcbm", "cbm", "pgcbm"):
        # PG-CBM uses the identical encoder + linear head; the two extra training
        # terms live in the loss (training/loop.py).
        return CBMEncoder(in_dim, n_concepts, n_classes, hidden=int(cfg.get("hidden", 128)))
    if kind_l in ("ibcbm", "ib-cbm", "ib"):
        return IBConceptBottleneck(in_dim, n_concepts, n_classes, hidden=int(cfg.get("hidden", 128)))
    if kind_l in ("concept_mlp", "co-mlp"):
        return ConceptMLP(n_concepts, n_classes, hidden=int(cfg.get("hidden", 32)), dropout=float(cfg.get("dropout", 0.1)))
    raise ValueError(f"unknown profile model kind: {kind!r}")
