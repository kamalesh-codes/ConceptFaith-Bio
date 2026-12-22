"""H1 audits: seed-wise concept-leakage gap and early-stopped residual probe."""
from __future__ import annotations
from .h1 import delta_leak_by_seed, run_residual_probe

__all__ = ["delta_leak_by_seed", "run_residual_probe"]
