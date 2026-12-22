"""ConceptFaith-Bio: perturbation-grounded faithfulness audit for MoA prediction.

The package is intentionally import-light: heavy optional dependencies (wandb,
tifffile, matplotlib) are imported lazily inside the functions that need them so
that unit tests and config composition work on a CPU-only machine.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .constants import (  # noqa: F401
    CLASSES12,
    CLASSES13,
    CONCEPTS,
    DMSO,
    DMSO_INDEX,
    N_CLASSES,
    N_CONCEPTS,
    REDUCED8_CONCEPTS,
)
