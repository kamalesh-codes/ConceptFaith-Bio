"""Portable path and configuration helpers.

No module in this package hardcodes a repository location. The repo root is
resolved in this order:

1. ``CONCEPTFAITH_ROOT`` environment variable,
2. the package location (``src/conceptfaith/config.py`` -> repo root),
3. the current working directory if it contains ``configs/``.

Data, experiment inputs and outputs are configurable through Hydra
(``paths.*``) and can also be overridden with environment variables.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

#: Directories under the repo root that must never be written by this package.
PROTECTED_DIRS = ("results", "sources", "draft", "notes")


def repo_root() -> Path:
    """Return the repository root, portable across local runs and Kaggle."""
    env = os.environ.get("CONCEPTFAITH_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"CONCEPTFAITH_ROOT does not exist: {root}")
        return root
    pkg = Path(__file__).resolve()
    for parent in pkg.parents:
        if (parent / "configs").is_dir() and (parent / "src").is_dir():
            return parent
    cwd = Path.cwd().resolve()
    if (cwd / "configs").is_dir():
        return cwd
    # Last resort: src/conceptfaith/config.py -> repo root
    return pkg.parents[2]


def configs_dir() -> Path:
    """Directory holding the Hydra config tree."""
    env = os.environ.get("CONCEPTFAITH_CONFIGS")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "configs"


def _as_path(value: Any, base: Path) -> Path:
    p = Path(str(value)).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def as_dict(cfg: Any) -> dict:
    """Convert a DictConfig (or nested mapping) to a plain resolved dict."""
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    return dict(cfg)


@dataclass
class Paths:
    """Resolved filesystem layout for one run."""

    root: Path
    data_root: Path
    experiments_dir: Path
    output_root: Path
    run_dir: Path
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "data_root": str(self.data_root),
            "experiments_dir": str(self.experiments_dir),
            "output_root": str(self.output_root),
            "run_dir": str(self.run_dir),
        }


def _guard_output(run_dir: Path, root: Path, allow_experiments_runs: bool) -> None:
    resolved = run_dir.resolve()
    for name in PROTECTED_DIRS:
        protected = (root / name).resolve()
        if resolved == protected or protected in resolved.parents:
            raise PermissionError(
                f"Refusing to write to protected directory '{name}/': {resolved}. "
                "results/, sources/, draft/ and notes/ are user-owned and read-only."
            )
    runs = (root / "experiments" / "runs").resolve()
    if (resolved == runs or runs in resolved.parents) and not allow_experiments_runs:
        raise PermissionError(
            f"Refusing to overwrite verified artifacts under experiments/runs: {resolved}. "
            "Set paths.allow_experiments_runs=true only if you intentionally want to "
            "reproduce the frozen runs in place."
        )


def resolve_paths(cfg: Any, model_name: str | None = None, split_name: str | None = None) -> Paths:
    """Resolve ``cfg.paths`` into absolute paths and validate the output target."""
    raw = as_dict(cfg)
    p = dict(raw.get("paths") or {})
    root = Path(p.get("root") or os.environ.get("CONCEPTFAITH_ROOT") or repo_root()).expanduser().resolve()

    data_root = p.get("data_root") or os.environ.get("CONCEPTFAITH_DATA")
    data_root = _as_path(data_root, root) if data_root else (root / "sources" / "downloads" / "data").resolve()

    experiments_dir = p.get("experiments_dir") or os.environ.get("CONCEPTFAITH_EXPERIMENTS")
    experiments_dir = _as_path(experiments_dir, root) if experiments_dir else (root / "experiments").resolve()

    output_root = p.get("output_root") or os.environ.get("CONCEPTFAITH_OUTPUTS")
    output_root = _as_path(output_root, root) if output_root else (root / "outputs").resolve()

    run_name = p.get("run_name")
    if not run_name:
        m = model_name or (raw.get("model") or {}).get("name", "model")
        s = split_name or (raw.get("split") or {}).get("name", "split")
        run_name = f"{m}_{s}"
    run_dir = _as_path(run_name, output_root)

    allow = bool(p.get("allow_experiments_runs", False))
    _guard_output(run_dir, root, allow)
    return Paths(
        root=root,
        data_root=data_root,
        experiments_dir=experiments_dir,
        output_root=output_root,
        run_dir=run_dir,
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
