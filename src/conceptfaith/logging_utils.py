"""Optional Weights & Biases logging.

Only rank 0 initialises a run. Credentials and project are read from the
environment, never from config files:

* ``WANDB_API_KEY``  -- login token (set on Kaggle as a secret),
* ``WANDB_PROJECT``  -- project name (config default ``conceptfaith-bio``),
* ``WANDB_ENTITY``   -- optional entity/team,
* ``WANDB_MODE``     -- ``online`` / ``offline`` / ``disabled``.

The Hydra switch ``wandb.enabled`` and ``wandb.mode`` take precedence; setting
``wandb.enabled=false`` (the default config) disables logging entirely.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .dist import DistInfo


class WandbLogger:
    def __init__(self, cfg: dict | None, run_dir: Path, dist_info: DistInfo, job_type: str = "train"):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False)) and dist_info.is_main
        self.mode = str(cfg.get("mode") or os.environ.get("WANDB_MODE") or "disabled")
        if self.mode == "disabled":
            self.enabled = False
        self.project = str(cfg.get("project") or os.environ.get("WANDB_PROJECT") or "conceptfaith-bio")
        self.entity = cfg.get("entity") or os.environ.get("WANDB_ENTITY") or None
        self.group = cfg.get("group") or os.environ.get("WANDB_RUN_GROUP") or None
        self.tags = list(cfg.get("tags") or [])
        self.log_artifacts = bool(cfg.get("log_artifacts", True))
        self.run_dir = Path(run_dir)
        self.job_type = job_type
        self.run = None
        self._config: dict = {}
        self._name: str | None = None

    def start(self, config: dict | None = None, name: str | None = None) -> None:
        self._config = config or {}
        self._name = name
        if not self.enabled:
            return
        import wandb  # lazy

        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.run = wandb.init(
                project=self.project,
                entity=self.entity,
                group=self.group,
                mode=self.mode,
                dir=str(self.run_dir),
                name=name,
                config=self._config,
                tags=self.tags,
                job_type=self.job_type,
            )
        except Exception as exc:  # monitoring only: never abort training on W&B failures
            print(f"[wandb] init failed ({type(exc).__name__}: {exc}); logging disabled", flush=True)
            self.enabled = False
            self.run = None

    def define_metric(self, name: str, step_metric: str | None = None) -> None:
        """Declare a W&B metric (e.g. a custom x-axis) before logging."""
        if not self.enabled or self.run is None:
            return
        try:
            self.run.define_metric(name, step_metric=step_metric)
        except Exception as exc:  # pragma: no cover - SDK/version issues only
            print(f"[wandb] define_metric({name!r}) failed: {exc}")

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.enabled or self.run is None:
            return
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if clean:
            self.run.log(clean, step=step)

    def summary(self, metrics: dict[str, Any]) -> None:
        if not self.enabled or self.run is None:
            return
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if not clean:
            return
        for k, v in clean.items():
            self.run.summary[k] = float(v)
        # Also append the final scalars to history once: W&B line-plot panels render
        # from history rows, so summary-only keys otherwise show "no data".
        try:
            self.run.log(clean)
        except Exception as exc:  # pragma: no cover - monitoring only
            print(f"[wandb] summary history log failed: {exc}")

    def log_artifact(self, path: str | Path, name: str, artifact_type: str = "dataset") -> None:
        if not self.enabled or self.run is None or not self.log_artifacts:
            return
        p = Path(path)
        if not p.exists():
            return
        try:
            import wandb

            art = wandb.Artifact(name=name, type=artifact_type)
            if p.is_dir():
                art.add_dir(str(p))
            else:
                art.add_file(str(p))
            self.run.log_artifact(art)
        except Exception as exc:  # pragma: no cover - network/permission issues
            print(f"[wandb] artifact upload skipped for {p}: {exc}")

    def finish(self) -> None:
        if self.run is not None:
            try:
                self.run.finish()
            finally:
                self.run = None
