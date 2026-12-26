#!/usr/bin/env python3
"""Optional Weights & Biases progress monitoring for the JUMP-MOA run.

Logging only: the monitor never feeds back into training, metric computation,
the pre-registered decision rules or any saved artifact.  It is a silent no-op
when ``wandb`` is missing, ``WANDB_API_KEY`` is unset, or logging itself
raises, so a run with and without monitoring is numerically identical.

Enable/disable:
* ``--no-wandb`` on ``scripts/run_jump_moa_pgcbm.py`` (explicit off), or
* env ``JUMP_MOA_WANDB=0`` / ``false`` / ``no`` / ``off`` (off);
  otherwise enabled when ``wandb`` is importable (init failure degrades to
  no-op and is recorded in :meth:`JumpMonitor.status`).

Environment:
* ``WANDB_PROJECT`` (default ``conceptfaith-bio``),
* ``WANDB_GROUP`` (default ``jump-moa``),
* ``WANDB_RUN_NAME`` (default ``jump-moa-v22-all``).
"""
from __future__ import annotations

import atexit
import os
import time

_OFF = {"0", "false", "no", "off"}


class JumpMonitor:
    """Thin, failure-tolerant W&B progress logger for the JUMP-MOA run."""

    def __init__(self, enabled: bool | None = None, project: str | None = None,
                 group: str | None = None, name: str | None = None):
        if enabled is None:
            enabled = (os.environ.get("JUMP_MOA_WANDB", "1").strip().lower()
                       not in _OFF)
        self.enabled = bool(enabled)
        self.project = project or os.environ.get("WANDB_PROJECT",
                                                "conceptfaith-bio")
        self.group = group or os.environ.get("WANDB_GROUP", "jump-moa")
        self.name = name or os.environ.get("WANDB_RUN_NAME",
                                           "jump-moa-v22-all")
        self.t0 = time.time()
        self._wandb = None
        self._run = None
        self._init_error: str | None = None
        self._log_error: str | None = None
        self._fits: dict[str, int] = {}
        self._counts: dict[str, int] = {}
        self._finished = False
        if self.enabled:
            atexit.register(self.finish)

    # -- internal ---------------------------------------------------------
    def _ensure(self) -> bool:
        if not self.enabled:
            return False
        if self._wandb is not None:
            return True
        try:
            import wandb  # noqa: PLC0415

            self._run = wandb.init(
                project=self.project,
                group=self.group,
                name=self.name,
                job_type="jump-moa-replication",
                tags=["jump-moa", "protocol-v2.2", "monitor-only"],
                config={"monitor": "progress-only; no decisions"},
                reinit=True,
            )
            self._wandb = wandb
            return True
        except Exception as exc:  # noqa: BLE001
            self.enabled = False
            self._init_error = f"{type(exc).__name__}: {exc}"
            return False

    def _log(self, payload: dict) -> None:
        if not self._ensure():
            return
        try:
            self._wandb.log(payload)
        except Exception as exc:  # noqa: BLE001
            self.enabled = False
            self._log_error = f"{type(exc).__name__}: {exc}"

    # -- public -----------------------------------------------------------
    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "project": self.project,
            "group": self.group,
            "name": self.name,
            "init_error": self._init_error,
            "log_error": self._log_error,
        }

    def fit(self, arm: str, model: str, fold: int, seed: int,
            best_epoch: int, val_loss: float, seconds: float,
            n_train: int, n_test: int) -> None:
        key = f"{arm}/{model}"
        self._fits[key] = self._fits.get(key, 0) + 1
        self._log({
            "fit/total": float(sum(self._fits.values())),
            "fit/elapsed_sec": float(time.time() - self.t0),
            f"fit/{key}/n": float(self._fits[key]),
            f"fit/{key}/best_epoch": float(best_epoch),
            f"fit/{key}/inner_val_loss": float(val_loss),
            f"fit/{key}/seconds": float(seconds),
            f"fit/{key}/n_train_wells": float(n_train),
            f"fit/{key}/n_test_wells": float(n_test),
        })

    def metric_event(self, arm: str, event: str, info: dict) -> None:
        info = dict(info)
        model = str(info.pop("model", "") or "")
        prefix = f"metrics/{arm}/{model}" if model else f"metrics/{arm}"
        cfg = self._counts.get(f"{prefix}/{event}", 0) + 1
        self._counts[f"{prefix}/{event}"] = cfg
        payload: dict = {
            "metrics/elapsed_sec": float(time.time() - self.t0),
            f"{prefix}/{event}_done": float(cfg),
        }
        if event == "lambda_point":
            payload[f"{prefix}/lambda_point_seed{int(info['seed'])}"] = float(info["value"])
        elif event == "permutation_null":
            payload[f"{prefix}/null_mean_seed{int(info['seed'])}"] = float(info["mean"])
        elif event == "bootstrap":
            ci = info.get("ci95") or [float("nan"), float("nan")]
            payload[f"{prefix}/bootstrap_mean"] = float(info["mean"])
            payload[f"{prefix}/bootstrap_ci_low"] = float(ci[0])
            payload[f"{prefix}/bootstrap_ci_high"] = float(ci[1])
        elif event == "f1_bootstrap":
            payload["metrics/f1_bootstrap_done"] = float(info.get("done", cfg))
            if info.get("total"):
                payload["metrics/f1_bootstrap_total"] = float(info["total"])
        self._log(payload)

    def arm_metrics(self, arm: str, block: dict) -> None:
        payload: dict = {
            "metrics/elapsed_sec": float(time.time() - self.t0),
            f"metrics/{arm}/done": 1.0,
        }
        for m, b in (block.get("per_model") or {}).items():
            try:
                payload[f"metrics/{arm}/{m}/lambda_mean"] = float(b["lambda_mean"])
                payload[f"metrics/{arm}/{m}/lambda_sd"] = float(b["lambda_sd"])
                payload[f"metrics/{arm}/{m}/null_q95"] = float(b["null_q95"])
                payload[f"metrics/{arm}/{m}/p_perm"] = float(b["p_perm"])
                payload[f"metrics/{arm}/{m}/macro_f1_mean"] = float(b["macro_f1_mean"])
                payload[f"metrics/{arm}/{m}/accuracy_mean"] = float(b["accuracy_mean"])
                ci = b.get("bootstrap_ci95")
                if ci:
                    payload[f"metrics/{arm}/{m}/lambda_boot_ci_low"] = float(ci[0])
                    payload[f"metrics/{arm}/{m}/lambda_boot_ci_high"] = float(ci[1])
            except Exception:  # noqa: BLE001
                continue
        pl = block.get("paired_delta_lambda") or {}
        if pl:
            payload[f"metrics/{arm}/delta_lambda"] = float(pl["delta_lambda_point"])
            payload[f"metrics/{arm}/delta_lambda_ci_low"] = float(pl["ci95"][0])
            payload[f"metrics/{arm}/delta_lambda_ci_high"] = float(pl["ci95"][1])
        pf = block.get("paired_delta_macro_f1") or {}
        if pf:
            payload[f"metrics/{arm}/delta_macro_f1"] = float(pf["delta_macro_f1_point"])
            ci = (pf.get("bootstrap") or {}).get("ci95")
            if ci:
                payload[f"metrics/{arm}/delta_macro_f1_ci_low"] = float(ci[0])
                payload[f"metrics/{arm}/delta_macro_f1_ci_high"] = float(ci[1])
        if block.get("replication_supported") is not None:
            payload[f"metrics/{arm}/replication_supported"] = float(
                bool(block["replication_supported"]))
        self._log(payload)

    def stage(self, name: str, **info) -> None:
        payload: dict = {
            "stage/elapsed_sec": float(time.time() - self.t0),
            f"stage/{name}": 1.0,
        }
        for k, v in info.items():
            if isinstance(v, (int, float, bool)):
                payload[f"stage/{name}/{k}"] = float(v)
        self._log(payload)

    def finish(self) -> None:
        if self._wandb is not None and not self._finished:
            self._finished = True
            try:
                self._wandb.finish()
            except Exception:  # noqa: BLE001
                pass
