"""Shared CLI helpers: Hydra composition, DDP init, W&B lifecycle, model configs."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Iterable

from omegaconf import DictConfig, OmegaConf

from ..config import Paths, as_dict, configs_dir, resolve_paths
from ..dist import DistInfo, cleanup, init_distributed
from ..logging_utils import WandbLogger

MODEL_CONFIG_FILES = {
    "BB-LR": "bb_lr",
    "BB-MLP": "bb_mlp",
    "CO-TRUE": "co_true",
    "vCBM": "vcbm",
    "mCBM": "mcbm",
    "IB-CBM": "ibcbm",
    "PG-CBM": "pgcbm",
    "BB-CNN": "bbcnn",
}

PROFILE_MODELS = ["BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM", "IB-CBM", "PG-CBM"]


def add_common_args(parser: argparse.ArgumentParser, default_config: str) -> None:
    parser.add_argument(
        "--config-name",
        default=os.environ.get("CONCEPTFAITH_CONFIG_NAME", default_config),
        help="Hydra config name relative to configs/ (default: %(default)s)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Hydra override (repeatable); bare key=value args are also accepted",
    )
    parser.add_argument(
        "--cfg",
        choices=["job", "info"],
        default=None,
        help="Print the composed config and exit (Hydra --cfg job equivalent)",
    )


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    args, unknown = parser.parse_known_args(argv)
    extra = []
    for tok in unknown:
        if "=" in tok and not tok.startswith("--"):
            extra.append(tok)
        else:
            parser.error(f"unrecognized arguments: {tok}")
    args.overrides = list(args.overrides) + extra
    return args


def compose_config(config_name: str, overrides: Iterable[str] | None = None) -> DictConfig:
    from hydra import compose, initialize_config_dir

    cfg_dir = configs_dir()
    if not cfg_dir.is_dir():
        raise FileNotFoundError(f"configs directory not found: {cfg_dir}")
    with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=list(overrides or []))
    return cfg


def print_config(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))


def parse_id_list(value: str | None) -> list[int] | None:
    if value is None or str(value).strip() == "":
        return None
    out = []
    for chunk in str(value).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk and not chunk.startswith("-"):
            a, b = chunk.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(chunk))
    return sorted(set(out))


def model_cfg_for(cfg: Any, model_name: str) -> dict:
    """Return the model config for ``model_name``.

    If the experiment's selected model matches, its (possibly overridden)
    config is used; otherwise the corresponding ``configs/model/*.yaml`` file
    is loaded. This lets a single experiment run several profile models while
    still honouring CLI overrides such as ``model.hidden=256``.
    """
    raw = as_dict(cfg)
    current = dict(raw.get("model") or {})
    if str(current.get("name", "")) == model_name:
        return current
    fname = MODEL_CONFIG_FILES.get(model_name)
    if fname is None:
        raise ValueError(f"unknown model name: {model_name!r}")
    path = configs_dir() / "model" / f"{fname}.yaml"
    loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return dict(loaded)


def init_distributed_cli(cfg: Any) -> DistInfo:
    raw = as_dict(cfg)
    return init_distributed(str((raw.get("train") or {}).get("device", "auto")))


def start_wandb(cfg: Any, paths: Paths, info: DistInfo, job_type: str, name: str | None = None) -> WandbLogger:
    raw = as_dict(cfg)
    wb_cfg = dict(raw.get("wandb") or {})
    # Environment-only credentials: never read keys from config files.
    if os.environ.get("WANDB_PROJECT") and not wb_cfg.get("project"):
        wb_cfg["project"] = os.environ["WANDB_PROJECT"]
    if os.environ.get("WANDB_ENTITY") and not wb_cfg.get("entity"):
        wb_cfg["entity"] = os.environ["WANDB_ENTITY"]
    if os.environ.get("WANDB_MODE") and wb_cfg.get("enabled"):
        wb_cfg["mode"] = os.environ["WANDB_MODE"]
    wb = WandbLogger(wb_cfg, paths.run_dir, info, job_type=job_type)
    wb.start(config=raw, name=name or paths.run_dir.name)
    return wb


def resolve_run_paths(cfg: Any, model_name: str | None = None, split_name: str | None = None,
                      run_name: str | None = None) -> Paths:
    if run_name:
        # Apply as a config override on a copy so resolve_paths sees it.
        cfg = OmegaConf.create(as_dict(cfg))
        OmegaConf.update(cfg, "paths.run_name", run_name, force_add=True)
    return resolve_paths(cfg, model_name=model_name, split_name=split_name)


def non_main_exit(info: DistInfo) -> bool:
    """True on non-main ranks of single-process (non-DDP) commands."""
    if info.is_distributed and not info.is_main:
        cleanup()
        return True
    return False


def finish_clean(wb: WandbLogger | None, info: DistInfo) -> None:
    if wb is not None:
        wb.finish()
    cleanup()
