"""Prepare the 224x224 uint16 field cache from BBBC021 plate ZIPs.

Resumable and partial-session friendly:

* ``--plates`` restricts work to named plates (e.g. ``Week10_40111``),
* ``--max-plates N`` processes at most N not-yet-completed plates per session,
* ``--cache-dir DIR`` overrides ``data.image.cache_dir`` (must be writable;
  ``/kaggle/input`` is rejected),
* already-completed plates in ``completed_plates.json`` are skipped unless
  ``--force``; a partially built cache is marked ``complete: false`` in
  ``preprocessing_metadata.json`` and training refuses it until finished.

Disk use stays bounded: ZIPs are downloaded/opened one plate at a time, only the
2,528 labelled fields are resized into the memmap, and ``--delete-zips`` removes
each archive after extraction (existing Kaggle input archives are never
deleted).
"""
from __future__ import annotations

import argparse
import json
import sys

from omegaconf import OmegaConf

from ..config import as_dict, resolve_paths
from ..data.bbbc021 import prepare_cache
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    non_main_exit,
    parse_args,
    print_config,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/prepare_bbbc021")
    ap.add_argument("--plates", default=None, help="comma-separated plate ids to process in this session")
    ap.add_argument("--max-plates", type=int, default=None, help="max not-yet-completed plates to process this session")
    ap.add_argument("--cache-dir", default=None, help="override data.image.cache_dir (writable location)")
    ap.add_argument("--force", action="store_true", help="re-extract selected plates even if marked completed")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    c = OmegaConf.create(as_dict(cfg))
    if args.cache_dir:
        OmegaConf.update(c, "data.cache_dir", args.cache_dir, force_add=True)
    raw = as_dict(c)
    info = init_distributed_cli(c)
    if non_main_exit(info):
        return 0
    paths = resolve_paths(c, run_name="prepare")
    wb = start_wandb(c, paths, info, job_type="prepare_bbbc021")
    try:
        plates = [p.strip() for p in args.plates.split(",") if p.strip()] if args.plates else None
        meta = prepare_cache(
            paths, raw["data"], plates=plates, max_plates=args.max_plates,
            force=True if args.force else bool(raw["data"].get("force", False)),
        )
        print(json.dumps({k: meta[k] for k in (
            "cache_path" if "cache_path" in meta else "n_fields",
            "n_fields_completed", "n_plates_completed", "n_plates", "complete", "processed_this_session",
        ) if k in meta}, indent=2, default=str))
        if wb.enabled:
            wb.summary({
                "prepare/n_plates_completed": meta["n_plates_completed"],
                "prepare/n_fields_completed": meta["n_fields_completed"],
                "prepare/complete": int(meta["complete"]),
            })
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
