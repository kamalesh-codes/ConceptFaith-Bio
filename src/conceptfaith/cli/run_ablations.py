"""Run selectable, resumable pre-registered profile ablations (protocol section 8).

Examples:
    python -m conceptfaith.cli.run_ablations --list
    python -m conceptfaith.cli.run_ablations --variants reduced8,loco_concept_nuclear_area \
        --models CO-TRUE --fold 0,1 --seed 0
    python -m conceptfaith.cli.run_ablations --variants all --models CO-TRUE,IB-CBM
"""
from __future__ import annotations

import argparse
import json
import sys

from ..audit.ablations import run_ablations, select_variants
from ..config import as_dict, resolve_paths
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    non_main_exit,
    parse_args,
    parse_id_list,
    print_config,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/ablations")
    ap.add_argument("--variants", default=None, help="comma-separated variant names/prefixes, or 'all' (default config)")
    ap.add_argument("--models", default=None, help="comma-separated models to run for every selected variant")
    ap.add_argument("--fold", default=None, help="folds to run, e.g. '0,1'")
    ap.add_argument("--seed", default=None, help="seeds to run, e.g. '0,1'")
    ap.add_argument("--list", action="store_true", help="list variants and exit")
    ap.add_argument("--dry-run", action="store_true", help="print plan and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    if args.list:
        from ..audit.ablations import available_variants

        for v in available_variants():
            print(f"{v.name}: {v.description}")
        return 0
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    variants = select_variants(args.variants if args.variants is not None else raw.get("ablations", {}).get("variants", "all"))
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    models_by_variant = {v.name: models for v in variants} if models else None
    folds = parse_id_list(args.fold)
    seeds = parse_id_list(args.seed)

    if args.dry_run:
        paths = resolve_paths(cfg, run_name="ablations")
        status = run_ablations(
            cfg, paths, variants=variants, models_by_variant=models_by_variant,
            folds_filter=folds, seeds_filter=seeds, dry_run=True,
        )
        print(json.dumps(status, indent=2, default=str))
        return 0

    info = init_distributed_cli(cfg)
    if non_main_exit(info):
        return 0
    from omegaconf import OmegaConf

    cfg_paths = OmegaConf.create(as_dict(cfg))
    OmegaConf.update(cfg_paths, "paths.run_name", "ablations", force_add=True)
    paths = resolve_paths(cfg_paths)
    wb = start_wandb(cfg, paths, info, job_type="run_ablations")
    try:
        status = run_ablations(
            cfg, paths, wb=wb, variants=variants, models_by_variant=models_by_variant,
            folds_filter=folds, seeds_filter=seeds, dist_info=info,
        )
        status_path = paths.run_dir / "ablation_run_status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=2, default=str))
        print(f"[ablations] status -> {status_path}")
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
