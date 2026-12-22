"""Train profile-level models (BB-LR, BB-MLP, CO-TRUE, vCBM, mCBM, IB-CBM).

Resumable at (fold, seed) granularity via ``parts/<model>/`` and per-epoch
checkpoints are not needed for these small models; results and head weights are
written in the frozen schema. Supports selecting folds/seeds for Kaggle sessions:

    python -m conceptfaith.cli.train_profile --models IB-CBM --fold 0,1 --seed 0,1

With ``torchrun`` the profile grid runs once on rank 0 (no collectives needed
for these small tensors); the image pipeline uses full DDP.
"""
from __future__ import annotations

import argparse
import sys

from ..config import as_dict
from ..data.profiles import load_profile_table
from ..data.splits import build_folds
from ..training.profile_runner import ProfileRunner
from .common import (
    PROFILE_MODELS,
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    model_cfg_for,
    non_main_exit,
    parse_args,
    parse_id_list,
    print_config,
    resolve_run_paths,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/train_profile_primary")
    ap.add_argument("--models", default=None,
                    help=f"comma-separated subset of {PROFILE_MODELS} (default: config models or model.name)")
    ap.add_argument("--fold", default=None, help="fold ids to run, e.g. '0' or '0,1' or '0-2' (default: all)")
    ap.add_argument("--seed", default=None, help="seed ids to run, e.g. '0,1' (default: all config seeds)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name (subdir under output_root)")
    ap.add_argument("--dry-run", action="store_true", help="print resolved paths/plan and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    paths = resolve_run_paths(cfg, run_name=args.run_name)
    requested_models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(raw.get("models") or [raw["model"]["name"]])
    )
    for m in requested_models:
        if m not in PROFILE_MODELS:
            raise SystemExit(f"unknown model {m!r}; expected one of {PROFILE_MODELS}")
    selected_folds = parse_id_list(args.fold)
    selected_seeds = parse_id_list(args.seed)

    if args.dry_run:
        print(f"config={args.config_name} run_dir={paths.run_dir}")
        print(f"models={requested_models} folds={selected_folds} seeds={selected_seeds}")
        return 0

    info = init_distributed_cli(cfg)
    if non_main_exit(info):
        return 0
    wb = start_wandb(cfg, paths, info, job_type="train_profile")
    try:
        table = load_profile_table(paths, raw["data"])
        all_folds = build_folds(table.df, raw["split"], table.is_dmso)
        if selected_folds is not None:
            folds = [f for f in all_folds if f.fold_id in set(selected_folds)]
            if not folds:
                raise SystemExit(
                    f"--fold {selected_folds} matched none of {[f.fold_id for f in all_folds]} "
                    f"(mode={raw['split'].get('name')})"
                )
        else:
            folds = all_folds
        runner = ProfileRunner(cfg, paths, table, info, wb)
        for model_name in requested_models:
            mcfg = model_cfg_for(cfg, model_name)
            expected_seeds = runner.seeds_for(model_name, mcfg)
            if selected_seeds is not None:
                seeds = [s for s in expected_seeds if s in set(selected_seeds)]
                if not seeds:
                    print(f"[{model_name}] requested seeds {selected_seeds} not in {expected_seeds}; skipping")
                    continue
            else:
                seeds = list(expected_seeds)
            print(
                f"[{model_name}] run_dir={paths.run_dir} folds={[f.fold_id for f in folds]} seeds={seeds} "
                f"(expected grid: {len(all_folds)} folds x {expected_seeds})",
                flush=True,
            )
            runner.run_model(
                model_name, folds, mcfg, seeds=seeds,
                expected_folds=all_folds, expected_seeds=expected_seeds,
            )
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
