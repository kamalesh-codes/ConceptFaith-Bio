"""Train the image-level BB-CNN (ResNet-18, 13 classes) with DDP and resume.

Launch on 2 GPUs:
    torchrun --standalone --nproc_per_node=2 -m conceptfaith.cli.train_bbcnn \
        --config-name experiment/train_bbcnn_primary --fold 0,1 --seed 0

Sessions can be split by fold/seed; completed (fold, seed) runs are skipped via
``parts/BB-CNN`` and interrupted epochs resume from
``checkpoints/BB-CNN/fold{f}_seed{s}_last.pt``. Final merged OOF and a completion
status (with missing grid entries) are written under the configured run dir.
"""
from __future__ import annotations

import argparse
import sys

from omegaconf import OmegaConf

from ..config import as_dict
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    parse_args,
    parse_id_list,
    print_config,
    resolve_run_paths,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/train_bbcnn_primary")
    ap.add_argument("--fold", default=None, help="fold ids to run, e.g. '0' or '0,1' (default: all split folds)")
    ap.add_argument("--seed", default=None, help="seed ids to run, e.g. '0,1' (default: config seeds)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name")
    ap.add_argument("--dry-run", action="store_true", help="print resolved paths and grid and exit")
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
    selected_folds = parse_id_list(args.fold)
    selected_seeds = parse_id_list(args.seed)
    if args.dry_run:
        print(f"config={args.config_name} run_dir={paths.run_dir}")
        print(f"folds={selected_folds} seeds={selected_seeds}")
        return 0

    info = init_distributed_cli(cfg)
    from ..training.cnn_runner import CNNRunner

    wb = start_wandb(cfg, paths, info, job_type="train_bbcnn")
    try:
        runner = CNNRunner(cfg, paths, info, wb)
        all_folds = runner.build_folds()
        all_seeds = [int(s) for s in (raw.get("seeds") or [0])]
        if selected_folds is not None:
            folds = [f for f in all_folds if f.fold_id in set(selected_folds)]
            if not folds:
                raise SystemExit(
                    f"--fold {selected_folds} matched none of {[f.fold_id for f in all_folds]}"
                )
        else:
            folds = all_folds
        if selected_seeds is not None:
            seeds = [s for s in all_seeds if s in set(selected_seeds)]
            if not seeds:
                raise SystemExit(f"--seed {selected_seeds} matched none of {all_seeds}")
        else:
            seeds = list(all_seeds)
        if info.is_main:
            print(
                f"[BB-CNN] run_dir={paths.run_dir} folds={[f.fold_id for f in folds]} seeds={seeds} "
                f"(expected grid: {len(all_folds)} folds x {all_seeds} seeds)",
                flush=True,
            )
        runner.run(folds=folds, seeds=seeds, expected_folds=all_folds, expected_seeds=all_seeds)
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
