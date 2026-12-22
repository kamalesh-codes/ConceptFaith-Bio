"""Evaluate pooled OOF probability CSVs (frozen schema) and write metrics.

Reads ``<run_dir>/<model>_oof_probs.csv`` and writes
``model_metrics.json`` + ``model_summary.csv`` in the same format as
``scripts/evaluate_profile_models.py``.

Example:
    python -m conceptfaith.cli.eval_profile --config-name experiment/eval_profile \
        --models IB-CBM,vCBM,mCBM --n-boot 10000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ..config import as_dict
from ..eval.metrics import evaluate_oof, summary_rows
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    non_main_exit,
    parse_args,
    print_config,
    resolve_run_paths,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/eval_profile")
    ap.add_argument("--models", default=None, help="comma-separated model names (default: all *_oof_probs.csv in run dir)")
    ap.add_argument("--run-dir", default=None, help="override paths.run_name / output run directory")
    ap.add_argument("--out-dir", default=None, help="directory for metrics files (default: run dir)")
    ap.add_argument("--mode", default=None, choices=["primary", "random", "plate", "loco"],
                    help="evaluation mode (default: split.name from config)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples (default from config, 10000)")
    return ap


def evaluate_run_dir(run_dir: Path, out_dir: Path, models: list[str] | None, mode: str,
                     n_boot: int = 10000, boot_seed: int = 20261221) -> tuple[list[dict], pd.DataFrame]:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if models is None:
        models = sorted(p.name[: -len("_oof_probs.csv")] for p in run_dir.glob("*_oof_probs.csv"))
    results = []
    for model in models:
        p = run_dir / f"{model}_oof_probs.csv"
        if not p.exists():
            print(f"skip {model}: missing {p}")
            continue
        df = pd.read_csv(p)
        res = evaluate_oof(df, model, mode=mode, n_boot=int(n_boot), boot_seed=int(boot_seed))
        results.append(res)
        tr = res.get("pooled_seed0_treated", {})
        print(
            f"{model}: seed0 treated macro-F1={tr.get('macro_f1_12', float('nan')):.4f} "
            f"acc={tr.get('accuracy_12', float('nan')):.4f} n_treated={tr.get('n_wells', 0)}"
        )
    if not results:
        raise FileNotFoundError(f"no <model>_oof_probs.csv files found in {run_dir}")
    with open(out_dir / "model_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    summary = summary_rows(results)
    summary.to_csv(out_dir / "model_summary.csv", index=False)
    print(f"wrote {out_dir / 'model_metrics.json'} and {out_dir / 'model_summary.csv'}")
    return results, summary


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    info = init_distributed_cli(cfg)
    if non_main_exit(info):
        return 0
    paths = resolve_run_paths(cfg, run_name=args.run_dir)
    wb = start_wandb(cfg, paths, info, job_type="eval_profile")
    try:
        run_dir = Path(args.run_dir) if args.run_dir and Path(args.run_dir).is_absolute() else paths.run_dir
        if args.run_dir and not Path(args.run_dir).is_absolute():
            # run_name relative to output_root
            run_dir = (paths.output_root / args.run_dir).resolve()
        out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        mode = args.mode or str((raw.get("split") or {}).get("name", "primary"))
        n_boot = int(args.n_boot if args.n_boot is not None else (raw.get("eval") or {}).get("n_boot", 10000))
        evaluate_run_dir(run_dir, out_dir, models, mode, n_boot=n_boot)
        if wb.enabled:
            summary = pd.read_csv(out_dir / "model_summary.csv")
            for _, row in summary.iterrows():
                wb.summary({f"{row['model']}/macro_f1_12": float(row["macro_f1_12"])})
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
