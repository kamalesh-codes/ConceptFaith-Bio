"""Run H1 audits: per-seed Delta_leak and the early-stopped residual probe.

Reads training outputs from ``<run_dir>`` (``*_oof_probs.csv``,
``*_oof_concepts.csv``, checkpoints) and writes:

* ``h1_delta_leak_by_seed.csv`` / ``.json``
* ``h1_residual_probe.json`` and per-model residual/probability artifacts
  under ``<run_dir>/residual_probe/<model>/``

Residual-probe inner encoders and permutation nulls are cached, so interrupted
runs resume.
"""
from __future__ import annotations

import argparse
import json
import sys

from omegaconf import OmegaConf

from ..audit.h1 import delta_leak_by_seed, run_residual_probe
from ..config import as_dict
from ..data.profiles import load_profile_table
from ..data.splits import build_folds
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    non_main_exit,
    parse_args,
    parse_id_list,
    print_config,
    resolve_run_paths,
    start_wandb,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/audit_h1")
    ap.add_argument("--models", default=None, help="comma-separated residual-probe models (default: config audit.h1.models)")
    ap.add_argument("--skip-probe", action="store_true", help="only compute per-seed Delta_leak")
    ap.add_argument("--skip-delta", action="store_true", help="only run residual probe")
    ap.add_argument("--n-perm", type=int, default=None, help="permutation null draws (default config)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap draws for Delta_leak")
    ap.add_argument("--seeds", default=None, help="residual-probe seeds (comma-separated; default config)")
    ap.add_argument("--folds", default=None, help="folds to run (comma-separated; default all)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    c = OmegaConf.create(as_dict(cfg))
    h1_cfg = c.get("audit", {}).get("h1", {})
    if args.models:
        OmegaConf.update(c, "audit.h1.models", [m.strip() for m in args.models.split(",") if m.strip()], force_add=True)
    if args.n_perm is not None:
        OmegaConf.update(c, "audit.h1.n_perm", int(args.n_perm), force_add=True)
    if args.seeds:
        OmegaConf.update(c, "audit.h1.seeds", parse_id_list(args.seeds), force_add=True)
    raw = as_dict(c)
    info = init_distributed_cli(c)
    if non_main_exit(info):
        return 0
    paths = resolve_run_paths(c, run_name=args.run_name)
    wb = start_wandb(c, paths, info, job_type="audit_h1")
    try:
        table = load_profile_table(paths, raw["data"])
        out: dict = {}
        if not args.skip_delta:
            n_boot = int(args.n_boot if args.n_boot is not None else (raw.get("audit", {}).get("n_boot", 5000)))
            out["delta_leak"] = delta_leak_by_seed(paths.run_dir, table.classes, table.dmso_index, n_boot=n_boot)
            print(json.dumps(out["delta_leak"].get("summary", {}), indent=2, default=str))
        if not args.skip_probe:
            all_folds = build_folds(table.df, raw["split"], table.is_dmso)
            folds = all_folds
            if args.folds:
                sel = set(parse_id_list(args.folds) or [])
                folds = [f for f in all_folds if f.fold_id in sel]
            if not folds:
                raise SystemExit("no folds selected")
            out["residual_probe"] = run_residual_probe(c, paths, table, folds, dist_info=info)
            for model, res in out["residual_probe"].get("models", {}).items():
                print(
                    f"[{model}] residual probe macro-F1={res['observed_macro_f1']:.4f} "
                    f"(null {res['null_macro_f1_mean']:.4f}, p={res['p_perm_macro_f1']:.4f})"
                )
                if wb.enabled:
                    wb.summary({
                        f"H1/{model}/residual_macro_f1": res["observed_macro_f1"],
                        f"H1/{model}/residual_p_perm": res["p_perm_macro_f1"],
                    })
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
