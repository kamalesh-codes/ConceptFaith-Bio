"""Evaluate BB-CNN robustness to stain-intensity jitter and illumination shift.

Uses frozen fold/seed checkpoints from ``<run_dir>/checkpoints/BB-CNN/`` and the
training-fold normalisation statistics stored inside each checkpoint. Writes
``robustness_metrics.json`` and ``robustness_summary.csv`` under the run dir
(or ``--out-dir``).

Example:
    python -m conceptfaith.cli.eval_bbcnn_robustness \
        --config-name experiment/eval_bbcnn_robustness --fold 0,1 --seed 0 --n-boot 2000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..audit.robustness import RobustnessSettings, load_cnn_for_eval, robustness_for_seed
from ..config import as_dict
from ..data.image_cache import NormalizationStats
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

ALL_CONDITIONS = ["clean", "jitter", "illumination", "both"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/eval_bbcnn_robustness")
    ap.add_argument("--fold", default=None, help="folds to evaluate (default: all available checkpoints)")
    ap.add_argument("--seed", default=None, help="seeds to evaluate (default: config seeds)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name")
    ap.add_argument("--out-dir", default=None, help="output directory (default: <run_dir>/robustness)")
    ap.add_argument("--conditions", default=",".join(ALL_CONDITIONS), help="comma-separated conditions")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap draws")
    ap.add_argument("--max-wells", type=int, default=None, help="limit test wells per fold (smoke tests)")
    return ap


def _fold_eval_data(runner, fold, fields_order_keys: list[str] | None = None) -> dict:
    wells = runner.wells
    te = wells.loc[fold.test_mask].reset_index(drop=True)
    keys = te["well_key"].tolist()
    if fields_order_keys is not None:
        keys = [k for k in keys if k in set(fields_order_keys)]
    keys_sorted = sorted(keys)
    order = {k: i for i, k in enumerate(keys_sorted)}
    sub = runner.man[runner.man["well_key"].isin(keys_sorted)].copy()
    sub["_ord"] = sub["well_key"].map(order)
    sub = sub.sort_values(["_ord", "site", "cache_index"], kind="mergesort")
    idx = te.set_index("well_key")
    y_idx = np.array([int(idx.loc[k, "y_idx"]) for k in keys_sorted], dtype=np.int64)
    moa = np.array([str(idx.loc[k, "moa"]) for k in keys_sorted], dtype=object)
    compound = np.array([str(idx.loc[k, "compound"]) for k in keys_sorted], dtype=object)
    return {
        "fields": sub["cache_index"].to_numpy(dtype=np.int64),
        "field_well": sub["_ord"].to_numpy(dtype=np.int64),
        "y_idx": y_idx,
        "moa": moa,
        "compound": compound,
        "keys": keys_sorted,
    }


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    rcfg = dict((raw.get("eval") or {}).get("robustness") or {})
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in ALL_CONDITIONS:
            raise SystemExit(f"unknown condition {c!r}; expected subset of {ALL_CONDITIONS}")

    info = init_distributed_cli(cfg)
    if non_main_exit(info):
        return 0
    paths = resolve_run_paths(cfg, run_name=args.run_name)
    wb = start_wandb(cfg, paths, info, job_type="eval_bbcnn_robustness")
    try:
        settings = RobustnessSettings(
            jitter_low=float(rcfg.get("jitter_low", 0.85)),
            jitter_high=float(rcfg.get("jitter_high", 1.15)),
            n_jitter_draws=int(rcfg.get("n_jitter_draws", 5)),
            illumination_fraction=float(rcfg.get("illumination_fraction", 0.20)),
            seed=int(rcfg.get("seed", 20261221)),
            batch_size=int(rcfg.get("batch_size", 64)),
            amp=bool(rcfg.get("amp", True)),
        )
        n_boot = int(args.n_boot if args.n_boot is not None else rcfg.get("n_boot", 2000))
        out_dir = Path(args.out_dir).resolve() if args.out_dir else paths.run_dir / "robustness"
        out_dir.mkdir(parents=True, exist_ok=True)

        from ..dist import resolve_device
        from ..training.cnn_runner import CNNRunner

        device = resolve_device(str((raw.get("train") or {}).get("device", "auto")))
        runner = CNNRunner(cfg, paths, info, wb, require_complete=True)
        all_folds = runner.build_folds()
        all_seeds = [int(s) for s in (raw.get("seeds") or [0])]
        sel_folds = set(parse_id_list(args.fold) or [f.fold_id for f in all_folds])
        sel_seeds = set(parse_id_list(args.seed) or all_seeds)
        folds = [f for f in all_folds if f.fold_id in sel_folds]
        seeds = [s for s in all_seeds if s in sel_seeds]
        mode = str((raw.get("split") or {}).get("name", "primary"))
        ckpt_dir = paths.run_dir / "checkpoints" / "BB-CNN"
        results: dict = {
            "mode": mode,
            "run_dir": str(paths.run_dir),
            "settings": settings.__dict__,
            "n_boot": n_boot,
            "conditions": conditions,
            "seeds": {},
            "missing_checkpoints": [],
        }
        summary_rows = []
        for seed in seeds:
            seed_folds = []
            fold_meta = []
            classes = None
            for fold in folds:
                ck = ckpt_dir / f"fold{fold.fold_id}_seed{seed}.pt"
                if not ck.exists():
                    results["missing_checkpoints"].append(str(ck))
                    continue
                model_fold, payload = load_cnn_for_eval(str(ck), device)
                if classes is None:
                    classes = list(payload["classes"])
                stats_fold = NormalizationStats.from_dict(payload["stats"])
                fd = _fold_eval_data(runner, fold)
                if args.max_wells is not None and len(fd["y_idx"]) > args.max_wells:
                    keep = fd["keys"][: args.max_wells]
                    fd = _fold_eval_data(runner, fold, fields_order_keys=keep)
                fd["model"] = model_fold
                fd["stats"] = stats_fold
                seed_folds.append(fd)
                fold_meta.append({"fold": fold.fold_id, "ckpt": str(ck), "n_wells": int(len(fd["y_idx"]))})
            if not seed_folds:
                print(f"[robustness] seed {seed}: no checkpoints for folds {[f.fold_id for f in folds]}; skipping")
                continue
            res = robustness_for_seed(
                classes, str(runner.cache.cache_path), seed_folds, settings,
                device, conditions, n_boot=n_boot, seed_tag=int(seed),
            )
            res["fold_checkpoints"] = fold_meta
            results["seeds"][str(seed)] = res
            for cond, c_res in res["conditions"].items():
                row = {
                    "mode": mode, "condition": cond, "seed": int(seed),
                    "n_draws": c_res["n_draws"], "n_wells": c_res["n_wells"],
                    "n_treated": c_res["n_treated"],
                    **{k: c_res[k] for k in (
                        "macro_f1_12", "accuracy_12", "balanced_accuracy_12", "macro_f1_13", "accuracy_13"
                    )},
                    "macro_f1_12_ci_low": c_res["bootstrap_seed0_primary"]["macro_f1_12"]["ci_low"],
                    "macro_f1_12_ci_high": c_res["bootstrap_seed0_primary"]["macro_f1_12"]["ci_high"],
                    "accuracy_12_ci_low": c_res["bootstrap_seed0_primary"]["accuracy_12"]["ci_low"],
                    "accuracy_12_ci_high": c_res["bootstrap_seed0_primary"]["accuracy_12"]["ci_high"],
                    "macro_f1_12_draw_sd": c_res["draw_sd"]["macro_f1_12"],
                    "macro_f1_13_ci_low": c_res["bootstrap_seed0_primary"]["macro_f1_13"]["ci_low"],
                    "macro_f1_13_ci_high": c_res["bootstrap_seed0_primary"]["macro_f1_13"]["ci_high"],
                }
                summary_rows.append(row)
                print(
                    f"[robustness] seed {seed} {cond}: macro-F1(12)={c_res['macro_f1_12']:.4f} "
                    f"(sd {c_res['draw_sd']['macro_f1_12']:.4f}) "
                    f"macro-F1(13)={c_res['macro_f1_13']:.4f} n_wells={c_res['n_wells']}"
                )
                if wb.enabled:
                    wb.log({
                        f"robustness/seed{seed}/{cond}/macro_f1_12": c_res["macro_f1_12"],
                        f"robustness/seed{seed}/{cond}/macro_f1_13": c_res["macro_f1_13"],
                        f"robustness/seed{seed}/{cond}/accuracy_13": c_res["accuracy_13"],
                    })

        # Seed-level mean/SD across available seeds
        if summary_rows:
            df = pd.DataFrame(summary_rows)
            for cond in conditions:
                sub = df[df["condition"] == cond]
                if len(sub) > 1:
                    results.setdefault("seed_mean_sd", {})[cond] = {
                        k: {"mean": float(sub[k].mean()), "sd": float(sub[k].std(ddof=1))}
                        for k in ("macro_f1_12", "macro_f1_13", "accuracy_13")
                    }
            df.to_csv(out_dir / "robustness_summary.csv", index=False)
            if wb.enabled:
                wb.log_artifact(out_dir / "robustness_summary.csv", "bbcnn-robustness", "dataset")
        (out_dir / "robustness_metrics.json").write_text(json.dumps(results, indent=2, default=str))
        print(f"[robustness] wrote {out_dir / 'robustness_metrics.json'} and robustness_summary.csv")
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
