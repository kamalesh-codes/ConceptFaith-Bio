"""Merge completed (fold, seed) OOF parts and report missing runs.

Safe to run after any number of interrupted Kaggle sessions: for each model,
``oof_parts/<model>/fold*_seed*_oof_probs.csv`` (and optional concept/head
parts) are concatenated into the frozen final artifacts under ``run_dir`` and
an ``oof_status/<model>.json`` records expected vs completed vs missing grid
entries. Existing final files are rebuilt from parts, never appended twice.

Examples:
    python -m conceptfaith.cli.aggregate --config-name experiment/train_profile_primary
    python -m conceptfaith.cli.aggregate --config-name experiment/train_bbcnn_primary --evaluate
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from ..config import as_dict
from ..constants import DMSO
from ..data.splits import build_folds
from ..training.checkpoint import atomic_write_json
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

PART_RE = re.compile(r"^fold(\d+)_seed(\d+)_.*\.csv$")
KEY_RE = re.compile(r"^fold(\d+)_seed(\d+)$")


def _parse_part(path: Path) -> tuple[int, int] | None:
    m = PART_RE.match(path.name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def merge_csv_parts(part_dir: Path, suffix: str, out_path: Path) -> tuple[int, list[str]]:
    """Concatenate CSV parts sorted by (fold, seed) preserving header/rows."""
    if not part_dir.is_dir():
        return 0, []
    parts = [p for p in part_dir.glob(f"fold*_seed*{suffix}")]
    ordered = sorted((fp for p in parts if (fp := _parse_part(p)) is not None), key=lambda t: (t[0], t[1]))
    if not ordered:
        return 0, []
    header: list[str] = []
    rows: list[str] = []
    by_key = {_parse_part(p): p for p in parts}
    keys = sorted(by_key)
    for key in keys:
        p = by_key[key]
        with open(p, "r", newline="") as f:
            lines = f.read().splitlines()
        if not lines:
            continue
        if not header:
            header = lines[0].split(",")
        rows.extend(lines[1:])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(r + "\n")
    os.replace(tmp, out_path)
    return len(keys), header


def merge_head_parts(part_dir: Path, out_path: Path) -> int:
    if not part_dir.is_dir():
        return 0
    parts = sorted(part_dir.glob("fold*_seed*.json"), key=lambda p: _parse_part(p) or (0, 0))
    if not parts:
        return 0
    merged: dict = {}
    for p in parts:
        d = json.loads(p.read_text())
        if isinstance(d, dict):
            merged.update(d)
    if merged:
        atomic_write_json(merged, out_path)
    return len(parts)


def _expected_grid(raw: dict, paths, models: list[str]) -> dict[str, list[str]]:
    split_cfg = dict(raw.get("split") or {})
    data_cfg = dict(raw.get("data") or {})
    seeds = [int(s) for s in (raw.get("seeds") or [0])]
    # Build folds from the frozen well metadata (independent of cache existence).
    meta_csv = data_cfg.get("metadata_csv")
    meta_path = Path(meta_csv) if meta_csv else (paths.experiments_dir / "splits" / "wells_632_metadata.csv")
    if not meta_path.is_absolute():
        meta_path = (paths.experiments_dir / "splits" / meta_path).resolve()
    try:
        df = pd.read_csv(meta_path)
        df = df.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
        if "label" not in df.columns:
            raise KeyError("label column missing")
        is_dmso = (df["label"].astype(str) == DMSO).to_numpy()
        folds = build_folds(df, split_cfg, is_dmso)
        fold_ids = [f.fold_id for f in folds]
    except Exception as exc:  # pragma: no cover - best-effort missing report
        print(f"[aggregate] could not derive expected folds ({exc}); missing report limited to observed parts")
        return {m: [] for m in models}
    model_cfg = dict(raw.get("model") or {})
    expected: dict[str, list[str]] = {}
    for m in models:
        mcfg = model_cfg if str(model_cfg.get("name", "")) == m else {}
        if not mcfg:
            from .common import model_cfg_for

            try:
                mcfg = model_cfg_for(raw, m)
            except Exception:
                mcfg = {}
        is_single = m == "BB-LR" or (
            str(mcfg.get("kind", "")).lower() == "co_true"
            and str(mcfg.get("concept_head", "linear")).lower() == "linear"
        )
        mseeds = [seeds[0]] if is_single else list(seeds)
        expected[m] = [f"fold{f}_seed{s}" for f in fold_ids for s in mseeds]
    return expected


def aggregate_run(run_dir: Path, raw: dict, paths, models: list[str] | None = None) -> dict:
    run_dir = Path(run_dir)
    parts_root = run_dir / "oof_parts"
    available: list[str] = []
    if parts_root.is_dir():
        available = sorted(p.name for p in parts_root.iterdir() if p.is_dir())
    for p in sorted(run_dir.glob("*_oof_probs.csv")):
        name = p.name[: -len("_oof_probs.csv")]
        if name not in available:
            available.append(name)
    if models:
        selected = [m for m in models if m in available or (run_dir / "oof_parts" / m).is_dir()]
        skipped = [m for m in models if m not in selected]
    else:
        selected = available
        skipped = []
    expected = _expected_grid(raw, paths, selected)
    report: dict = {"run_dir": str(run_dir), "models": {}, "skipped": skipped}

    for model in selected:
        mdir = run_dir / "oof_parts" / model
        prob_parts = sorted(p for p in mdir.glob("fold*_seed*_oof_probs.csv") if _parse_part(p)) if mdir.is_dir() else []
        concept_parts = sorted(p for p in mdir.glob("fold*_seed*_oof_concepts.csv") if _parse_part(p)) if mdir.is_dir() else []
        completed = []
        for p in prob_parts:
            f, s = _parse_part(p)
            completed.append(f"fold{f}_seed{s}")
        completed_set = set(completed)
        exp = expected.get(model, [])
        missing = sorted(set(exp) - completed_set) if exp else []
        n_prob, header = merge_csv_parts(mdir, "_oof_probs.csv", run_dir / f"{model}_oof_probs.csv")
        n_conc, _ = merge_csv_parts(mdir, "_oof_concepts.csv", run_dir / f"{model}_oof_concepts.csv")
        n_head = merge_head_parts(run_dir / "head_weights_parts" / model, run_dir / f"{model}_head_weights.json")
        status = {
            "model": model,
            "n_parts_expected": len(exp) if exp else None,
            "n_parts_completed": len(completed),
            "completed": sorted(completed),
            "missing": missing,
            "complete": (not missing) if exp else None,
            "oof_probs_csv": str(run_dir / f"{model}_oof_probs.csv"),
            "n_prob_parts_merged": n_prob,
            "n_concept_parts_merged": n_conc,
            "n_head_parts_merged": n_head,
            "n_columns": len(header),
        }
        atomic_write_json(status, run_dir / "oof_status" / f"{model}.json")
        report["models"][model] = {
            "n_prob_parts": n_prob,
            "n_concept_parts": n_conc,
            "n_head_parts": n_head,
            "expected": len(exp) if exp else None,
            "completed": len(completed),
            "complete": status["complete"],
            "missing": missing,
        }
        if missing:
            print(f"[aggregate] {model}: {len(completed)}/{len(exp)} parts; MISSING {len(missing)}: {missing[:12]}"
                  + (" ..." if len(missing) > 12 else ""))
        else:
            print(f"[aggregate] {model}: {len(completed)}/{len(exp) if exp else len(completed)} parts complete"
                  f" -> {run_dir / f'{model}_oof_probs.csv'}")
    report["all_complete"] = all(
        (v["complete"] is True) for v in report["models"].values()
    ) if report["models"] else False
    atomic_write_json(report, run_dir / "aggregate_report.json")
    if skipped:
        print(f"[aggregate] skipped models not found in run dir: {skipped}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/train_profile_primary")
    ap.add_argument("--models", default=None, help="comma-separated model names (default: all with parts)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name")
    ap.add_argument("--run-dir", default=None, help="explicit run directory (absolute or relative to output_root)")
    ap.add_argument("--evaluate", action="store_true", help="also run pooled OOF evaluation on seed 0")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap draws for --evaluate")
    return ap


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
    paths = resolve_run_paths(cfg, run_name=args.run_name)
    if args.run_dir:
        rd = Path(args.run_dir)
        run_dir = rd.resolve() if rd.is_absolute() else (paths.output_root / rd).resolve()
    else:
        run_dir = paths.run_dir
    wb = start_wandb(cfg, paths, info, job_type="aggregate")
    try:
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        report = aggregate_run(run_dir, raw, paths, models=models)
        if args.evaluate and report["models"]:
            from .eval_profile import evaluate_run_dir

            mode = str((raw.get("split") or {}).get("name", "primary"))
            n_boot = int(args.n_boot if args.n_boot is not None else (raw.get("eval") or {}).get("n_boot", 10000))
            evaluate_run_dir(run_dir, run_dir, list(report["models"].keys()), mode, n_boot=n_boot)
        if wb.enabled:
            wb.summary({
                f"aggregate/{m}/complete": int(bool(v["complete"]))
                for m, v in report["models"].items()
            })
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
