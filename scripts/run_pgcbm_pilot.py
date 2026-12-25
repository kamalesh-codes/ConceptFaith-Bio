#!/usr/bin/env python3
"""Pre-registered PG-CBM inner-CV weight pilot (protocol v2.0 §3.4, §6).

Runs inner compound-disjoint CV strictly inside the outer training folds of the
frozen primary split, selects ``(lambda_ld, lambda_supcon)`` from the approved
four-combo grid by mean inner-validation macro-F1 (tie-break smaller weights),
computes inner-fold Λ (residual-probe macro-AUROC) for every grid combo and the
vCBM reference, and applies the pre-registered kill criteria.  No outer test
well or outer-audit outcome is used.

The pilot parts are cached per ``(outer fold, inner fold, seed, variant)`` in
``--cache-dir`` (resumable; ``--force`` recomputes), so interrupted Kaggle
sessions continue where they stopped.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from conceptfaith.audit.pgcbm_pilot import REFERENCE_VARIANT, run_pilot  # noqa: E402
from conceptfaith.cli.common import (  # noqa: E402
    compose_config,
    parse_id_list,
    resolve_run_paths,
)
from conceptfaith.config import as_dict  # noqa: E402
from conceptfaith.data.profiles import load_profile_table  # noqa: E402
from conceptfaith.data.splits import build_folds  # noqa: E402
from conceptfaith.training.profile_runner import ProfileRunner  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-name", default="experiment/train_profile_pgcbm",
                    help="Hydra config name relative to configs/ (default: %(default)s)")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="Hydra override (repeatable)")
    ap.add_argument("--folds", default=None, help="outer fold ids, e.g. '0,1,2,3' (default: all)")
    ap.add_argument("--seeds", default=None, help="seed ids, e.g. '0,1,2,3,4' (default: config seeds)")
    ap.add_argument("--cache-dir", default=None,
                    help="pilot part cache dir (default: <output_root>/pgcbm_pilot_cache)")
    ap.add_argument("--out", default=None,
                    help="summary JSON path (default: <root>/experiments/metrics/primary/pgcbm_pilot.json)")
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="pilot compound-cluster bootstrap draws (default: %(default)s)")
    ap.add_argument("--force", action="store_true", help="recompute cached parts")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = compose_config(args.config_name, args.overrides)
    raw = as_dict(cfg)
    paths = resolve_run_paths(cfg)
    table = load_profile_table(paths, raw["data"])
    all_folds = build_folds(table.df, raw["split"], table.is_dmso)
    folds = all_folds
    if args.folds is not None:
        sel = set(parse_id_list(args.folds) or [])
        folds = [f for f in all_folds if f.fold_id in sel]
        if not folds:
            raise SystemExit(f"--folds {args.folds} matched none of {[f.fold_id for f in all_folds]}")
    seeds = [int(s) for s in (raw.get("seeds") or [0])]
    if args.seeds is not None:
        sel = set(parse_id_list(args.seeds) or [])
        seeds = [s for s in seeds if s in sel]
        if not seeds:
            raise SystemExit(f"--seeds {args.seeds} matched none of the config seeds")
    cache_dir = Path(args.cache_dir) if args.cache_dir else paths.output_root / "pgcbm_pilot_cache"
    out_path = (Path(args.out) if args.out
                else paths.root / "experiments" / "metrics" / "primary" / "pgcbm_pilot.json")
    print(f"[pilot] run_dir={paths.run_dir} folds={[f.fold_id for f in folds]} seeds={seeds} "
          f"cache={cache_dir} out={out_path}", flush=True)
    t0 = time.time()
    runner = ProfileRunner(cfg, paths, table)
    summary = run_pilot(runner, folds, seeds, cache_dir, n_boot=int(args.n_boot), force=bool(args.force))
    summary["run"] = {
        "config_name": args.config_name,
        "overrides": list(args.overrides),
        "generated": _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    sel = summary["selection"]
    kill = summary["kill_criteria"]
    print(
        f"[pilot] selected lambda_ld={sel['lambda_ld']:g} lambda_supcon={sel['lambda_supcon']:g} "
        f"(mean inner-val macro-F1 {sel['mean_val_macro_f1']:.4f}; "
        f"ref {REFERENCE_VARIANT} {sel.get('reference_mean_val_macro_f1')})"
    )
    print(
        f"[pilot] inner-fold Lambda: selected {summary['inner_lambda'][sel['variant']]['lambda_mean']:.4f} "
        f"vs {REFERENCE_VARIANT} {summary['inner_lambda'][REFERENCE_VARIANT]['lambda_mean']:.4f} "
        f"(delta {kill['delta_lambda']:+.4f}, CI95 {summary['inner_lambda_delta']['delta_ci95']})"
    )
    print(
        f"[pilot] inner-fold macro-F1 delta {kill['delta_macro_f1']:+.4f} "
        f"(CI95 {summary['inner_macro_f1_delta']['ci95']}); continue={kill['continue_to_outer']} "
        f"{kill['reasons']}"
    )
    print(f"[pilot] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
