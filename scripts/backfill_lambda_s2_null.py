#!/usr/bin/env python3
"""Backfill the S2 quadratic residual-structure permutation null into ``h1_lambda.json``.

The Kaggle Λ run (2026-12-25) saved only the observed ``T``/``frac_between`` per seed:
``run_lambda_metric.py`` read ``sq.get("null_T")`` while ``leakage.quadratic_null``
returns ``null_T_mean/sd/q95`` and ``p_perm_T`` (fix in the runner committed separately).
This script recomputes the S2 label-permutation null from the same OOF residual frames,
with the same fixed permutation set (``draw_permutations(n, n_perm, seed=20261221)``),
verifies that the recomputed observed ``T`` matches the stored value for every
(model, seed), and writes the seed-averaged null summary back into the JSON.

Cheap: ~0.6 s of label-permutation work per (model, seed) (100 perms ~0.06 s).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from conceptfaith.audit import leakage as L  # noqa: E402


def recompute_model(runs_dir: Path, model: str, seeds: list[int], n_perm: int,
                    perm_seed: int, stored: dict) -> dict:
    import pandas as pd

    df = pd.read_csv(runs_dir / f"{model}_oof_concepts.csv")
    concepts = [c[len("z_hat_"):] for c in df.columns if c.startswith("z_hat_")]
    nulls: list[np.ndarray] = []
    t_recomputed: list[float] = []
    for seed in seeds:
        fr = L.sort_frame_by_well(L.oof_residual_frame(df, concepts, seed=seed))
        perms = L.draw_permutations(fr["n"], n_perm, seed=perm_seed)
        sq = L.quadratic_null(fr["resid"], fr["y"], perms)
        t_recomputed.append(float(sq["T_trB_trW"]))
        # null_T array is the per-permutation T; quadratic_null returns summary only
        null_vals = np.array([
            L.label_structure_stats(fr["resid"], fr["y"][p], L.N_CLASSES)["T_trB_trW"]
            for p in perms
        ])
        nulls.append(null_vals)
        stored_T = float(stored["T_seed"][seeds.index(seed)])
        if abs(float(sq["T_trB_trW"]) - stored_T) > 1e-9:
            raise AssertionError(
                f"{model} seed {seed}: recomputed T {sq['T_trB_trW']} != stored {stored_T}"
            )
    seedavg = L.seed_average_boot(nulls)
    T_mean = float(np.mean(t_recomputed))
    return {
        "T_seed": t_recomputed,
        "T_mean": T_mean,
        "frac_between_seed": [float(v) for v in stored["frac_between_seed"]],
        "frac_between_mean": float(stored["frac_between_mean"]),
        "null_T_mean": float(np.nanmean(seedavg)),
        "null_T_sd": float(np.nanstd(seedavg)),
        "null_T_q95": float(np.nanquantile(seedavg, 0.95)),
        "p_perm_T": float(L.p_perm_upper(T_mean, seedavg)),
        "n_perm": int(n_perm),
        "perm_seed": int(perm_seed),
        "note": ("S2 permutation null backfilled 2026-12-25 from OOF residual frames with the "
                 "shared fixed permutation set; observed T verified against stored T_seed"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=str(REPO_ROOT / "experiments" / "metrics" / "primary" / "h1_lambda.json"))
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "experiments" / "runs" / "primary"))
    args = ap.parse_args(argv)
    path = Path(args.json)
    h = json.loads(path.read_text())
    n_perm = int(h.get("config", {}).get("n_perm", 1000))
    perm_seed = int(h.get("config", {}).get("perm_seed", 20261221))
    for model, m in h.get("models", {}).items():
        seeds = [int(s) for s in m["seeds"]]
        q = recompute_model(Path(args.runs_dir), model, seeds, n_perm, perm_seed, m["quadratic"])
        m["quadratic"] = q
        print(
            f"[s2] {model}: T_mean={q['T_mean']:.4f} null_T={q['null_T_mean']:.4f}"
            f"±{q['null_T_sd']:.4f} q95={q['null_T_q95']:.4f} p_perm_T={q['p_perm_T']:.4g}"
        )
    path.write_text(json.dumps(h, indent=2))
    print(f"[s2] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
