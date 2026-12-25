#!/usr/bin/env python3
"""Pre-registered H1 leakage metric Λ — full audit run (protocol v1.1 §5.1 / v2.0 §4.1).

Λ = residual-probe leakage macro-AUROC (``conceptfaith.audit.leakage``):

* residuals ``r_i = z_hat_i − z_true_i`` from ``<runs-dir>/{model}_oof_concepts.csv``
  (the saved ``z_hat_*`` / ``z_true_*`` columns, never re-standardised);
* probe ``r → MoA``: multinomial LR (C=1.0, 12 classes, no class weights), cross-fitted
  over the four compound-grouped primary folds stored in ``fold``; pooled OOF macro
  one-vs-rest AUROC = Λ (0.5 = no residual label information);
* matched null: the same fixed label-permutation set (``--n-perm``, default 1,000,
  seed 20261221) re-runs the whole probe CV for every model (paired null);
* 95% compound-cluster bootstrap CI (38 compounds, ``--n-boot`` default 10,000
  resamples, seed 20261225, identical resample choices for every model/seed);
* S2 quadratic residual label-structure test T = tr(B)/tr(W) with the same
  permutation null.

Multi-seed models: Λ_model = mean over seeds; the permutation null and the bootstrap
are averaged over seeds elementwise (identical permutation/resample indices), so the
null and CI refer to the seed-averaged Λ. Paired ΔΛ vs the ``--baseline`` model
(default vCBM) uses the same bootstrap resamples:
    reduces leakage  iff  ΔΛ < 0 and the 95% CI excludes 0.
Decision rule (pre-registered): leakage present iff Λ_model > q95 of its permutation
null (one-sided p_perm < 0.05).

Memory/compute: each (model, seed) part (observed + null + bootstrap + quadratic) is
cached as JSON in ``--cache-dir`` and is resumable; parts can run in parallel with
``--n-jobs`` (processes, BLAS threads pinned to 1). Per part, 1,000 permutations take
~1 min and 10,000 bootstraps ~10 min single-core (measured 2026-12-25).
"""
from __future__ import annotations

import os

# Pin BLAS threads before numpy/sklearn import so parallel workers do not thrash.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from conceptfaith.audit import leakage as L  # noqa: E402

PERM_SEED = 20261221
BOOT_SEED = 20261225
N_PERM = 1000
N_BOOT = 10000
BASELINE = "vCBM"


# --------------------------------------------------------------------------- #
# Part: one (model, seed) -> observed, null, bootstrap, quadratic
# --------------------------------------------------------------------------- #
def _part_paths(cache_dir: Path, model: str, seed: int) -> Path:
    return cache_dir / f"{model}_seed{seed}.json"


def _available_seeds(runs_dir: Path, model: str) -> list[int]:
    path = runs_dir / f"{model}_oof_concepts.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    head = pd.read_csv(path, usecols=lambda c: c in ("seed",))
    if "seed" not in head.columns:
        return [0]
    return sorted(int(s) for s in head["seed"].astype(int).unique())


def _load_frame(runs_dir: Path, model: str, seed: int) -> dict:
    df = pd.read_csv(runs_dir / f"{model}_oof_concepts.csv")
    concepts = [c[len("z_hat_"):] for c in df.columns if c.startswith("z_hat_")]
    if not concepts:
        raise ValueError(f"no z_hat_* columns in {model}_oof_concepts.csv")
    fr = L.oof_residual_frame(df, concepts, seed=seed)
    fr = L.sort_frame_by_well(fr)
    return fr


def _compute_part(model: str, seed: int, runs_dir: str, cache_dir: str,
                  n_perm: int, n_boot: int, perm_seed: int, boot_seed: int,
                  force: bool) -> dict:
    t0 = time.time()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out_path = _part_paths(cache, model, seed)
    cfg = {
        "n_perm": int(n_perm), "n_boot": int(n_boot),
        "perm_seed": int(perm_seed), "boot_seed": int(boot_seed),
        "probe_C": L.PROBE_C, "probe_max_iter": L.PROBE_MAX_ITER,
        "n_classes": L.N_CLASSES,
    }
    if out_path.exists() and not force:
        try:
            old = json.loads(out_path.read_text())
            if old.get("config") == cfg and old.get("model") == model and old.get("seed") == seed:
                print(f"[part] cached {model} seed{seed}", flush=True)
                return old
        except Exception:  # noqa: BLE001 - corrupted cache -> recompute
            pass

    fr = _load_frame(Path(runs_dir), model, seed)
    R, y, fold, comp = fr["resid"], fr["y"], fr["fold"], fr["compound"]
    n = fr["n"]
    n_comp = int(len(set(comp.tolist())))
    concepts = [c for c in pd.read_csv(
        Path(runs_dir) / f"{model}_oof_concepts.csv", nrows=1
    ).columns if c.startswith("z_hat_")]
    concepts = [c[len("z_hat_"):] for c in concepts]

    obs = L.lambda_metrics(R, y, fold)
    print(f"[part] {model} seed{seed}: observed Lambda={obs['lambda_auroc']:.4f} "
          f"F1={obs['probe_macro_f1']:.4f} ({time.time() - t0:.1f}s)", flush=True)

    perms = L.draw_permutations(n, n_perm, seed=perm_seed)
    sq = L.quadratic_null(R, y, perms)
    null = L.permutation_null(R, y, fold, perms)
    print(f"[part] {model} seed{seed}: null Lambda {null['null_macro_auroc_mean']:.4f}"
          f"±{null['null_macro_auroc_sd']:.4f} q95={null['null_macro_auroc_q95']:.4f}"
          f" p={L.p_perm_upper(obs['lambda_auroc'], null['null_macro_auroc']):.4g}"
          f" | T={sq['T_trB_trW']:.4f} q95={sq['null_T_q95']:.4f}"
          f" ({time.time() - t0:.1f}s)", flush=True)

    choices = L.draw_cluster_bootstrap(n_comp, n_boot, seed=boot_seed)
    boot = L.bootstrap_lambda_one_seed(R, y, fold, comp, choices)
    print(f"[part] {model} seed{seed}: bootstrap {n_boot} resamples "
          f"CI95={L.quantile_ci(boot)} ({time.time() - t0:.1f}s)", flush=True)

    part = {
        "model": model,
        "seed": int(seed),
        "n_wells": int(n),
        "n_compounds": n_comp,
        "concepts": concepts,
        "config": cfg,
        "observed": {
            "lambda_auroc": float(obs["lambda_auroc"]),
            "probe_macro_f1": float(obs["probe_macro_f1"]),
        },
        "null": {
            "macro_auroc": [float(v) for v in null["null_macro_auroc"]],
            "macro_f1": [float(v) for v in null["null_macro_f1"]],
        },
        "quadratic": {
            "T": float(sq["T_trB_trW"]),
            "trB": float(sq["trB"]),
            "trW": float(sq["trW"]),
            "frac_between": float(sq["frac_between"]),
            "null_T_mean": float(sq["null_T_mean"]),
            "null_T_sd": float(sq["null_T_sd"]),
            "null_T_q95": float(sq["null_T_q95"]),
            "p_perm_T": float(sq["p_perm_T"]),
            "null_T": [float(v) for v in sq.get("null_T", [])],
        },
        "bootstrap": {"lambda": [float(v) for v in boot]},
        # alignment keys (canonical plate|well order)
        "keys": [f"{p}|{w}" for p, w in zip(fr["plate"], fr["well"])],
        "y": [int(v) for v in y],
        "fold": [int(v) for v in fold],
        "compound": [str(c) for c in comp],
        "elapsed_s": float(time.time() - t0),
    }
    out_path.write_text(json.dumps(part))
    return part


# --------------------------------------------------------------------------- #
# Aggregation across seeds and models
# --------------------------------------------------------------------------- #
def _verify_alignment(parts: dict[str, dict[int, dict]]) -> None:
    refs: dict[tuple[str, int, str], list] = {}
    for model, seeds in parts.items():
        for seed, p in seeds.items():
            n = p["n_wells"]
            for field in ("keys", "y", "fold", "compound"):
                v = p[field]
                if len(v) != n:
                    raise AssertionError(f"{model} seed{seed} field={field} has len {len(v)} != {n}")
                tag = (field, 0, 0)
                if tag not in refs:
                    refs[tag] = (model, seed, v)
                elif v != refs[tag][2]:
                    raise AssertionError(
                        f"row alignment mismatch for {model} seed{seed} field={field} "
                        f"vs {refs[tag][0]} seed{refs[tag][1]}"
                    )


def aggregate_model(model: str, seeds: dict[int, dict], n_perm: int, n_boot: int) -> dict:
    sids = sorted(seeds)
    lam_seed = [float(seeds[s]["observed"]["lambda_auroc"]) for s in sids]
    f1_seed = [float(seeds[s]["observed"]["probe_macro_f1"]) for s in sids]
    lam_mean = float(np.mean(lam_seed))
    lam_sd = float(np.std(lam_seed, ddof=1)) if len(lam_seed) > 1 else 0.0

    null_auc_by_seed = [np.asarray(seeds[s]["null"]["macro_auroc"], dtype=float) for s in sids]
    null_f1_by_seed = [np.asarray(seeds[s]["null"]["macro_f1"], dtype=float) for s in sids]
    null_auc_seedavg = L.seed_average_boot(null_auc_by_seed)
    null_f1_seedavg = L.seed_average_boot(null_f1_by_seed)
    if any(len(a) != n_perm for a in null_auc_by_seed):
        raise AssertionError(f"{model}: null length != n_perm")

    boot_by_seed = [np.asarray(seeds[s]["bootstrap"]["lambda"], dtype=float) for s in sids]
    if any(len(a) != n_boot for a in boot_by_seed):
        raise AssertionError(f"{model}: bootstrap length != n_boot")
    boot_seedavg = L.seed_average_boot(boot_by_seed)
    ci = L.quantile_ci(boot_seedavg)

    T_seed = [float(seeds[s]["quadratic"]["T"]) for s in sids]
    fb_seed = [float(seeds[s]["quadratic"]["frac_between"]) for s in sids]
    nullT_by_seed = [np.asarray(seeds[s]["quadratic"]["null_T"], dtype=float) for s in sids]
    nullT_seedavg = L.seed_average_boot(nullT_by_seed) if all(len(a) > 0 for a in nullT_by_seed) else None
    T_mean = float(np.mean(T_seed))

    q95 = float(np.nanquantile(null_auc_seedavg, 0.95))
    p_perm = L.p_perm_upper(lam_mean, null_auc_seedavg)
    q = {
        "seeds": sids,
        "n_seeds": len(sids),
        "n_wells": int(seeds[sids[0]]["n_wells"]),
        "n_compounds": int(seeds[sids[0]]["n_compounds"]),
        "concepts": seeds[sids[0]]["concepts"],
        # observed
        "lambda_seed": lam_seed,
        "lambda_mean": lam_mean,
        "lambda_sd": lam_sd,
        "probe_macro_f1_seed": f1_seed,
        "probe_macro_f1_mean": float(np.mean(f1_seed)),
        "probe_macro_f1_sd": float(np.std(f1_seed, ddof=1)) if len(f1_seed) > 1 else 0.0,
        # matched label-permutation null (seed-averaged)
        "null": {
            "n_perm": int(n_perm),
            "lambda_mean": float(np.nanmean(null_auc_seedavg)),
            "lambda_sd": float(np.nanstd(null_auc_seedavg)),
            "lambda_q95": q95,
            "macro_f1_mean": float(np.nanmean(null_f1_seedavg)),
            "macro_f1_sd": float(np.nanstd(null_f1_seedavg)),
        },
        "p_perm": float(p_perm),
        "leakage_present": bool(p_perm < 0.05 and lam_mean > q95),
        # compound-cluster bootstrap (seed-averaged)
        "bootstrap": {
            "n_boot": int(n_boot),
            "mean": float(np.nanmean(boot_seedavg)),
            "sd": float(np.nanstd(boot_seedavg)),
            "ci95": ci,
        },
        # S2 quadratic residual label-structure test
        "quadratic": {
            "T_seed": T_seed,
            "T_mean": T_mean,
            "frac_between_seed": fb_seed,
            "frac_between_mean": float(np.mean(fb_seed)),
            "null_T_mean": float(np.nanmean(nullT_seedavg)) if nullT_seedavg is not None else None,
            "null_T_sd": float(np.nanstd(nullT_seedavg)) if nullT_seedavg is not None else None,
            "null_T_q95": float(np.nanquantile(nullT_seedavg, 0.95)) if nullT_seedavg is not None else None,
            "p_perm_T": float(L.p_perm_upper(T_mean, nullT_seedavg)) if nullT_seedavg is not None else None,
        },
    }
    return q, boot_seedavg


def aggregate_paired(boot_model: np.ndarray, lambda_model: float,
                     baseline: str, boot_base: np.ndarray, lambda_base: float) -> dict:
    """Paired ΔΛ = Λ_model − Λ_baseline on identical bootstrap resamples."""
    d = np.asarray(boot_model, dtype=float) - np.asarray(boot_base, dtype=float)
    ci = L.quantile_ci(d)
    point = float(lambda_model - lambda_base)
    lo, hi = ci
    return {
        "baseline": baseline,
        "delta_lambda": point,
        "delta_boot_mean": float(np.nanmean(d)),
        "delta_boot_sd": float(np.nanstd(d)),
        "bootstrap_ci95": [lo, hi],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "reduces_leakage": bool(point < 0 and hi < 0),
        "n_boot": int(len(d)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "experiments" / "runs" / "primary"))
    ap.add_argument("--models", default="vCBM,mCBM",
                    help="models with a concept layer (z_hat_* columns); CO-TRUE has no predicted concepts")
    ap.add_argument("--seeds", default=None, help="optional comma-separated seed filter")
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "metrics" / "primary" / "h1_lambda.json"))
    ap.add_argument("--cache-dir", default=None,
                    help="per (model, seed) part cache (default: <out dir>/lambda_cache)")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--perm-seed", type=int, default=PERM_SEED)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="ignore cached parts")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_path.parent / "lambda_cache")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seed_filter = [int(s) for s in args.seeds.split(",")] if args.seeds else None

    jobs = []
    for m in models:
        seeds = _available_seeds(runs_dir, m)
        if seed_filter is not None:
            seeds = [s for s in seeds if s in seed_filter]
        for s in seeds:
            jobs.append((m, s))
    print(f"[lambda] {len(jobs)} part(s): {jobs}", flush=True)
    print(f"[lambda] n_perm={args.n_perm} n_boot={args.n_boot} n_jobs={args.n_jobs}", flush=True)

    if not args.aggregate_only:
        if args.n_jobs > 1:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=args.n_jobs)(
                delayed(_compute_part)(m, s, str(runs_dir), str(cache_dir),
                                       args.n_perm, args.n_boot, args.perm_seed,
                                       args.boot_seed, args.force)
                for m, s in jobs
            )
        else:
            results = [
                _compute_part(m, s, str(runs_dir), str(cache_dir),
                              args.n_perm, args.n_boot, args.perm_seed,
                              args.boot_seed, args.force)
                for m, s in jobs
            ]
    else:
        results = []

    # Load every part from cache (freshly computed or reused).
    parts: dict[str, dict[int, dict]] = {}
    for m, s in jobs:
        p = _part_paths(cache_dir, m, s)
        if not p.exists():
            raise FileNotFoundError(f"part missing after run: {p}")
        parts.setdefault(m, {})[s] = json.loads(p.read_text())
    _verify_alignment(parts)

    summary = {
        "metric": "Lambda (residual-probe leakage macro one-vs-rest AUROC)",
        "protocol": "protocol v1.1 5.1 / protocol v2.0 4.1",
        "generated": _dt.date.today().isoformat(),
        "config": {
            "n_perm": int(args.n_perm), "n_boot": int(args.n_boot),
            "perm_seed": int(args.perm_seed), "boot_seed": int(args.boot_seed),
            "probe_C": L.PROBE_C, "probe_max_iter": L.PROBE_MAX_ITER,
            "n_classes": L.N_CLASSES,
            "decision_rule": "leakage present iff Lambda > null q95 (p_perm < 0.05); "
                             "reduces leakage iff Delta_Lambda < 0 with 95% paired "
                             "compound-cluster bootstrap CI excluding 0",
            "baseline": args.baseline,
            "models": models,
            "seeds": seed_filter,
            "runs_dir": str(runs_dir),
        },
        "models": {},
        "paired": {},
    }
    boots = {}
    lambdas = {}
    for m, seeds in parts.items():
        q, boot = aggregate_model(m, seeds, args.n_perm, args.n_boot)
        summary["models"][m] = q
        boots[m] = boot
        lambdas[m] = q["lambda_mean"]
        print(f"[lambda] {m}: Lambda={q['lambda_mean']:.4f}±{q['lambda_sd']:.4f} "
              f"(n_seeds={q['n_seeds']}), null q95={q['null']['lambda_q95']:.4f}, "
              f"p_perm={q['p_perm']:.4g}, CI95={q['bootstrap']['ci95']}, "
              f"leakage_present={q['leakage_present']}", flush=True)

    base = args.baseline
    if base in boots:
        for m in boots:
            if m == base:
                continue
            summary["paired"][m] = aggregate_paired(
                boots[m], lambdas[m], base, boots[base], lambdas[base]
            )
            pr = summary["paired"][m]
            print(f"[lambda] paired {m} - {base}: Delta_Lambda={pr['delta_lambda']:+.4f} "
                  f"CI95={pr['bootstrap_ci95']} reduces={pr['reduces_leakage']}", flush=True)
    elif len(boots) > 1:
        print(f"[lambda] baseline {base} not in models; skipping paired comparisons", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[lambda] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
