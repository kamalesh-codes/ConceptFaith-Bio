#!/usr/bin/env python3
"""Diagnostic D1 — fixed-probe compound-cluster bootstrap for the Λ metric.

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 (descriptive diagnostic; no
decision rule changes). Motivation: the frozen Λ bootstrap
(``conceptfaith.audit.leakage.bootstrap_lambda_series``) **re-fits the cross-fitted OOF
probe on every compound-cluster resample**, so the bootstrap distributions are shifted
toward zero relative to the point estimates (vCBM boot mean 0.548 vs point 0.766; PG-CBM
0.298 vs 0.350; paired ΔΛ boot mean -0.250 vs point -0.416).

D1 pre-specifies, on the frozen 302-well treated OOF residuals (canonical plate|well
order), for each model in {vCBM, mCBM, PG-CBM primary, λ_ld=0, λ_sc=0, HSIC surrogate,
shuffled-SC}:

1. Reproduce point Λ per seed (cross-fitted multinomial LR probe C=1.0, max_iter 2000,
   pooled OOF macro one-vs-rest AUROC; mean over the 5 seeds) and report the max abs
   difference to the stored value.
2. **Fixed-probe bootstrap**: keep the point-estimate OOF probe probabilities fixed,
   resample the 38 compound clusters with the frozen draw matrix
   ``draw_cluster_bootstrap(38, 10000, seed=20261225)``, recompute macro-AUROC on the
   resampled rows (same class-skip rule as ``macro_auroc``), average over seeds; report
   mean, sd, 95% percentile CI, and paired ΔΛ vs vCBM (same draws) next to the stored
   re-fit bootstrap values.

The fixed-probe bootstrap conditions on the fitted probe and ignores probe-fitting
uncertainty; the frozen bootstrap re-fits the probe on every resample. Both intervals are
reported; no decision changes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from conceptfaith.audit import leakage as L  # noqa: E402
from model_utils import CONCEPTS, EXPERIMENTS, ROOT, save_json  # noqa: E402

# Model name -> (subdir under runs dir, file name). Frozen comparator concepts live in
# experiments/runs/primary; PG-CBM variants in experiments/pgcbm_runs/<stage>.
FROZEN_MODELS = {"vCBM": "vCBM_oof_concepts.csv", "mCBM": "mCBM_oof_concepts.csv"}
PGCBM_STAGES = {
    "PG-CBM_primary": "primary",
    "PG-CBM_ablate_ld0": "ablate_ld0",
    "PG-CBM_ablate_sc0": "ablate_sc0",
    "PG-CBM_ablate_hsic": "ablate_hsic",
    "PG-CBM_ablate_shuffle_sc": "ablate_shuffle_sc",
}
BASELINE = "vCBM"

# Stored values from the verified frozen audit JSONs (provenance: core
# ``experiments/metrics/pgcbm/core/primary/h1_lambda.json`` (vCBM, mCBM, PG-CBM) and
# ``experiments/metrics/pgcbm/ablations/h1_lambda_ablations.json`` (variants + paired)).
# Used only to (i) verify that point Λ is reproduced exactly and (ii) print the stored
# re-fit bootstrap numbers next to the D1 fixed-probe numbers.
STORED_REFERENCE = {
    "vCBM": {
        "lambda_mean": 0.7659814211150364,
        "lambda_seed": [0.7842122239380792, 0.838172632672662, 0.7328827959918526,
                        0.694317307799888, 0.7803221451727004],
        "boot_mean": 0.5479290120170156, "boot_sd": 0.07080212594333529,
        "boot_ci95": [0.4122961261262595, 0.686786782248199],
    },
    "mCBM": {
        "lambda_mean": 0.31125499468607976,
        "lambda_seed": [0.31610731807347264, 0.28182441735025215, 0.30704150061150637,
                        0.2942086005762214, 0.3570931368189462],
        "boot_mean": 0.24333409367415265, "boot_sd": 0.03907820402740227,
        "boot_ci95": [0.17903551875501802, 0.3297132346511971],
    },
    "PG-CBM_primary": {
        "lambda_mean": 0.34994466522503465,
        "lambda_seed": [0.3541121920001349, 0.36141365493804706, 0.38635333503333863,
                        0.34325168088805297, 0.3045924632655997],
        "boot_mean": 0.2982770865133747, "boot_sd": 0.0458896957097079,
        "boot_ci95": [0.21715735370266046, 0.39745449704760527],
    },
    "PG-CBM_ablate_ld0": {
        "lambda_mean": 0.42667057494812866,
        "lambda_seed": [0.45532071771508437, 0.43348718281266735, 0.4214146326596823,
                        0.44022757250341, 0.38290276904979953],
        "boot_mean": 0.3432059316089817, "boot_sd": 0.04278141544254957,
        "boot_ci95": [0.2618964510704023, 0.42690487590494963],
    },
    "PG-CBM_ablate_sc0": {
        "lambda_mean": 0.3647228117345525,
        "lambda_seed": [0.30766473704585223, 0.40265500986667796, 0.3205673538872724,
                        0.3844394448568536, 0.40828751301610633],
        "boot_mean": 0.3042633209174047, "boot_sd": 0.04131721329199635,
        "boot_ci95": [0.23035479035508194, 0.3913554031616863],
    },
    "PG-CBM_ablate_hsic": {
        "lambda_mean": 0.3761338939517618,
        "lambda_seed": [0.4241442148419825, 0.3777277944482313, 0.3375947660201022,
                        0.3679394418783053, 0.3732632525701875],
        "boot_mean": 0.30890947720858175, "boot_sd": 0.04227404868526612,
        "boot_ci95": [0.23181805346723866, 0.39759950521501897],
    },
    "PG-CBM_ablate_shuffle_sc": {
        "lambda_mean": 0.5219450993871323,
        "lambda_seed": [0.5433306438326794, 0.549017687990156, 0.5105458051841142,
                        0.5659008312614638, 0.4409305286672484],
        "boot_mean": 0.3884742668992702, "boot_sd": 0.04686718909066856,
        "boot_ci95": [0.29768936682007613, 0.4813072773735785],
    },
}
STORED_PAIRED = {
    "mCBM": {"delta_lambda": -0.45472642642895666,
             "delta_boot_mean": -0.3045949183428629, "delta_boot_sd": 0.0693115126375975,
             "bootstrap_ci95": [-0.44398466184751584, -0.17029959654850996]},
    "PG-CBM_primary": {"delta_lambda": -0.4160367558900018,
                       "delta_boot_mean": -0.2496519255036409,
                       "delta_boot_sd": 0.05241109890484854,
                       "bootstrap_ci95": [-0.35107849858956325, -0.14800424877682525]},
    "PG-CBM_ablate_ld0": {"delta_lambda": -0.33931084616690776,
                          "delta_boot_mean": -0.2047230804080339,
                          "delta_boot_sd": 0.04469623859635115,
                          "bootstrap_ci95": [-0.29176373572839015, -0.11744830425111352]},
    "PG-CBM_ablate_sc0": {"delta_lambda": -0.4012586093804839,
                          "delta_boot_mean": -0.24366569109961098,
                          "delta_boot_sd": 0.051687222329815354,
                          "bootstrap_ci95": [-0.343461369550892, -0.14479540429543086]},
    "PG-CBM_ablate_hsic": {"delta_lambda": -0.38984752716327464,
                           "delta_boot_mean": -0.23901953480843385,
                           "delta_boot_sd": 0.052428262034020144,
                           "bootstrap_ci95": [-0.340106416296924, -0.1375396273924657]},
    "PG-CBM_ablate_shuffle_sc": {"delta_lambda": -0.24403632172790413,
                                 "delta_boot_mean": -0.15945474511774532,
                                 "delta_boot_sd": 0.0472331858324172,
                                 "bootstrap_ci95": [-0.2534997043284824, -0.0693661029366392]},
}

N_BOOT = 10000
BOOT_SEED = 20261225
SEEDS = [0, 1, 2, 3, 4]
DEFAULT_OUT = ROOT / "experiments/metrics/pgcbm/lambda_bootstrap_diagnostic"


# --------------------------------------------------------------------------- #
# Model sources / loading
# --------------------------------------------------------------------------- #
def model_paths(runs_dir: Path, pgcbm_runs_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for m, fn in FROZEN_MODELS.items():
        out[m] = Path(runs_dir) / fn
    for m, stage in PGCBM_STAGES.items():
        out[m] = Path(pgcbm_runs_dir) / stage / "PG-CBM_oof_concepts.csv"
    return out


def load_frames(path: Path, concepts, seeds=SEEDS) -> dict:
    """Attempt each seed: canonical plate|well-sorted residual frames + proba."""
    df = pd.read_csv(path)
    frames = {}
    for s in seeds:
        fr = L.oof_residual_frame(df, concepts, seed=s)
        fr = L.sort_frame_by_well(fr)
        frames[s] = fr
    return frames


def keys_of(fr: dict) -> list[str]:
    return [f"{p}|{w}" for p, w in zip(fr["plate"], fr["well"])]


# --------------------------------------------------------------------------- #
# Fixed-probe cluster bootstrap
# --------------------------------------------------------------------------- #
def make_boot_index(compound: np.ndarray, choices: np.ndarray) -> list[np.ndarray]:
    """Row indices for every compound-cluster bootstrap draw (same draws for all models)."""
    _, idx_by = L.cluster_index_lists(compound)
    return [np.concatenate([idx_by[int(i)] for i in ch]) for ch in choices]


def _macro_auroc_resampled(proba_stack: np.ndarray, yb: np.ndarray,
                           n_seeds: int, n_classes: int = L.N_CLASSES) -> np.ndarray:
    """Vectorised macro-AUROC per seed for the stacked (n_b, n_seeds*n_classes) probs.

    Mirrors ``leakage.macro_auroc`` exactly: average ranks per column (tie-aware) and
    classes with zero positives or zero negatives are skipped.
    """
    n_b = len(yb)
    y_mat = yb[:, None] == np.arange(n_classes)[None, :]  # (n_b, C)
    n1 = y_mat.sum(axis=0)  # (C,)
    n0 = n_b - n1
    valid = (n1 > 0) & (n0 > 0)
    ranks = rankdata(proba_stack, axis=0)  # (n_b, n_seeds*C)
    out = np.empty(n_seeds, dtype=float)
    for s in range(n_seeds):
        r = ranks[:, s * n_classes:(s + 1) * n_classes]
        num = (r * y_mat).sum(axis=0) - n1 * (n1 + 1) / 2.0
        den = n1 * n0
        ok = valid & (den > 0)
        if ok.any():
            out[s] = float(np.mean(num[ok] / den[ok]))
        else:
            out[s] = np.nan
    return out


def fixed_probe_bootstrap(probas: list[np.ndarray], y: np.ndarray,
                          idx_draws: list[np.ndarray],
                          n_classes: int = L.N_CLASSES) -> dict:
    """Fixed-probe compound-cluster bootstrap of Λ.

    ``probas`` are the point-estimate cross-fitted OOF probe probabilities per seed
    (aligned rows), ``idx_draws`` the resampled row indices from the frozen draw matrix.
    """
    stack = np.concatenate([np.asarray(p, dtype=float) for p in probas], axis=1)
    n_seeds = len(probas)
    by_seed = np.empty((n_seeds, len(idx_draws)), dtype=float)
    for b, idx in enumerate(idx_draws):
        yb = y[idx]
        by_seed[:, b] = _macro_auroc_resampled(stack[idx], yb, n_seeds, n_classes)
    seed_avg = np.nanmean(by_seed, axis=0)
    return {"by_seed": by_seed, "seed_avg": seed_avg}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(runs_dir: Path, pgcbm_runs_dir: Path, out_dir: Path, n_boot: int = N_BOOT,
        boot_seed: int = BOOT_SEED, models: list[str] | None = None,
        concepts=CONCEPTS, seeds=SEEDS) -> dict:
    t0 = time.time()
    paths = model_paths(runs_dir, pgcbm_runs_dir)
    names = models or list(paths.keys())
    for m in names:
        if m not in paths:
            raise KeyError(f"unknown model {m}")
        if not paths[m].exists():
            raise FileNotFoundError(paths[m])

    # 1. load frames and check row alignment across models/seeds
    frames: dict[str, dict[int, dict]] = {}
    ref_keys = ref_y = ref_fold = ref_comp = None
    for m in names:
        frames[m] = load_frames(paths[m], concepts, seeds)
        for s in seeds:
            fr = frames[m][s]
            ks = keys_of(fr)
            if ref_keys is None:
                ref_keys, ref_y, ref_fold, ref_comp = ks, fr["y"], fr["fold"], fr["compound"]
            if ks != ref_keys or not np.array_equal(fr["y"], ref_y) or \
                    not np.array_equal(fr["fold"], ref_fold) or \
                    not np.array_equal(fr["compound"], ref_comp):
                raise AssertionError(f"alignment mismatch: model={m} seed={s}")
    n = len(ref_y)
    n_comp = len(set(ref_comp.tolist()))

    # 2. point Λ + point OOF probe probabilities per seed (frozen probe convention)
    point: dict[str, dict] = {}
    probas: dict[str, list[np.ndarray]] = {}
    for m in names:
        lam_seed, f1_seed, plist = [], [], []
        for s in seeds:
            fr = frames[m][s]
            met = L.lambda_metrics(fr["resid"], fr["y"], fr["fold"])
            lam_seed.append(float(met["lambda_auroc"]))
            f1_seed.append(float(met["probe_macro_f1"]))
            plist.append(met["probe_proba"])
        probas[m] = plist
        point[m] = {
            "lambda_point_seed": lam_seed,
            "lambda_point_mean": float(np.mean(lam_seed)),
            "probe_macro_f1_mean": float(np.mean(f1_seed)),
        }
        ref = STORED_REFERENCE.get(m)
        if ref is not None:
            point[m]["stored_lambda_mean"] = ref["lambda_mean"]
            point[m]["repro_abs_diff_mean"] = float(abs(np.mean(lam_seed) - ref["lambda_mean"]))
            point[m]["repro_max_abs_diff_seed"] = float(
                np.max(np.abs(np.asarray(lam_seed) - np.asarray(ref["lambda_seed"]))))
        print(f"[point] {m}: Lambda={point[m]['lambda_point_mean']:.6f} "
              f"repro_diff={point[m].get('repro_abs_diff_mean')}", flush=True)

    # 3. frozen draw matrix and fixed-probe bootstrap
    choices = L.draw_cluster_bootstrap(n_comp, n_boot, seed=boot_seed)
    idx_draws = make_boot_index(ref_comp, choices)
    boots: dict[str, dict] = {}
    for m in names:
        t1 = time.time()
        res = fixed_probe_bootstrap(probas[m], ref_y, idx_draws)
        boots[m] = res
        ci = L.quantile_ci(res["seed_avg"])
        print(f"[boot] {m}: fixed mean={res['seed_avg'].mean():.4f} sd={res['seed_avg'].std():.4f} "
              f"ci95=({ci[0]:.4f},{ci[1]:.4f}) [{time.time() - t1:.1f}s]", flush=True)

    # 4. assemble summary
    out_models: dict[str, dict] = {}
    for m in names:
        avg = boots[m]["seed_avg"]
        ci = L.quantile_ci(avg)
        ref = STORED_REFERENCE.get(m)
        entry = dict(point[m])
        entry["fixed_bootstrap"] = {
            "n_boot": int(n_boot), "boot_seed": int(boot_seed),
            "mean": float(np.nanmean(avg)), "sd": float(np.nanstd(avg)),
            "ci95": [float(ci[0]), float(ci[1])],
            "n_nonfinite": int(np.sum(~np.isfinite(avg))),
        }
        if ref is not None:
            entry["refit_bootstrap_stored"] = {
                "mean": ref["boot_mean"], "sd": ref["boot_sd"], "ci95": list(ref["boot_ci95"]),
                "source": "frozen audit JSON (experiments/metrics/pgcbm/{core,ablations})",
            }
        if m != BASELINE and BASELINE in names:
            d = avg - boots[BASELINE]["seed_avg"]
            ci_d = L.quantile_ci(d)
            paired = {
                "baseline": BASELINE,
                "delta_lambda_point": float(point[m]["lambda_point_mean"] -
                                            point[BASELINE]["lambda_point_mean"]),
                "fixed_bootstrap": {
                    "delta_boot_mean": float(np.nanmean(d)), "delta_boot_sd": float(np.nanstd(d)),
                    "ci95": [float(ci_d[0]), float(ci_d[1])],
                    "ci_excludes_zero": bool(ci_d[0] > 0 or ci_d[1] < 0),
                },
            }
            if m in STORED_PAIRED:
                paired["refit_bootstrap_stored"] = {
                    "delta_lambda": STORED_PAIRED[m]["delta_lambda"],
                    "delta_boot_mean": STORED_PAIRED[m]["delta_boot_mean"],
                    "delta_boot_sd": STORED_PAIRED[m]["delta_boot_sd"],
                    "ci95": list(STORED_PAIRED[m]["bootstrap_ci95"]),
                    "ci_excludes_zero": bool(STORED_PAIRED[m]["bootstrap_ci95"][0] > 0 or
                                             STORED_PAIRED[m]["bootstrap_ci95"][1] < 0),
                }
            entry["paired_vs_baseline"] = paired
        out_models[m] = entry

    summary = {
        "diagnostic": "D1 fixed-probe compound-cluster bootstrap for Λ (descriptive only)",
        "protocol": "experiments/protocol.md §12 (pre-specified 2026-12-26, D1)",
        "generated": datetime.now(timezone.utc).isoformat(),
        "config": {
            "n_boot": int(n_boot), "boot_seed": int(boot_seed), "seeds": list(seeds),
            "n_wells": int(n), "n_compounds": int(n_comp), "probe_C": float(L.PROBE_C),
            "probe_max_iter": int(L.PROBE_MAX_ITER), "n_classes": int(L.N_CLASSES),
            "baseline": BASELINE, "models": list(names),
            "runs_dir": str(runs_dir), "pgcbm_runs_dir": str(pgcbm_runs_dir),
            "note": ("fixed-probe bootstrap keeps the point-estimate cross-fitted OOF probe "
                     "probabilities fixed and resamples the 38 compound clusters with the "
                     "frozen draw matrix; the stored re-fit bootstrap re-fits the probe per "
                     "resample. Both intervals are reported; no decision rule changes."),
        },
        "models": out_models,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_dir / "lambda_fixedprobe_diagnostic.json")
    rows = []
    for m, e in out_models.items():
        row = {
            "model": m,
            "lambda_point_mean": e["lambda_point_mean"],
            "fixed_boot_mean": e["fixed_bootstrap"]["mean"],
            "fixed_boot_sd": e["fixed_bootstrap"]["sd"],
            "fixed_ci95_low": e["fixed_bootstrap"]["ci95"][0],
            "fixed_ci95_high": e["fixed_bootstrap"]["ci95"][1],
            "repro_abs_diff_mean": e.get("repro_abs_diff_mean"),
        }
        if "refit_bootstrap_stored" in e:
            row["refit_boot_mean"] = e["refit_bootstrap_stored"]["mean"]
            row["refit_boot_sd"] = e["refit_bootstrap_stored"]["sd"]
            row["refit_ci95_low"] = e["refit_bootstrap_stored"]["ci95"][0]
            row["refit_ci95_high"] = e["refit_bootstrap_stored"]["ci95"][1]
        if "paired_vs_baseline" in e:
            p = e["paired_vs_baseline"]
            row["delta_lambda_point"] = p["delta_lambda_point"]
            row["delta_fixed_mean"] = p["fixed_bootstrap"]["delta_boot_mean"]
            row["delta_fixed_ci95_low"] = p["fixed_bootstrap"]["ci95"][0]
            row["delta_fixed_ci95_high"] = p["fixed_bootstrap"]["ci95"][1]
            if "refit_bootstrap_stored" in p:
                row["delta_refit_mean"] = p["refit_bootstrap_stored"]["delta_boot_mean"]
                row["delta_refit_ci95_low"] = p["refit_bootstrap_stored"]["ci95"][0]
                row["delta_refit_ci95_high"] = p["refit_bootstrap_stored"]["ci95"][1]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "lambda_fixedprobe_diagnostic.csv", index=False)
    print(f"[done] {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(EXPERIMENTS / "runs/primary"))
    ap.add_argument("--pgcbm-runs-dir", default=str(EXPERIMENTS / "pgcbm_runs"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--models", default=None,
                    help="comma-separated subset (default: all 7 models)")
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    run(Path(args.runs_dir), Path(args.pgcbm_runs_dir), Path(args.out_dir),
        n_boot=args.n_boot, boot_seed=args.boot_seed, models=models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
