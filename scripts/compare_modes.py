#!/usr/bin/env python3
"""Compare OOF metrics across split regimes (H5 data-leakage controls).

- random well-level control vs primary compound-grouped split (paired compound-cluster bootstrap)
- plate-grouped CV vs primary on treated wells (and plate 13-class overview)
Also computes concept-leakage gap (vCBM - CO-TRUE) per mode.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from compute_faithfulness_metrics import macro_f1_counts

ROOT = Path(os.environ.get("CONCEPTFAITH_ROOT", Path(__file__).resolve().parents[1]))
RUNS = ROOT / "experiments/runs"
PGCBM_RUNS = ROOT / "experiments/pgcbm_runs"
MET = ROOT / "experiments/metrics"
N_BOOT = 10000
SEED = 20261221


def load_pred(mode, model):
    p = (PGCBM_RUNS if model == "PG-CBM" else RUNS) / mode / f"{model}_oof_probs.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["seed"] == 0].reset_index(drop=True)
    classes = [c[2:] for c in d.columns if c.startswith("p_")]
    proba = d[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
    dmso_idx = classes.index("DMSO")
    proba12 = proba.copy(); proba12[:, dmso_idx] = -np.inf
    out = pd.DataFrame({
        "key": d["plate"].astype(str) + "|" + d["well"].astype(str),
        "compound": d["compound"].to_numpy(),
        "moa": d["moa"].to_numpy(),
        "y": d["y_true_idx"].to_numpy(dtype=int),
        "p12": np.argmax(proba12, axis=1),
        "p13": np.argmax(proba, axis=1),
    })
    return out


def paired_diff(df_a, df_b, pred_col="p12", n_classes=13, eval_labels=None, seed=SEED):
    if eval_labels is None:
        eval_labels = list(range(12))
    # align by key, keep treated only for common treated comparison
    a = df_a[df_a["moa"] != "DMSO"].set_index("key").sort_index()
    b = df_b[df_b["moa"] != "DMSO"].set_index("key").sort_index()
    common = a.index.intersection(b.index)
    a = a.loc[common]; b = b.loc[common]
    assert (a["y"].to_numpy() == b["y"].to_numpy()).all()
    y = a["y"].to_numpy(dtype=int)
    comp = a["compound"].to_numpy()
    pa = a[pred_col].to_numpy(dtype=int)
    pb = b[pred_col].to_numpy(dtype=int)
    point_a = macro_f1_counts(y, pa, n_classes, eval_labels)
    point_b = macro_f1_counts(y, pb, n_classes, eval_labels)
    compounds = sorted(pd.unique(comp))
    idx = {c: np.where(comp == c)[0] for c in compounds}
    rng = np.random.default_rng(seed)
    da = np.empty(N_BOOT); db = np.empty(N_BOOT)
    for i in range(N_BOOT):
        picks = rng.integers(0, len(compounds), size=len(compounds))
        ii = np.concatenate([idx[compounds[p]] for p in picks])
        da[i] = macro_f1_counts(y[ii], pa[ii], n_classes, eval_labels)
        db[i] = macro_f1_counts(y[ii], pb[ii], n_classes, eval_labels)
    diff = da - db
    out = {
        "n_common_wells": int(len(common)),
        "a_macro_f1": float(point_a), "b_macro_f1": float(point_b),
        "a_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "b_ci": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
        "diff_a_minus_b": float(point_a - point_b),
        "diff_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "p_boot_two_sided": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
    }
    return out


def main(models=None, out_dir=None):
    models = models or ["BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM", "PG-CBM"]
    out = Path(out_dir) if out_dir else MET
    out.mkdir(parents=True, exist_ok=True)
    summary = {"description": "H5 split-regime comparisons using seed 0 pooled OOF macro-F1 (12 MoA classes on treated wells); paired compound-cluster bootstrap 10,000 resamples; positive diff random-primary indicates data-leakage inflation.", "random_minus_primary": {}, "plate_minus_primary_treated12": {}, "leak_gap_vCBM_minus_CO_TRUE": {}, "leak_gap_PG-CBM_minus_CO_TRUE": {}}
    for model in models:
        pr = load_pred("primary", model)
        ra = load_pred("random", model)
        pl = load_pred("plate", model)
        if pr is not None and ra is not None:
            res = paired_diff(ra, pr)
            summary["random_minus_primary"][model] = res
            print(f"random-primary {model}: {res['a_macro_f1']:.3f} - {res['b_macro_f1']:.3f} = {res['diff_a_minus_b']:+.3f} CI {res['diff_ci']}")
        if pr is not None and pl is not None:
            res = paired_diff(pl, pr)
            summary["plate_minus_primary_treated12"][model] = res
            print(f"plate-primary {model}: {res['a_macro_f1']:.3f} - {res['b_macro_f1']:.3f} = {res['diff_a_minus_b']:+.3f} CI {res['diff_ci']}")
    # concept leakage gap within each mode
    for mode in ["primary", "random", "plate"]:
        c = load_pred(mode, "CO-TRUE")
        for model, key in [("vCBM", "leak_gap_vCBM_minus_CO_TRUE"), ("PG-CBM", "leak_gap_PG-CBM_minus_CO_TRUE")]:
            v = load_pred(mode, model)
            if v is not None and c is not None:
                res = paired_diff(v, c)
                summary[key][mode] = res
                print(f"leak gap {mode}: {model}-CO-TRUE = {res['diff_a_minus_b']:+.3f} CI {res['diff_ci']}")
    with open(out / "cross_mode_comparison.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    rows = []
    for section, d in summary.items():
        if not isinstance(d, dict):
            continue
        for key, val in d.items():
            if isinstance(val, dict) and "diff_a_minus_b" in val:
                rows.append({"section": section, "key": key, **{k: val[k] for k in ["a_macro_f1", "b_macro_f1", "diff_a_minus_b", "p_boot_two_sided", "n_common_wells"]},
                             "diff_ci_low": val["diff_ci"][0], "diff_ci_high": val["diff_ci"][1]})
    pd.DataFrame(rows).to_csv(out / "cross_mode_comparison.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="BB-LR,BB-MLP,CO-TRUE,vCBM,mCBM,PG-CBM")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    main([m.strip() for m in args.models.split(",") if m.strip()], args.out_dir)
