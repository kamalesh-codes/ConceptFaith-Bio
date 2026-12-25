#!/usr/bin/env python3
"""PG-CBM pre-registered audit summary (protocol v2.0 §4.2–4.3).

Computes, from the frozen OOF artifacts (no refitting/model selection):

* per-model OOF performance (macro-F1_12 on treated wells, accuracy, mean log p(true))
  for the PG-CBM primary run, pre-registered ablations, split controls, and reference models;
* **M2 accuracy non-inferiority**: Δ macro-F1 = macro-F1(PG-CBM) − macro-F1(vCBM),
  5-seed mean, paired compound-cluster bootstrap (10,000 resamples), margin −0.03;
  plus the paired per-well mean log p(true) secondary diagnostic;
* paired Δ macro-F1 / Δ mean log p(true) for each ablation vs vCBM;
* **S1 Δ_leak** = macro-F1(head on predicted concepts) − macro-F1(head on true concepts),
  paired by well, with macro-AUROC and mean log p(true), 5-seed? seed-0 pooled OOF
  per the frozen audit protocol (seed 0).

All bootstrap draws use the shared compound-cluster seed ``BOOT_SEED`` (20261221).
Bootstrapped macro-AUROC skips classes absent from a resample (recorded in the JSON).
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from compute_faithfulness_metrics import (
    BOOT_SEED,
    DMSO,
    N_BOOT,
    PGCBM_RUNS,
    ROOT,
    RUNS,
    auc_fast,
    load_model_bundle,
    logits_from,
    macro_f1_counts,
    softmax,
)

EVAL_LABELS = list(range(12))
M2_MARGIN = -0.03

VARIANT_DIRS = {
    "pgcbm_primary": PGCBM_RUNS / "primary",
    "pgcbm_ablate_ld0": PGCBM_RUNS / "ablate_ld0",
    "pgcbm_ablate_sc0": PGCBM_RUNS / "ablate_sc0",
    "pgcbm_ablate_hsic": PGCBM_RUNS / "ablate_hsic",
    "pgcbm_ablate_shuffle_sc": PGCBM_RUNS / "ablate_shuffle_sc",
    "pgcbm_random": PGCBM_RUNS / "random",
    "pgcbm_plate": PGCBM_RUNS / "plate",
}


def _classes_from_probs(df: pd.DataFrame) -> list[str]:
    return [c[2:] for c in df.columns if c.startswith("p_")]


def _treated_eval(df: pd.DataFrame):
    d = df[df["moa"].astype(str) != DMSO].reset_index(drop=True)
    classes = _classes_from_probs(d)
    proba = d[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
    dmso_i = classes.index(DMSO)
    p12 = proba.copy()
    p12[:, dmso_i] = -np.inf
    pred = np.argmax(p12, axis=1)
    y = d["y_true_idx"].to_numpy(dtype=int)
    return d, classes, proba, p12, pred, y


def _macro_f1_from_cm(cm: np.ndarray, n_classes: int = 13, labels=EVAL_LABELS) -> np.ndarray:
    """Vectorised macro-F1 from confusion matrices shaped (..., n_classes, n_classes)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(axis=-2) - tp
    fn = cm.sum(axis=-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1[..., labels].mean(axis=-1)


def _macro_auroc(y: np.ndarray, proba12: np.ndarray) -> float:
    """Macro one-vs-rest AUROC over classes present in y (12 columns)."""
    aucs = []
    for j in EVAL_LABELS:
        yb = y == j
        n1 = int(yb.sum())
        if n1 == 0 or n1 == len(y):
            continue
        aucs.append(auc_fast(yb, proba12[:, j]))
    return float(np.mean(aucs)) if aucs else float("nan")


def _model_performance(df: pd.DataFrame) -> dict:
    d, classes, proba, p12, pred, y = _treated_eval(df)
    seeds = sorted(d["seed"].astype(int).unique())
    rows = []
    for s in seeds:
        idx = np.where(d["seed"].to_numpy(dtype=int) == s)[0]
        ys = y[idx]
        ps = pred[idx]
        rows.append({
            "seed": int(s),
            "n_wells": int(len(idx)),
            "macro_f1_12": float(macro_f1_counts(ys, ps, 13, EVAL_LABELS)),
            "accuracy_12": float((ps == ys).mean()),
            "mean_logp_true": float(np.mean(np.log(np.clip(proba[idx, ys], 1e-12, 1.0)))),
        })
    def _agg(key):
        vals = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "per_seed": rows,
        "macro_f1_12_mean": _agg("macro_f1_12")["mean"],
        "macro_f1_12_sd": _agg("macro_f1_12")["sd"],
        "accuracy_12_mean": _agg("accuracy_12")["mean"],
        "accuracy_12_sd": _agg("accuracy_12")["sd"],
        "mean_logp_true_mean": _agg("mean_logp_true")["mean"],
        "mean_logp_true_sd": _agg("mean_logp_true")["sd"],
    }


def _paired_bootstrap_primary(df_a: pd.DataFrame, df_b: pd.DataFrame,
                              n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired compound-cluster bootstrap for Δ macro-F1 and Δ mean log p(true).

    Both frames are primary-split treated OOF probabilities. Seeding pairs by
    (seed, plate, well); the same compound resample is used for all seeds and models.
    Point Δ = mean over seeds of (macro-F1_a − macro-F1_b).
    """
    da, classes_a, proba_a, _, pred_a, y_a = _treated_eval(df_a)
    db, classes_b, proba_b, _, pred_b, y_b = _treated_eval(df_b)
    assert classes_a == classes_b
    da = da.assign(key=da["plate"].astype(str) + "|" + da["well"].astype(str) + "|" + da["seed"].astype(str))
    db = db.assign(key=db["plate"].astype(str) + "|" + db["well"].astype(str) + "|" + db["seed"].astype(str))
    common = sorted(set(da["key"]) & set(db["key"]))
    assert len(common) == len(da) == len(db), (len(common), len(da), len(db))
    a = da.set_index("key").loc[common]
    b = db.set_index("key").loc[common]
    assert (a["y_true_idx"].to_numpy() == b["y_true_idx"].to_numpy()).all()
    assert (a["compound"].to_numpy() == b["compound"].to_numpy()).all()
    y = a["y_true_idx"].to_numpy(dtype=int)
    comp = a["compound"].to_numpy()
    # Rebuild aligned predictions/probabilities by key order.
    look_a = {k: i for i, k in enumerate(da["key"])}
    look_b = {k: i for i, k in enumerate(db["key"])}
    ia = np.array([look_a[k] for k in common], dtype=int)
    ib = np.array([look_b[k] for k in common], dtype=int)
    pred_a = pred_a[ia]
    pred_b = pred_b[ib]
    proba_a = proba_a[ia]
    proba_b = proba_b[ib]
    seeds = sorted(a["seed"].astype(int).unique())
    compounds = sorted(pd.unique(comp))
    n_comp = len(compounds)
    pos = {c: i for i, c in enumerate(compounds)}
    comp_i = np.array([pos[c] for c in comp], dtype=int)

    # per-seed, per-compound confusion matrices and log-p sums/counts
    cm_a = np.zeros((len(seeds), n_comp, 13, 13), dtype=float)
    cm_b = np.zeros((len(seeds), n_comp, 13, 13), dtype=float)
    sum_logp_a = np.zeros((len(seeds), n_comp), dtype=float)
    sum_logp_b = np.zeros((len(seeds), n_comp), dtype=float)
    count_c = np.zeros((len(seeds), n_comp), dtype=float)
    seed_idx = {int(s): np.where(a["seed"].to_numpy(dtype=int) == int(s))[0] for s in seeds}
    for si, s in enumerate(seeds):
        idx = seed_idx[int(s)]
        ys = y[idx]
        lp_a = np.log(np.clip(proba_a[idx, ys], 1e-12, 1.0))
        lp_b = np.log(np.clip(proba_b[idx, ys], 1e-12, 1.0))
        for ci in range(n_comp):
            m = comp_i[idx] == ci
            if not m.any():
                continue
            count_c[si, ci] = m.sum()
            cm_a[si, ci] = np.bincount(ys[m] * 13 + pred_a[idx][m], minlength=169).reshape(13, 13)
            cm_b[si, ci] = np.bincount(ys[m] * 13 + pred_b[idx][m], minlength=169).reshape(13, 13)
            sum_logp_a[si, ci] = lp_a[m].sum()
            sum_logp_b[si, ci] = lp_b[m].sum()

    point_f1_a = float(np.mean(_macro_f1_from_cm(cm_a.sum(axis=1), 13, EVAL_LABELS)))
    point_f1_b = float(np.mean(_macro_f1_from_cm(cm_b.sum(axis=1), 13, EVAL_LABELS)))
    tot_c = count_c.sum(axis=1)
    point_lp_a = float(np.mean(sum_logp_a.sum(axis=1) / tot_c))
    point_lp_b = float(np.mean(sum_logp_b.sum(axis=1) / tot_c))

    rng = np.random.default_rng(seed)
    f1a = np.empty(n_boot)
    f1b = np.empty(n_boot)
    lpa = np.empty(n_boot)
    lpb = np.empty(n_boot)
    for bi in range(n_boot):
        picks = rng.integers(0, n_comp, size=n_comp)
        f1a[bi] = float(np.mean(_macro_f1_from_cm(cm_a[:, picks].sum(axis=1), 13, EVAL_LABELS)))
        f1b[bi] = float(np.mean(_macro_f1_from_cm(cm_b[:, picks].sum(axis=1), 13, EVAL_LABELS)))
        cc = count_c[:, picks].sum(axis=1)
        lpa[bi] = float(np.mean(sum_logp_a[:, picks].sum(axis=1) / cc))
        lpb[bi] = float(np.mean(sum_logp_b[:, picks].sum(axis=1) / cc))

    def _ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    d_f1 = f1a - f1b
    d_lp = lpa - lpb
    return {
        "n_wells": int(len(common)),
        "n_seeds": len(seeds),
        "n_compounds": int(n_comp),
        "n_boot": int(n_boot),
        "boot_seed": int(seed),
        "a_macro_f1_mean": point_f1_a,
        "b_macro_f1_mean": point_f1_b,
        "delta_macro_f1": point_f1_a - point_f1_b,
        "delta_macro_f1_ci95": _ci(d_f1),
        "p_boot_macro_f1_two_sided": float(2 * min((d_f1 <= 0).mean(), (d_f1 >= 0).mean())),
        "a_mean_logp_true": point_lp_a,
        "b_mean_logp_true": point_lp_b,
        "delta_mean_logp_true": point_lp_a - point_lp_b,
        "delta_mean_logp_true_ci95": _ci(d_lp),
        "p_boot_logp_two_sided": float(2 * min((d_lp <= 0).mean(), (d_lp >= 0).mean())),
    }


def _s1_delta_leak(model: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """S1 Δ_leak: same head on predicted concepts vs true concepts (seed-0 OOF)."""
    bundle = load_model_bundle("primary", model, None)
    probs_df = bundle["probs"]
    y = probs_df["y_true_idx"].to_numpy(dtype=int)
    comp = probs_df["compound"].to_numpy()
    classes13 = bundle["classes13"]
    dmso_i = classes13.index(DMSO)
    cols = [i for i in range(13) if i != dmso_i]
    assert dmso_i == 12 and classes13[-1] == DMSO
    y12 = y.copy()
    assert set(np.unique(y12).tolist()).issubset(set(EVAL_LABELS))
    ppred = softmax(logits_from(bundle["z"], bundle["W_row"], bundle["b_row"]), axis=1)[:, cols]
    ptrue = softmax(logits_from(bundle["z_true"], bundle["W_row"], bundle["b_row"]), axis=1)[:, cols]
    pred_pred = np.argmax(ppred, axis=1)
    pred_true = np.argmax(ptrue, axis=1)
    lp_pred = np.log(np.clip(ppred[np.arange(len(y)), y12], 1e-12, 1.0))
    lp_true = np.log(np.clip(ptrue[np.arange(len(y)), y12], 1e-12, 1.0))

    point = {
        "macro_f1_pred_concepts": float(macro_f1_counts(y12, pred_pred, 12, EVAL_LABELS)),
        "macro_f1_true_concepts": float(macro_f1_counts(y12, pred_true, 12, EVAL_LABELS)),
        "macro_auroc_pred_concepts": _macro_auroc(y12, ppred),
        "macro_auroc_true_concepts": _macro_auroc(y12, ptrue),
        "mean_logp_true_pred_concepts": float(lp_pred.mean()),
        "mean_logp_true_true_concepts": float(lp_true.mean()),
    }
    point["delta_macro_f1"] = point["macro_f1_pred_concepts"] - point["macro_f1_true_concepts"]
    point["delta_macro_auroc"] = point["macro_auroc_pred_concepts"] - point["macro_auroc_true_concepts"]
    point["delta_mean_logp_true"] = point["mean_logp_true_pred_concepts"] - point["mean_logp_true_true_concepts"]

    compounds = sorted(pd.unique(comp))
    idx_by_comp = [np.where(comp == c)[0] for c in compounds]
    k = len(compounds)
    rng = np.random.default_rng(seed)
    df1 = np.empty(n_boot)
    dauc = np.empty(n_boot)
    dlp = np.empty(n_boot)
    for bi in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([idx_by_comp[p] for p in picks])
        yi = y12[idx]
        f1p = macro_f1_counts(yi, pred_pred[idx], 12, EVAL_LABELS)
        f1t = macro_f1_counts(yi, pred_true[idx], 12, EVAL_LABELS)
        df1[bi] = f1p - f1t
        dauc[bi] = _macro_auroc(yi, ppred[idx]) - _macro_auroc(yi, ptrue[idx])
        dlp[bi] = lp_pred[idx].mean() - lp_true[idx].mean()

    def _ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "model": model,
        "n_wells": int(len(y)),
        "n_compounds": int(k),
        "n_boot": int(n_boot),
        "boot_seed": int(seed),
        "point": {k2: (None if not np.isfinite(v) else float(v)) for k2, v in point.items()},
        "bootstrap_ci95": {
            "delta_macro_f1": _ci(df1),
            "delta_macro_auroc": _ci(dauc),
            "delta_mean_logp_true": _ci(dlp),
        },
        "p_boot_two_sided": {
            "delta_macro_f1": float(2 * min((df1 <= 0).mean(), (df1 >= 0).mean())),
            "delta_macro_auroc": float(2 * min((dauc <= 0).mean(), (dauc >= 0).mean())),
            "delta_mean_logp_true": float(2 * min((dlp <= 0).mean(), (dlp >= 0).mean())),
        },
        "note": "macro-AUROC bootstrap skips classes absent from a resample",
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=str(ROOT / "experiments/metrics/pgcbm/pgcbm_audit_summary.json"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    perf: dict = {}
    for name, d in VARIANT_DIRS.items():
        p = d / "PG-CBM_oof_probs.csv"
        if p.exists():
            perf[name] = _model_performance(pd.read_csv(p))
    ref_paths = {
        "vCBM_primary": RUNS / "primary" / "vCBM_oof_probs.csv",
        "mCBM_primary": RUNS / "primary" / "mCBM_oof_probs.csv",
        "CO-TRUE_primary": RUNS / "primary" / "CO-TRUE_oof_probs.csv",
        "vCBM_random": RUNS / "random" / "vCBM_oof_probs.csv",
        "vCBM_plate": RUNS / "plate" / "vCBM_oof_probs.csv",
    }
    for name, p in ref_paths.items():
        if p.exists():
            perf[name] = _model_performance(pd.read_csv(p))

    # M2 pre-registered primary accuracy non-inferiority + paired diagnostics.
    m2 = None
    paired_variants: dict = {}
    vcbm_p = RUNS / "primary" / "vCBM_oof_probs.csv"
    if vcbm_p.exists():
        vcbm_df = pd.read_csv(vcbm_p)
        for name in ["pgcbm_primary", "pgcbm_ablate_ld0", "pgcbm_ablate_sc0",
                     "pgcbm_ablate_hsic", "pgcbm_ablate_shuffle_sc"]:
            d = VARIANT_DIRS[name]
            p = d / "PG-CBM_oof_probs.csv"
            if not p.exists():
                continue
            res = _paired_bootstrap_primary(pd.read_csv(p), vcbm_df,
                                            n_boot=args.n_boot, seed=BOOT_SEED)
            res["variant"] = name
            res["description"] = ("M2 pre-registered Δ macro-F1 (PG-CBM − vCBM), 5-seed mean, "
                                  "paired compound-cluster bootstrap")
            paired_variants[name] = res
        if "pgcbm_primary" in paired_variants:
            m2 = dict(paired_variants["pgcbm_primary"])
            m2["margin"] = M2_MARGIN
            m2["ci_low"] = m2["delta_macro_f1_ci95"][0]
            m2["ci_high"] = m2["delta_macro_f1_ci95"][1]
            m2["non_inferior"] = bool(m2["ci_low"] >= M2_MARGIN)
            m2["decision_rule"] = "non-inferior iff 95% CI lower bound of Δ macro-F1 >= -0.03"

    # S1 Δ_leak (same head on predicted vs true concepts), primary seed-0 OOF.
    s1: dict = {}
    for m in ["vCBM", "mCBM", "PG-CBM"]:
        try:
            s1[m] = _s1_delta_leak(m, n_boot=args.n_boot, seed=BOOT_SEED)
        except FileNotFoundError:
            continue

    summary = {
        "protocol": "protocol v2.0 §4.2–4.3",
        "generated": date.today().isoformat(),
        "config": {
            "macro_f1_classes": 12,
            "bootstrap": {"n_boot": int(args.n_boot), "seed": int(BOOT_SEED)},
            "m2_margin": M2_MARGIN,
            "variant_dirs": {k: str(v) for k, v in VARIANT_DIRS.items()},
        },
        "model_performance": perf,
        "m2_non_inferiority": m2,
        "paired_deltas_vs_vCBM": paired_variants,
        "s1_delta_leak": s1,
    }
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {out}")
    for name, r in perf.items():
        print(f"perf {name}: macro-F1 {r['macro_f1_12_mean']:.4f} ± {r['macro_f1_12_sd']:.4f} "
              f"(n={r['n_seeds']} seeds), acc {r['accuracy_12_mean']:.4f}")
    if m2:
        print(f"M2 Δ macro-F1 (PG-CBM − vCBM): {m2['delta_macro_f1']:+.4f} "
              f"CI95 {m2['delta_macro_f1_ci95']} non_inferior={m2['non_inferior']} "
              f"(margin {M2_MARGIN})")
    for m, r in s1.items():
        print(f"S1 {m}: ΔF1 {r['point']['delta_macro_f1']:+.4f} CI {r['bootstrap_ci95']['delta_macro_f1']} | "
              f"ΔAUROC {r['point']['delta_macro_auroc']:+.4f} CI {r['bootstrap_ci95']['delta_macro_auroc']} | "
              f"Δlogp {r['point']['delta_mean_logp_true']:+.4f} CI {r['bootstrap_ci95']['delta_mean_logp_true']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
