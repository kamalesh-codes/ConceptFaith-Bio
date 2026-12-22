#!/usr/bin/env python3
"""Evaluate pooled OOF predictions for profile models (Days 4-6).

Reads experiments/runs/<mode>/<model>_oof_probs.csv written by run_profile_models.py.
Computes:
- pooled OOF macro-F1 (12 MoA classes), accuracy, balanced accuracy, per-class F1
- seed-level metrics for stochastic models (mean ± SD over seeds 0-4)
- compound-cluster bootstrap 95% CIs (10,000 resamples of treated compounds)
- confusion matrix (seed 0)
Outputs to experiments/metrics/<mode>/.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/iris/paper")
RUNS = ROOT / "experiments/runs"
METRICS = ROOT / "experiments/metrics"
DMSO = "DMSO"
N_BOOT = 10000
BOOT_SEED = 20261221


def get_classes_from_cols(cols):
    classes = [c[2:] for c in cols if c.startswith("p_")]
    return classes


def fast_metrics(y, p, n_classes, eval_labels):
    """macro-F1, accuracy, balanced accuracy computed from count matrix."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    eval_labels = list(eval_labels)
    n = len(y)
    cm = np.bincount(y * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    recalls = []
    for c in eval_labels:
        d = cm[c, :].sum()
        recalls.append(tp[c] / d if d > 0 else np.nan)
    macro_f1 = float(np.mean([f1[c] for c in eval_labels]))
    acc = float(tp[eval_labels].sum() / n) if n > 0 else np.nan
    bal_acc = float(np.nanmean(recalls))
    return macro_f1, acc, bal_acc


def cluster_bootstrap(df, y_col, pred_col, n_classes, eval_labels, seed=BOOT_SEED, n_boot=N_BOOT):
    compounds = sorted(df["compound"].unique())
    idx_by_comp = {c: np.where(df["compound"].to_numpy() == c)[0] for c in compounds}
    y = df[y_col].to_numpy(dtype=int)
    p = df[pred_col].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    stats = np.empty((n_boot, 3), dtype=float)
    k = len(compounds)
    for b in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([idx_by_comp[compounds[j]] for j in picks])
        stats[b] = fast_metrics(y[idx], p[idx], n_classes, eval_labels)
    out = {}
    for i, name in enumerate(["macro_f1", "accuracy", "balanced_accuracy"]):
        lo, hi = np.percentile(stats[:, i], [2.5, 97.5])
        out[name] = {"point": float(stats[:, i].mean()), "ci_low": float(lo), "ci_high": float(hi)}
    return out


def evaluate_model(df, model_name, classes13, mode):
    # classes13 order in CSV probability columns
    n13 = len(classes13)
    dmso_idx = classes13.index(DMSO)
    treated_labels12 = [c for c in classes13 if c != DMSO]
    labels12_idx = [classes13.index(c) for c in treated_labels12]
    # probability matrix from p_* columns
    proba = df[[f"p_{c}" for c in classes13]].to_numpy(dtype=float)
    df = df.copy()
    df["pred_idx_13"] = np.argmax(proba, axis=1)
    proba12 = proba.copy()
    proba12[:, dmso_idx] = -np.inf
    df["pred_idx_12"] = np.argmax(proba12, axis=1)
    y13 = df["y_true_idx"].to_numpy(dtype=int)

    seeds = sorted(df["seed"].unique().tolist())
    res = {
        "model": model_name,
        "mode": mode,
        "n_wells": int(len(df)),
        "n_compounds_treated": int(df.loc[df["moa"] != DMSO, "compound"].nunique()),
        "seeds": [int(s) for s in seeds],
        "classes13": classes13,
        "note": "macro_f1_12 over 12 MoA classes on non-DMSO wells (primary endpoint); macro_f1_13 and accuracy_13 on all test wells (plate-grouped mode); seed-level metrics computed per seed.",
    }

    # seed-level treated metrics
    seed_rows = []
    for s in seeds:
        sub = df[df["seed"] == s]
        treated = sub[sub["moa"] != DMSO]
        y12_idx = np.array([classes13.index(x) for x in treated["moa"]])
        p12 = treated["pred_idx_12"].to_numpy()
        mf1, acc, bacc = fast_metrics(y12_idx, p12, 13, labels12_idx)
        row = {"seed": int(s), "n_treated": int(len(treated)), "macro_f1_12": mf1, "accuracy_12": acc, "balanced_accuracy_12": bacc}
        if mode == "plate":
            mf1_13, acc_13, bacc_13 = fast_metrics(sub["y_true_idx"].to_numpy(), sub["pred_idx_13"].to_numpy(), 13, list(range(13)))
            row.update({"macro_f1_13": mf1_13, "accuracy_13": acc_13, "balanced_accuracy_13": bacc_13})
        seed_rows.append(row)
    seed_df = pd.DataFrame(seed_rows)
    res["seed_metrics"] = seed_df.to_dict(orient="records")
    if len(seed_df) > 1:
        res["seed_mean_sd"] = {
            k: {"mean": float(seed_df[k].mean()), "sd": float(seed_df[k].std(ddof=1))}
            for k in seed_df.columns if k != "seed"
        }

    # primary pooled OOF = seed 0
    sub0 = df[df["seed"] == 0].copy()
    treated0 = sub0[sub0["moa"] != DMSO].copy()
    y_true12_str = treated0["moa"].to_numpy()
    y12_idx = np.array([classes13.index(x) for x in y_true12_str])
    p12 = treated0["pred_idx_12"].to_numpy()
    mf1, acc, bacc = fast_metrics(y12_idx, p12, 13, labels12_idx)
    res["pooled_seed0_treated"] = {
        "n_wells": int(len(treated0)),
        "macro_f1_12": mf1,
        "accuracy_12": acc,
        "balanced_accuracy_12": bacc,
    }
    if mode == "plate":
        mf1_13, acc_13, bacc_13 = fast_metrics(sub0["y_true_idx"].to_numpy(), sub0["pred_idx_13"].to_numpy(), 13, list(range(13)))
        res["pooled_seed0_all13"] = {"n_wells": int(len(sub0)), "macro_f1_13": mf1_13, "accuracy_13": acc_13, "balanced_accuracy_13": bacc_13}
    else:
        # also overall accuracy including any DMSO test (none in primary/random)
        res["pooled_seed0_all13"] = {"n_wells": int(len(sub0)), "macro_f1_13": mf1, "accuracy_13": acc, "balanced_accuracy_13": bacc}

    # bootstrap CIs on treated wells (seed 0), using y_true string index lookup
    boot_df = treated0[["compound"]].copy()
    boot_df["y"] = y12_idx
    boot_df["p"] = p12
    res["bootstrap_seed0_treated"] = cluster_bootstrap(boot_df, "y", "p", 13, labels12_idx, seed=BOOT_SEED + 17, n_boot=N_BOOT)
    if mode == "plate":
        boot_all = sub0[["compound"]].copy()
        boot_all["y"] = sub0["y_true_idx"].to_numpy()
        boot_all["p"] = sub0["pred_idx_13"].to_numpy()
        # for 13-class bootstrap, compound=DMSO would be one cluster; resample compound including DMSO label as its own cluster
        res["bootstrap_seed0_all13"] = cluster_bootstrap(boot_all, "y", "p", 13, list(range(13)), seed=BOOT_SEED + 19, n_boot=N_BOOT)

    # per-class metrics (seed 0, treated)
    rows = []
    y_true = y_true12_str
    pred = np.array([classes13[i] for i in p12])
    for c in treated_labels12:
        tp = int(np.sum((y_true == c) & (pred == c)))
        fp = int(np.sum((y_true != c) & (pred == c)))
        fn = int(np.sum((y_true == c) & (pred != c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"class": c, "n": int(np.sum(y_true == c)), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1})
    res["per_class_seed0"] = rows

    # confusion matrix (rows true, cols pred; 12 treated classes + DMSO possible pred)
    cm = pd.crosstab(
        pd.Categorical(y_true, categories=treated_labels12),
        pd.Categorical(pred, categories=classes13),
        dropna=False,
    )
    res["confusion_seed0"] = {
        "rows": treated_labels12,
        "cols": classes13,
        "matrix": cm.to_numpy().tolist(),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="primary", choices=["primary", "random", "plate"])
    ap.add_argument("--models", default="BB-LR,BB-MLP,CO-TRUE,vCBM,mCBM")
    args = ap.parse_args()
    out_dir = METRICS / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = []
    for model in args.models.split(","):
        p = RUNS / args.mode / f"{model}_oof_probs.csv"
        if not p.exists():
            print(f"skip {model}: missing {p}")
            continue
        df = pd.read_csv(p)
        classes13 = get_classes_from_cols(df.columns)
        res = evaluate_model(df, model, classes13, args.mode)
        all_res.append(res)
        print(f"{model}: seed0 treated macro-F1={res['pooled_seed0_treated']['macro_f1_12']:.3f} "
              f"acc={res['pooled_seed0_treated']['accuracy_12']:.3f}; "
              f"CI macro-F1 [{res['bootstrap_seed0_treated']['macro_f1']['ci_low']:.3f}, {res['bootstrap_seed0_treated']['macro_f1']['ci_high']:.3f}]")
    with open(out_dir / "model_metrics.json", "w") as f:
        json.dump(all_res, f, indent=2, default=str)
    # summary CSV
    rows = []
    for r in all_res:
        row = {
            "mode": r["mode"],
            "model": r["model"],
            "n_wells_treated": r["pooled_seed0_treated"]["n_wells"],
            "macro_f1_12": r["pooled_seed0_treated"]["macro_f1_12"],
            "accuracy_12": r["pooled_seed0_treated"]["accuracy_12"],
            "balanced_accuracy_12": r["pooled_seed0_treated"]["balanced_accuracy_12"],
            "macro_f1_12_ci_low": r["bootstrap_seed0_treated"]["macro_f1"]["ci_low"],
            "macro_f1_12_ci_high": r["bootstrap_seed0_treated"]["macro_f1"]["ci_high"],
            "accuracy_12_ci_low": r["bootstrap_seed0_treated"]["accuracy"]["ci_low"],
            "accuracy_12_ci_high": r["bootstrap_seed0_treated"]["accuracy"]["ci_high"],
            "macro_f1_13_all": r["pooled_seed0_all13"]["macro_f1_13"],
            "accuracy_13_all": r["pooled_seed0_all13"]["accuracy_13"],
        }
        if "seed_mean_sd" in r:
            row["seed_macro_f1_12_mean"] = r["seed_mean_sd"]["macro_f1_12"]["mean"]
            row["seed_macro_f1_12_sd"] = r["seed_mean_sd"]["macro_f1_12"]["sd"]
            row["n_seeds"] = len(r["seeds"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "model_summary.csv", index=False)
    print(f"wrote {out_dir}/model_metrics.json and model_summary.csv")


if __name__ == "__main__":
    main()
