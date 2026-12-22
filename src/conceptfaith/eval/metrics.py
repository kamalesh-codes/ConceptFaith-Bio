"""Classification metrics and pooled OOF evaluation.

Reproduces the definitions used by ``scripts/evaluate_profile_models.py``:
macro-F1 over the 12 MoA classes on treated wells (primary endpoint),
accuracy, balanced accuracy, seed-level mean/SD and compound-cluster bootstrap
95% intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..constants import DMSO


def fast_metrics(y: np.ndarray, p: np.ndarray, n_classes: int, eval_labels: list[int]) -> tuple[float, float, float]:
    """Return (macro_f1, accuracy, balanced_accuracy) from a confusion matrix."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    eval_labels = list(eval_labels)
    n = len(y)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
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
    acc = float(tp[eval_labels].sum() / n)
    bal_acc = float(np.nanmean(recalls))
    return macro_f1, acc, bal_acc


def macro_f1_from_probs(probs: np.ndarray, y: np.ndarray, dmso_index: int | None = None, eval_labels: list[int] | None = None) -> float:
    probs = np.asarray(probs, dtype=float)
    pred = np.argmax(probs, axis=1)
    if dmso_index is not None:
        p = probs.copy()
        p[:, dmso_index] = -np.inf
        pred = np.argmax(p, axis=1)
    labels = eval_labels if eval_labels is not None else list(range(probs.shape[1]))
    from sklearn.metrics import f1_score

    return float(f1_score(np.asarray(y), pred, labels=labels, average="macro", zero_division=0))


def cluster_bootstrap(
    df: pd.DataFrame,
    y_col: str,
    pred_col: str,
    n_classes: int,
    eval_labels: list[int],
    seed: int = 20261221,
    n_boot: int = 10000,
    cluster_col: str = "compound",
) -> dict:
    compounds = sorted(df[cluster_col].unique())
    idx_by_comp = {c: np.where(df[cluster_col].to_numpy() == c)[0] for c in compounds}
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


def _classes_from_columns(df: pd.DataFrame) -> list[str]:
    return [c[2:] for c in df.columns if c.startswith("p_")]


def evaluate_oof(df: pd.DataFrame, model_name: str, mode: str = "primary", n_boot: int = 10000,
                 boot_seed: int = 20261221, classes: list[str] | None = None) -> dict:
    classes = classes or _classes_from_columns(df)
    n13 = len(classes)
    dmso_index = classes.index(DMSO) if DMSO in classes else None
    treated_labels12 = [c for c in classes if c != DMSO]
    labels12_idx = [classes.index(c) for c in treated_labels12]

    proba = df[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
    df = df.copy()
    df["pred_idx_13"] = np.argmax(proba, axis=1)
    proba12 = proba.copy()
    if dmso_index is not None:
        proba12[:, dmso_index] = -np.inf
    df["pred_idx_12"] = np.argmax(proba12, axis=1)

    seeds = sorted(df["seed"].unique().tolist())
    res = {
        "model": model_name,
        "mode": mode,
        "n_wells": int(len(df)),
        "n_compounds_treated": int(df.loc[df["moa"] != DMSO, "compound"].nunique()),
        "seeds": [int(s) for s in seeds],
        "classes13": classes,
        "note": "macro_f1_12 over 12 MoA classes on non-DMSO wells (primary endpoint); "
        "macro_f1_13 and accuracy_13 on all test wells (plate-grouped mode).",
    }

    seed_rows = []
    for s in seeds:
        sub = df[df["seed"] == s]
        treated = sub[sub["moa"] != DMSO]
        y12_idx = np.array([classes.index(x) for x in treated["moa"]])
        p12 = treated["pred_idx_12"].to_numpy()
        mf1, acc, bacc = fast_metrics(y12_idx, p12, n13, labels12_idx)
        row = {"seed": int(s), "n_treated": int(len(treated)), "macro_f1_12": mf1, "accuracy_12": acc, "balanced_accuracy_12": bacc}
        if mode == "plate" or dmso_index is None:
            mf1_13, acc_13, bacc_13 = fast_metrics(sub["y_true_idx"].to_numpy(), sub["pred_idx_13"].to_numpy(), n13, list(range(n13)))
            row.update({"macro_f1_13": mf1_13, "accuracy_13": acc_13, "balanced_accuracy_13": bacc_13})
        seed_rows.append(row)
    seed_df = pd.DataFrame(seed_rows)
    res["seed_metrics"] = seed_df.to_dict(orient="records")
    if len(seed_df) > 1:
        res["seed_mean_sd"] = {
            k: {"mean": float(seed_df[k].mean()), "sd": float(seed_df[k].std(ddof=1))}
            for k in seed_df.columns
            if k != "seed"
        }

    sub0 = df[df["seed"] == 0].copy()
    treated0 = sub0[sub0["moa"] != DMSO].copy()
    y_true12_str = treated0["moa"].to_numpy()
    y12_idx = np.array([classes.index(x) for x in y_true12_str])
    p12 = treated0["pred_idx_12"].to_numpy()
    mf1, acc, bacc = fast_metrics(y12_idx, p12, n13, labels12_idx)
    res["pooled_seed0_treated"] = {"n_wells": int(len(treated0)), "macro_f1_12": mf1, "accuracy_12": acc, "balanced_accuracy_12": bacc}
    if mode == "plate" or dmso_index is None:
        mf1_13, acc_13, bacc_13 = fast_metrics(sub0["y_true_idx"].to_numpy(), sub0["pred_idx_13"].to_numpy(), n13, list(range(n13)))
        res["pooled_seed0_all13"] = {"n_wells": int(len(sub0)), "macro_f1_13": mf1_13, "accuracy_13": acc_13, "balanced_accuracy_13": bacc_13}
    else:
        res["pooled_seed0_all13"] = {"n_wells": int(len(sub0)), "macro_f1_13": mf1, "accuracy_13": acc, "balanced_accuracy_13": bacc}

    if len(treated0):
        boot_df = treated0[["compound"]].copy()
        boot_df["y"] = y12_idx
        boot_df["p"] = p12
        res["bootstrap_seed0_treated"] = cluster_bootstrap(
            boot_df, "y", "p", n13, labels12_idx, seed=boot_seed + 17, n_boot=n_boot
        )
    else:
        res["bootstrap_seed0_treated"] = {}

    if mode == "plate" and len(sub0):
        boot_all = sub0[["compound"]].copy()
        boot_all["y"] = sub0["y_true_idx"].to_numpy()
        boot_all["p"] = sub0["pred_idx_13"].to_numpy()
        res["bootstrap_seed0_all13"] = cluster_bootstrap(
            boot_all, "y", "p", n13, list(range(n13)), seed=boot_seed + 19, n_boot=n_boot
        )

    rows = []
    pred = np.array([classes[i] for i in p12])
    for c in treated_labels12:
        tp = int(np.sum((y_true12_str == c) & (pred == c)))
        fp = int(np.sum((y_true12_str != c) & (pred == c)))
        fn = int(np.sum((y_true12_str == c) & (pred != c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"class": c, "n": int(np.sum(y_true12_str == c)), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1})
    res["per_class_seed0"] = rows

    cm = pd.crosstab(
        pd.Categorical(y_true12_str, categories=treated_labels12),
        pd.Categorical(pred, categories=classes),
        dropna=False,
    )
    res["confusion_seed0"] = {"rows": treated_labels12, "cols": classes, "matrix": cm.to_numpy().tolist()}
    return res


def summary_rows(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "mode": r["mode"],
            "model": r["model"],
            "n_wells_treated": r["pooled_seed0_treated"]["n_wells"],
            "macro_f1_12": r["pooled_seed0_treated"]["macro_f1_12"],
            "accuracy_12": r["pooled_seed0_treated"]["accuracy_12"],
            "balanced_accuracy_12": r["pooled_seed0_treated"]["balanced_accuracy_12"],
            "macro_f1_12_ci_low": r["bootstrap_seed0_treated"].get("macro_f1", {}).get("ci_low", float("nan")),
            "macro_f1_12_ci_high": r["bootstrap_seed0_treated"].get("macro_f1", {}).get("ci_high", float("nan")),
            "accuracy_12_ci_low": r["bootstrap_seed0_treated"].get("accuracy", {}).get("ci_low", float("nan")),
            "accuracy_12_ci_high": r["bootstrap_seed0_treated"].get("accuracy", {}).get("ci_high", float("nan")),
            "macro_f1_13_all": r["pooled_seed0_all13"]["macro_f1_13"],
            "accuracy_13_all": r["pooled_seed0_all13"]["accuracy_13"],
        }
        if "seed_mean_sd" in r:
            row["seed_macro_f1_12_mean"] = r["seed_mean_sd"]["macro_f1_12"]["mean"]
            row["seed_macro_f1_12_sd"] = r["seed_mean_sd"]["macro_f1_12"]["sd"]
            row["n_seeds"] = len(r["seeds"])
        rows.append(row)
    return pd.DataFrame(rows)
