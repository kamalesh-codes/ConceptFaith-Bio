"""Pre-registered primary H1 leakage metric Λ (protocol v1.1 / v2.0).

Λ = residual-probe leakage macro-AUROC (``notes/2026-12-24-h1-measurement-hardening.md`` §5.1):

1. OOF residuals ``r_i = z_hat_i - z_true_i`` on the 302 treated wells, taken directly from
   ``{model}_oof_concepts.csv`` (never re-standardize ``z_hat`` — that was the §1.4 units defect).
2. Probe ``r -> MoA``: multinomial logistic regression (C=1.0, 12 classes, no class weights),
   cross-fitted over the four compound-grouped primary folds (probe fitted on the other 3 folds'
   OOF residuals, applied to the held-out fold); pooled OOF probabilities.
3. Λ = macro one-vs-rest AUROC of those pooled probabilities (0.5 = no residual label information).

Matched null: permute the 302 MoA labels (class multiset fixed), re-run the whole probe CV;
the same permutation set is used for every model (paired null).  Decision rule: leakage present iff
Λ > q95 of the null (one-sided p_perm < 0.05); method reduces leakage iff paired ΔΛ < 0 with a 95%
compound-cluster bootstrap CI excluding 0; eliminates measurable leakage iff additionally
p_perm >= 0.05 (report the CI upper bound as the residual-leakage bound).

Secondary diagnostics here: probe macro-F1 and the quadratic residual label-structure test
S2: T = tr(B)/tr(W) and frac_between of residuals by MoA class with the same permutation null.
S1 (paired Δ_leak) remains in ``audit/h1.py``.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ..constants import DMSO

N_CLASSES = 12
PROBE_C = 1.0
PROBE_MAX_ITER = 2000


# --------------------------------------------------------------------------- #
# Probe (multinomial LR) + metrics
# --------------------------------------------------------------------------- #
def fit_probe(X: np.ndarray, y: np.ndarray, C: float = PROBE_C, max_iter: int = PROBE_MAX_ITER):
    clf = LogisticRegression(C=float(C), max_iter=int(max_iter), solver="lbfgs", random_state=0)
    clf.fit(X, y)
    return clf


def padded_proba(clf, X: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    out = np.zeros((len(X), n_classes), dtype=float)
    p = clf.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = p[:, j]
    return out


def macro_auroc(y: np.ndarray, proba: np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Rank-based macro one-vs-rest AUROC (classes present in ``y`` only)."""
    aucs = []
    y = np.asarray(y, dtype=int)
    for c in range(n_classes):
        pos = y == c
        npos = int(pos.sum())
        nneg = len(y) - npos
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(proba[:, c])
        aucs.append((r[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return float(np.mean(aucs)) if aucs else float("nan")


def macro_f1_proba(y: np.ndarray, proba: np.ndarray, n_classes: int = N_CLASSES) -> float:
    pred = np.argmax(proba, axis=1)
    return float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def probe_cv_oof(resid: np.ndarray, y: np.ndarray, fold: np.ndarray,
                 n_classes: int = N_CLASSES, C: float = PROBE_C) -> np.ndarray:
    """Cross-fitted probe: fit on other folds' residuals, predict the held-out fold."""
    proba = np.zeros((len(y), n_classes), dtype=float)
    for k in np.unique(fold):
        te = fold == k
        tr = ~te
        clf = fit_probe(resid[tr], y[tr], C=C)
        proba[te] = padded_proba(clf, resid[te], n_classes)
    return proba


def lambda_metrics(resid: np.ndarray, y: np.ndarray, fold: np.ndarray,
                   n_classes: int = N_CLASSES, C: float = PROBE_C) -> dict:
    proba = probe_cv_oof(resid, y, fold, n_classes=n_classes, C=C)
    return {
        "lambda_auroc": macro_auroc(y, proba, n_classes),
        "probe_macro_f1": macro_f1_proba(y, proba, n_classes),
        "probe_proba": proba,
    }


# --------------------------------------------------------------------------- #
# OOF residual extraction
# --------------------------------------------------------------------------- #
def oof_residual_frame(oof_concepts: pd.DataFrame, concepts: Sequence[str], seed: int = 0,
                       dmso: str = DMSO) -> dict:
    """Extract residuals ``z_hat - z_true``, labels and groups for one seed.

    Rows are the treated wells in file order; ``y`` is ``y_true_idx`` in 0..11 MoA order.
    """
    df = oof_concepts
    if "seed" in df.columns:
        df = df[df["seed"] == seed]
    if "moa" in df.columns:
        df = df[df["moa"].astype(str) != dmso]
    df = df.reset_index(drop=True)
    resid = np.column_stack([
        df[f"z_hat_{c}"].to_numpy(dtype=float) - df[f"z_true_{c}"].to_numpy(dtype=float)
        for c in concepts
    ])
    y = df["y_true_idx"].to_numpy(dtype=int)
    fold = df["fold"].to_numpy(dtype=int)
    out = {"resid": resid, "y": y, "fold": fold, "n": int(len(df))}
    if "plate" in df.columns:
        out["plate"] = df["plate"].astype(str).to_numpy()
    if "well" in df.columns:
        out["well"] = df["well"].astype(str).to_numpy()
    if "compound" in df.columns:
        out["compound"] = df["compound"].astype(str).to_numpy()
    if "concentration" in df.columns:
        out["concentration"] = df["concentration"].to_numpy(dtype=float)
    if "moa" in df.columns:
        out["moa"] = df["moa"].astype(str).to_numpy()
    return out


def sort_frame_by_well(fr: dict) -> dict:
    """Canonical row order (plate, well) so the shared permutation set aligns across models."""
    key = np.array([f"{p}|{w}" for p, w in zip(fr["plate"], fr["well"])])
    order = np.argsort(key, kind="stable")
    out = {}
    for k, v in fr.items():
        if isinstance(v, np.ndarray) and len(v) == fr["n"]:
            out[k] = v[order]
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Shared permutation and cluster-bootstrap draws
# --------------------------------------------------------------------------- #
def draw_permutations(n: int, n_perm: int, seed: int = 20261221) -> np.ndarray:
    """Fixed set of label permutations (same set for every model: paired null)."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(n_perm)]).astype(np.int32)


def draw_cluster_bootstrap(n_clusters: int, n_boot: int, seed: int = 20261225) -> np.ndarray:
    """Fixed compound-cluster bootstrap draws (same resamples for paired comparisons)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_boot, n_clusters)).astype(np.int32)


def cluster_index_lists(compound: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    comp = np.asarray(compound).astype(str)
    uc = np.array(sorted(set(comp)))
    return uc, [np.where(comp == c)[0] for c in uc]


def _resample_rows(choice: np.ndarray, idx_by: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([idx_by[int(i)] for i in choice])


# --------------------------------------------------------------------------- #
# Label-permutation null
# --------------------------------------------------------------------------- #
def permutation_null(resid: np.ndarray, y: np.ndarray, fold: np.ndarray,
                     perms: np.ndarray, n_classes: int = N_CLASSES,
                     C: float = PROBE_C, n_jobs: int = 1) -> dict:
    """Re-run the whole probe CV on each permuted label vector ``y[perm]``."""

    def one(perm: np.ndarray) -> tuple[float, float]:
        yp = y[perm]
        proba = probe_cv_oof(resid, yp, fold, n_classes=n_classes, C=C)
        return macro_f1_proba(yp, proba, n_classes), macro_auroc(yp, proba, n_classes)

    if n_jobs == 1:
        vals = [one(p) for p in perms]
    else:
        vals = Parallel(n_jobs=n_jobs)(delayed(one)(p) for p in perms)
    null_f1 = np.array([v[0] for v in vals], dtype=float)
    null_auc = np.array([v[1] for v in vals], dtype=float)
    return {
        "null_macro_f1": null_f1,
        "null_macro_auroc": null_auc,
        "null_macro_f1_mean": float(np.nanmean(null_f1)),
        "null_macro_f1_sd": float(np.nanstd(null_f1)),
        "null_macro_auroc_mean": float(np.nanmean(null_auc)),
        "null_macro_auroc_sd": float(np.nanstd(null_auc)),
        "null_macro_auroc_q95": float(np.nanquantile(null_auc, 0.95)),
        "null_macro_f1_q95": float(np.nanquantile(null_f1, 0.95)),
        "n_perm": int(len(perms)),
    }


def p_perm_upper(observed: float, null: Sequence[float]) -> float:
    """One-sided permutation p-value with the +1 correction."""
    a = np.asarray(null, dtype=float)
    return float((1 + np.sum(a >= observed)) / (1 + len(a)))


# --------------------------------------------------------------------------- #
# Compound-cluster bootstrap for Λ (single model or paired comparison)
# --------------------------------------------------------------------------- #
def bootstrap_lambda_series(resid_list: Iterable[np.ndarray], y: np.ndarray, fold: np.ndarray,
                            compound: np.ndarray, choices: np.ndarray,
                            n_classes: int = N_CLASSES, C: float = PROBE_C,
                            n_jobs: int = 1) -> np.ndarray:
    """Bootstrap distribution of seed-averaged Λ for one model (list of per-seed residuals)."""
    resid_list = list(resid_list)
    uc, idx_by = cluster_index_lists(compound)

    def one(choice: np.ndarray) -> float:
        idx = _resample_rows(choice, idx_by)
        vals = []
        for R in resid_list:
            proba = probe_cv_oof(R[idx], y[idx], fold[idx], n_classes=n_classes, C=C)
            vals.append(macro_auroc(y[idx], proba, n_classes))
        return float(np.nanmean(vals))

    if n_jobs == 1:
        return np.array([one(c) for c in choices], dtype=float)
    return np.asarray(Parallel(n_jobs=n_jobs)(delayed(one)(c) for c in choices), dtype=float)


def point_lambda_seeds(resid_list: Iterable[np.ndarray], y: np.ndarray, fold: np.ndarray,
                       n_classes: int = N_CLASSES, C: float = PROBE_C) -> list[float]:
    return [lambda_metrics(R, y, fold, n_classes=n_classes, C=C)["lambda_auroc"] for R in resid_list]


def bootstrap_lambda_one_seed(resid: np.ndarray, y: np.ndarray, fold: np.ndarray,
                              compound: np.ndarray, choices: np.ndarray,
                              n_classes: int = N_CLASSES, C: float = PROBE_C) -> np.ndarray:
    """Per-resample Λ array for one seed (serial; ``choices`` from ``draw_cluster_bootstrap``).

    The same ``choices`` matrix is used for every model and seed, so arrays align by
    resample index and can be averaged over seeds and subtracted (paired ΔΛ).
    """
    return bootstrap_lambda_series([resid], y, fold, compound, choices,
                                   n_classes=n_classes, C=C, n_jobs=1)


def seed_average_boot(arrays: Iterable[np.ndarray]) -> np.ndarray:
    """Elementwise mean over seeds (bootstrap draws or permutation-null draws)."""
    arrs = [np.asarray(a, dtype=float) for a in arrays]
    if not arrs:
        raise ValueError("no arrays to average")
    return np.mean(np.stack(arrs, axis=0), axis=0)


def quantile_ci(values: Sequence[float], level: float = 0.95) -> list[float]:
    """Two-sided percentile CI (default 95%: 2.5th/97.5th percentiles)."""
    q = (1.0 - level) / 2.0
    v = np.asarray(values, dtype=float)
    return [float(np.nanquantile(v, q)), float(np.nanquantile(v, 1.0 - q))]


def paired_delta_ci(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> dict:
    """Paired bootstrap Δ = a − b on aligned resample indices."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have identical shape")
    d = a - b
    lo, hi = quantile_ci(d, level)
    return {
        "delta_boot_mean": float(np.nanmean(d)),
        "delta_boot_sd": float(np.nanstd(d)),
        "ci95": [lo, hi],
        "ci64": quantile_ci(d, 0.64),
        "n": int(len(d)),
    }


# --------------------------------------------------------------------------- #
# S2: quadratic residual label-structure test
# --------------------------------------------------------------------------- #
def label_structure_stats(R: np.ndarray, y: np.ndarray, n_classes: int = N_CLASSES) -> dict:
    """tr(B)/tr(W) and between/all variance ratio of residuals by MoA class."""
    R = np.asarray(R, dtype=float)
    y = np.asarray(y, dtype=int)
    gm = R.mean(axis=0)
    B = np.zeros((R.shape[1], R.shape[1]))
    W = np.zeros((R.shape[1], R.shape[1]))
    for c in range(n_classes):
        m = y == c
        if not m.any():
            continue
        mc = R[m].mean(axis=0)
        d = (mc - gm).reshape(-1, 1)
        B += m.sum() * (d @ d.T)
        D = R[m] - mc
        W += D.T @ D
    tb, tw = float(np.trace(B)), float(np.trace(W))
    return {
        "trB": tb,
        "trW": tw,
        "T_trB_trW": tb / max(tw, 1e-12),
        "frac_between": tb / max(tb + tw, 1e-12),
    }


def quadratic_null(resid: np.ndarray, y: np.ndarray, perms: np.ndarray,
                   n_classes: int = N_CLASSES, n_jobs: int = 1) -> dict:
    """Label-permutation null for T = tr(B)/tr(W) using the shared permutation set."""

    def one(perm: np.ndarray) -> float:
        return label_structure_stats(resid, y[perm], n_classes)["T_trB_trW"]

    if n_jobs == 1:
        null = np.array([one(p) for p in perms], dtype=float)
    else:
        null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(one)(p) for p in perms), dtype=float)
    obs = label_structure_stats(resid, y, n_classes)
    return {
        **obs,
        "null_T_mean": float(np.nanmean(null)),
        "null_T_sd": float(np.nanstd(null)),
        "null_T_q95": float(np.nanquantile(null, 0.95)),
        "p_perm_T": p_perm_upper(obs["T_trB_trW"], null),
        "n_perm": int(len(perms)),
    }
