"""Logistic-regression helpers used by BB-LR, CO-TRUE, mCBM heads and inner CV."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..eval.metrics import macro_f1_from_probs
from ..data.preprocess import fit_standardizer

C_GRID = [0.01, 0.1, 1.0, 10.0]


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights normalised to mean 1 (protocol section 3)."""
    y = np.asarray(y, dtype=int)
    n = len(y)
    w = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        nc = int((y == c).sum())
        w[c] = n / (n_classes * max(nc, 1))
    return w


def lr_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    C: float,
    n_classes: int,
    seed: int = 0,
    class_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, LogisticRegression]:
    cw = None if class_weight is None else {i: float(class_weight[i]) for i in range(n_classes)}
    clf = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=5000,
        class_weight=cw,
        random_state=int(seed),
    )
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)
    full = np.zeros((len(X_te), n_classes), dtype=np.float64)
    classes = clf.classes_.astype(int)
    full[:, classes] = proba
    return full, clf


def coef_to_full(clf: LogisticRegression, n_classes: int, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    coef = np.zeros((n_classes, n_features), dtype=np.float64)
    intercept = np.zeros(n_classes, dtype=np.float64)
    classes = clf.classes_.astype(int)
    coef[classes, :] = clf.coef_
    intercept[classes] = clf.intercept_
    return coef, intercept


def select_C(
    X_raw: np.ndarray,
    y: np.ndarray,
    inner_fold: np.ndarray,
    n_classes: int,
    n_inner_folds: int = 3,
    C_grid: Sequence[float] = C_GRID,
    seed: int = 0,
    class_weight: np.ndarray | None = None,
    preprocess: dict | None = None,
    dmso_index: int | None = None,
) -> tuple[float, dict]:
    """Inner-CV selection of L2 strength using preprocessing fitted per inner train.

    The scoring rule is frozen to the one used by ``scripts/run_profile_models.py``:
    argmax over all 13 columns (DMSO predictions are *not* masked here, unlike the
    reported 12-class endpoint) and macro-F1 over the 12 MoA labels. This keeps
    the chosen C, and therefore the OOF predictions, identical to the frozen runs.
    """
    preprocess = preprocess or {}
    labels = list(range(n_classes - 1)) if dmso_index is not None else list(range(n_classes))
    results: dict[str, float] = {}
    best_C, best_score = None, -np.inf
    for C in C_grid:
        scores = []
        for k in range(n_inner_folds):
            val = inner_fold == k
            trn = ~val
            if not val.any() or not trn.any():
                continue
            pp = fit_standardizer(X_raw[trn], **preprocess)
            Xtr = pp.transform(X_raw[trn])
            Xval = pp.transform(X_raw[val])
            # Class weights are recomputed on each inner-training fold, matching
            # scripts/run_profile_models.py (the caller's array is only a flag).
            cw_inner = class_weights(y[trn], n_classes) if class_weight is not None else None
            proba, _ = lr_fit_predict(Xtr, y[trn], Xval, C, n_classes, seed=seed, class_weight=cw_inner)
            scores.append(macro_f1_from_probs(proba, y[val], dmso_index=None, eval_labels=labels))
        sc = float(np.mean(scores)) if scores else -1.0
        results[str(C)] = sc
        if sc > best_score:
            best_score = sc
            best_C = float(C)
    assert best_C is not None
    return best_C, results


def select_C_from_arrays(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    C_grid: Sequence[float] = C_GRID,
    seed: int = 0,
    class_weight: np.ndarray | None = None,
    dmso_index: int | None = None,
) -> tuple[float, float, dict]:
    """Select C on already-standardized train/validation arrays (mCBM head).

    Uses the same frozen scoring rule as :func:`select_C` (unmasked 13-way argmax,
    macro-F1 over the 12 MoA labels).
    """
    labels = list(range(n_classes - 1)) if dmso_index is not None else list(range(n_classes))
    best_C, best_score = None, -np.inf
    results: dict[str, float] = {}
    cw = class_weights(y_tr, n_classes) if class_weight is not None else None
    for C in C_grid:
        proba, _ = lr_fit_predict(X_tr, y_tr, X_val, C, n_classes, seed=seed, class_weight=cw)
        sc = macro_f1_from_probs(proba, y_val, dmso_index=None, eval_labels=labels)
        results[str(C)] = float(sc)
        if sc > best_score:
            best_score = float(sc)
            best_C = float(C)
    assert best_C is not None
    return best_C, float(best_score), results
