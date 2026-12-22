"""Outer and inner cross-validation splits.

All splits operate on wells. The four fields of a well always travel together;
no function in this module can split fields of one well across folds.

Outer split modes
-----------------
``primary``  compound-grouped 4-fold CV, DMSO train-only (frozen split column).
``random``   random well-level 4-fold control, DMSO train-only.
``plate``    plate-grouped 4-fold robustness split, all 13 classes.
``loco``     leave-one-compound-out over the 38 treated compounds.

Inner splits are compound-disjoint 3-fold CV inside each outer training set and
are used only for hyperparameter selection / early stopping.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..config import as_dict
from ..constants import DMSO

INNER_SEED_BASE = 20261221


@dataclass
class Fold:
    fold_id: int
    name: str
    train_mask: np.ndarray
    test_mask: np.ndarray
    train_compounds: list[str] = field(default_factory=list)
    test_compounds: list[str] = field(default_factory=list)
    #: Number of treated compounds present in *both* train and test of this fold.
    #: Always 0 for the compound-grouped primary split; >0 for the deliberate
    #: ``random`` / ``plate`` controls.
    n_shared_compounds: int = 0

    def to_dict(self) -> dict:
        return {
            "fold_id": int(self.fold_id),
            "name": self.name,
            "n_train": int(self.train_mask.sum()),
            "n_test": int(self.test_mask.sum()),
            "n_train_compounds": len(self.train_compounds),
            "n_test_compounds": len(self.test_compounds),
            "n_shared_compounds": int(self.n_shared_compounds),
            "test_compounds": list(self.test_compounds),
        }


def inner_seed(fold_id: int) -> int:
    """Seed convention used by the frozen pipeline (reproducible inner folds)."""
    return INNER_SEED_BASE + 100 * int(fold_id) + 7


def greedy_balanced_folds(
    items: list,
    n_folds: int,
    seed: int,
    weight: Callable | None = None,
    distinct_by: Callable | None = None,
) -> dict:
    """Assign items to balanced folds, optionally keeping groups distinct."""
    rng = np.random.default_rng(int(seed))
    counts: dict[int, int] = defaultdict(int)
    weights: dict[int, float] = defaultdict(int)
    assign: dict = {}
    if distinct_by is not None:
        groups: dict = defaultdict(list)
        for item in items:
            groups[distinct_by(item)].append(item)
        order = sorted(groups, key=lambda g: (-len(groups[g]), str(g)))
        for g in order:
            members = list(groups[g])
            members = [members[i] for i in rng.permutation(len(members))]
            used: set[int] = set()
            for m in members:
                cand = [f for f in range(n_folds) if f not in used]
                if not cand:
                    cand = list(range(n_folds))
                w = weight(m) if weight else 1
                f = min(cand, key=lambda f: (counts[f], weights[f], f))
                assign[m] = f
                used.add(f)
                counts[f] += 1
                weights[f] += w
    else:
        members = list(items)
        members = [members[i] for i in rng.permutation(len(members))]
        for m in members:
            w = weight(m) if weight else 1
            f = min(range(n_folds), key=lambda f: (counts[f], weights[f], f))
            assign[m] = f
            counts[f] += 1
            weights[f] += w
    return assign


def make_inner_compound_folds(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    n_folds: int = 3,
    seed: int = 0,
    compound_col: str = "compound_n",
    moa_col: str = "moa",
    is_dmso_col: str = "is_dmso",
) -> np.ndarray:
    """Inner fold id per row (0..n_folds-1) or -1 for DMSO / non-training rows."""
    train_mask = np.asarray(train_mask, dtype=bool)
    sub = df.loc[train_mask]
    treated = sub[~sub[is_dmso_col].astype(bool)]
    if treated.empty:
        return np.full(len(df), -1, dtype=int)

    comp_moa = treated.drop_duplicates(compound_col).set_index(compound_col)[moa_col].to_dict()
    comp_wells = treated.groupby(compound_col).size().to_dict()
    assign = greedy_balanced_folds(
        list(comp_moa.keys()),
        n_folds=n_folds,
        seed=seed,
        weight=lambda c: comp_wells[c],
        distinct_by=lambda c: comp_moa[c],
    )
    inner = np.full(len(df), -1, dtype=int)
    mapped = df[compound_col].map(assign)
    positions = np.where(train_mask)[0]
    values = mapped.iloc[positions].fillna(-1).astype(int).to_numpy()
    inner[positions] = values
    return inner


def _masked_fold(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"split column '{column}' missing from the well table")
    return df[column].astype(int).to_numpy()


def build_folds(df: pd.DataFrame, split_cfg: Any, is_dmso: np.ndarray) -> list[Fold]:
    cfg = as_dict(split_cfg)
    mode = str(cfg.get("name", "primary"))
    include_dmso_test = bool(cfg.get("include_dmso_in_test", False))
    n_folds = int(cfg.get("n_folds", 4))
    is_dmso = np.asarray(is_dmso, dtype=bool)
    compounds = df["compound"].astype(str).to_numpy()
    folds: list[Fold] = []

    if mode in ("primary", "random", "plate"):
        default_col = {"primary": "primary_fold", "random": "random_fold", "plate": "plate_fold"}[mode]
        column = cfg.get("fold_column") or default_col
        values = _masked_fold(df, column)
        for k in range(n_folds):
            if mode == "plate" or include_dmso_test:
                test = values == k
            else:
                test = (values == k) & (~is_dmso)
            train = ~test
            folds.append(
                Fold(
                    fold_id=k,
                    name=f"{mode}_fold{k}",
                    train_mask=train,
                    test_mask=test,
                    train_compounds=sorted(set(compounds[train])),
                    test_compounds=sorted(set(compounds[test])),
                )
            )
        if mode == "primary":
            # Primary endpoint must be compound-disjoint by construction.
            _validate_no_compound_overlap(folds, compounds, is_dmso)
        # ``random`` and ``plate`` are deliberate data-leakage / robustness controls:
        # treated compounds are shared between train and test by design (the frozen
        # pipeline and the paper's split caveat rely on that). Record the overlap
        # instead of rejecting it, so reporting can state it explicitly.
        for fold in folds:
            fold.n_shared_compounds = len(
                (set(compounds[fold.test_mask]) - {DMSO}) & (set(compounds[fold.train_mask]) - {DMSO})
            )
        return folds

    if mode == "loco":
        treated = df[~is_dmso]
        comp_moa = treated.drop_duplicates("compound").set_index("compound")["moa"].to_dict()
        held = sorted(comp_moa, key=lambda c: (str(comp_moa[c]), str(c)))
        for k, comp in enumerate(held):
            test = compounds == comp
            train = ~test
            folds.append(
                Fold(
                    fold_id=k,
                    name=f"loco_{comp}",
                    train_mask=train,
                    test_mask=test,
                    train_compounds=sorted(set(compounds[train])),
                    test_compounds=[comp],
                )
            )
        return folds

    raise ValueError(f"unknown split mode: {mode!r}")


def _validate_no_compound_overlap(folds: list[Fold], compounds: np.ndarray, is_dmso: np.ndarray) -> None:
    """Treated compounds must not appear in both sides of a fold."""
    for fold in folds:
        test = set(compounds[fold.test_mask]) - {DMSO}
        train = set(compounds[fold.train_mask]) - {DMSO}
        overlap = test & train
        if overlap:
            raise ValueError(f"fold {fold.name} leaks compounds across train/test: {sorted(overlap)[:5]}")
