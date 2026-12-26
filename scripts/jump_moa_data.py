#!/usr/bin/env python3
"""JUMP-MOA data, concept bank, LOCO split and probe folds (protocol v2.2, 2026-12-26).

Pure data functions for the pre-registered JUMP-MOA non-dose replication:

* ``build_condition(name)`` loads one instrument condition's per-well tables
  (``_normalized.csv.gz`` for the concept sources, ``_normalized_feature_select_batch.csv.gz``
  for the model inputs), restricts to the 43 MoA classes with **2 compounds** each
  (86 compounds, 344 treated wells) + the 24 DMSO wells (44th class, dmso_index = 43),
  computes the 17 pinned concepts (``experiments/jump_concept-features.csv``), the
  86-fold leave-one-compound-out assignment and the deterministic 4-fold compound-grouped
  probe-fold assignment.
* ``random_split_folds`` builds the descriptive well-level random 2-fold arm.

Nothing in this module is fitted; all rules are fixed in ``experiments/protocol.md``
§12 (protocol v2.2, pre-registered 2026-12-26).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CONCEPTFAITH_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "sources/downloads/data/jump_moa"
EXPERIMENTS = ROOT / "experiments"
DMSO = "DMSO"
EXTRA_FEATURE = "Metadata_Count_Cells"
N_PROBE_FOLDS = 4

CONDITIONS = {
    "primary": {
        "normalized": "Scope1_Yokogawa_Japan_20X_normalized.csv.gz",
        "feature_select": "Scope1_Yokogawa_Japan_20X_feature_select_batch.csv.gz",
        "label": "Scope1_Yokogawa_Japan_20X",
    },
    "sec_nikon": {
        "normalized": "secondary_Scope1_Nikon_20X_BR00117061a_normalized.csv.gz",
        "feature_select": "fs_BR00117061a_normalized_feature_select_batch.csv.gz",
        "label": "Scope1_Nikon_20X_BR00117061a",
    },
    "sec_pe": {
        "normalized": "secondary_Scope1_PE_Bin1_Confocal_3Plane_CP_Broad_Phenix_C_BIN1_P1_normalized.csv.gz",
        "feature_select": "fs_CP_Broad_Phenix_C_BIN1_P1_normalized_feature_select_batch.csv.gz",
        "label": "Scope1_PE_Bin1_Confocal_3Plane_CP_Broad_Phenix_C_BIN1_P1",
    },
    "sec_moldev": {
        "normalized": "secondary_Scope1_MolDev_20X_4site_Plate3_normalized.csv.gz",
        "feature_select": "fs_Plate3_PCO_6ch_4site_20XPA_Crestz_normalized_feature_select_batch.csv.gz",
        "label": "Scope1_MolDev_20X_4site_Plate3_PCO_6ch_4site_20XPA_Crestz",
    },
    "sec_us": {
        "normalized": "secondary_Scope1_Yokogawa_US_20X_5Ch_BRO0117033_20xb_normalized.csv.gz",
        "feature_select": "fs_BRO0117033_20xb_normalized_feature_select_batch.csv.gz",
        "label": "Scope1_Yokogawa_US_20X_5Ch_BRO0117033_20xb",
    },
}


# --------------------------------------------------------------------------- #
# Concept bank (pinned file, written before any fit)
# --------------------------------------------------------------------------- #
def load_concept_spec(path: Path | str | None = None) -> list[dict]:
    """Read ``experiments/jump_concept-features.csv`` (concept -> source columns)."""
    path = Path(path) if path is not None else (EXPERIMENTS / "jump_concept-features.csv")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    spec = []
    for r in rows:
        cols = [c.strip() for c in r["source_columns"].split(";") if c.strip()]
        if not cols or len(cols) > 2:
            raise ValueError(f"bad concept spec row: {r}")
        spec.append({"concept": r["concept"], "formula": r["formula"], "columns": cols})
    return spec


def concept_matrix(df_norm: pd.DataFrame, spec: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Compute the available concepts from the full ``_normalized`` table.

    A concept is dropped for this table if any of its source columns is absent
    (pre-registered rule for conditions lacking a channel: Nikon has no RNA, PE and
    MolDev have no AGP).
    """
    out: dict[str, np.ndarray] = {}
    kept: list[str] = []
    for item in spec:
        cols = item["columns"]
        if not all(c in df_norm.columns for c in cols):
            continue
        if len(cols) == 2:
            v = df_norm[cols[0]].astype(float).to_numpy() / df_norm[cols[1]].astype(float).to_numpy()
        else:
            v = df_norm[cols[0]].astype(float).to_numpy()
        if not np.isfinite(v).all():
            raise ValueError(f"non-finite concept values for {item['concept']}")
        out[item["concept"]] = v
        kept.append(item["concept"])
    if not kept:
        raise ValueError("no concepts available")
    return np.column_stack([out[c] for c in kept]), kept


# --------------------------------------------------------------------------- #
# Task selection and splits
# --------------------------------------------------------------------------- #
def select_task_frame(norm: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep the 86 compounds of the 43 two-compound MoA classes + the DMSO wells.

    DMSO wells are the rows with missing ``Metadata_moa`` (24 rows). Rows sorted by
    ``Metadata_Well``.
    """
    treated = norm["Metadata_moa"].notna().to_numpy()
    comp_per_class = (
        norm.loc[treated]
        .groupby("Metadata_moa")["Metadata_broad_sample"]
        .nunique()
    )
    classes = sorted(comp_per_class[comp_per_class == 2].index.tolist())
    keep = (~treated) | norm["Metadata_moa"].isin(classes).to_numpy()
    sub = norm.loc[keep].sort_values("Metadata_Well", kind="stable").reset_index(drop=True)
    return sub, classes


def loco_folds(table: pd.DataFrame) -> np.ndarray:
    """Leave-one-compound-out fold id per well (DMSO wells -> -1).

    Compounds ordered by (moa, compound); fold k = test fold of compound k
    (each compound = 4 wells).
    """
    is_dmso = table["is_dmso"].to_numpy(dtype=bool)
    treated = table.loc[~is_dmso]
    pairs = sorted(set(zip(treated["moa"].astype(str), treated["compound"].astype(str))))
    fold_of = {c: k for k, (_m, c) in enumerate(pairs)}
    fold = np.full(len(table), -1, dtype=int)
    for i, row in table.iterrows():
        if not row["is_dmso"]:
            fold[i] = fold_of[row["compound"]]
    return fold


def probe_folds(table: pd.DataFrame, n_folds: int = N_PROBE_FOLDS) -> np.ndarray:
    """Deterministic compound-grouped probe-fold assignment (pre-registered rule).

    Classes sorted by MoA name (i = 0..42); within class, compounds sorted by
    ``compound``: the first compound goes to probe fold ``i mod 4``, the second to
    ``(i + 2) mod 4``. DMSO wells -> -1.
    """
    is_dmso = table["is_dmso"].to_numpy(dtype=bool)
    pf = np.full(len(table), -1, dtype=int)
    treated = table.loc[~is_dmso]
    classes = sorted(treated["moa"].unique().tolist())
    for i, moa in enumerate(classes):
        comps = sorted(treated.loc[treated["moa"] == moa, "compound"].unique().tolist())
        if len(comps) != 2:
            raise ValueError(f"class {moa!r} has {len(comps)} compounds (expected 2)")
        for j, comp in enumerate(comps):
            m = (~is_dmso) & (table["compound"].to_numpy() == comp)
            pf[m] = (i + 2 * j) % n_folds
    return pf


def random_split_folds(n: int, n_folds: int = 2, seed: int = 20261221) -> np.ndarray:
    """Descriptive well-level random split (protocol v2.2): balanced random folds."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    fold = np.empty(n, dtype=int)
    fold[perm] = np.arange(n) % n_folds
    return fold


def make_inner_well_folds(n: int, n_folds: int = 3, seed: int = 0) -> np.ndarray:
    """Random well-level inner folds (descriptive random-split arm only)."""
    rng = np.random.default_rng(int(seed))
    fold = np.empty(n, dtype=int)
    fold[rng.permutation(n)] = np.arange(n) % n_folds
    return fold


# --------------------------------------------------------------------------- #
# Condition builder
# --------------------------------------------------------------------------- #
def build_condition(name: str, data_dir: Path | str | None = None,
                    spec: list[dict] | None = None) -> dict:
    """Load one condition and return the fully specified task table + arrays."""
    data_dir = Path(data_dir) if data_dir is not None else DATA
    if name not in CONDITIONS:
        raise ValueError(f"unknown condition: {name}")
    spec = spec if spec is not None else load_concept_spec()
    c = CONDITIONS[name]
    norm = pd.read_csv(data_dir / c["normalized"])
    fs = pd.read_csv(data_dir / c["feature_select"])

    sub, classes = select_task_frame(norm)
    is_dmso = sub["Metadata_moa"].isna().to_numpy()
    n_treated_classes = len(classes)

    # concept targets from the full normalized table (dropped when sources absent)
    concepts, concept_names = concept_matrix(sub, spec)

    # model inputs from the feature-selected table aligned by well
    fs = fs.set_index("Metadata_Well")
    missing = set(sub["Metadata_Well"]) - set(fs.index)
    if missing:
        raise ValueError(f"feature_select is missing task wells: {sorted(missing)[:5]}")
    feat_cols = [col for col in fs.columns
                 if (not col.startswith("Metadata_")) or col == EXTRA_FEATURE]
    # feature_select covers all 384 wells; align to the 368 task wells
    fs_al = fs.loc[sub["Metadata_Well"].tolist(), feat_cols]
    # drop all-NaN / constant columns (none expected; deterministic screen)
    keep_cols = [col for col in feat_cols
                 if fs_al[col].notna().all() and fs_al[col].nunique() > 1]
    dropped = [col for col in feat_cols if col not in set(keep_cols)]
    X = fs_al[keep_cols].to_numpy(dtype=np.float64)

    table = pd.DataFrame({
        "well": sub["Metadata_Well"].astype(str),
        "plate": sub["Metadata_Plate"].astype(str),
        "compound": np.where(is_dmso, DMSO, sub["Metadata_broad_sample"].astype(str)),
        "is_dmso": is_dmso,
    })
    table["compound_n"] = table["compound"]
    table["moa"] = np.where(is_dmso, DMSO, sub["Metadata_moa"].astype(str))
    table["label"] = table["moa"]
    classes_all = list(classes) + [DMSO]
    idx = {c_: i for i, c_ in enumerate(classes_all)}
    table["y_true_idx"] = [idx[v] for v in table["label"]]
    y = table["y_true_idx"].to_numpy(dtype=np.int64)
    dmso_index = n_treated_classes

    fold = loco_folds(table)
    table["fold"] = fold
    table["probe_fold"] = probe_folds(table)

    return {
        "name": name,
        "label": c["label"],
        "table": table,
        "X": X,
        "feature_cols": keep_cols,
        "dropped_feature_cols": dropped,
        "C": concepts,
        "concepts": concept_names,
        "y": y,
        "classes": classes_all,
        "n_treated_classes": n_treated_classes,
        "dmso_index": dmso_index,
        "n_classes": len(classes_all),
        "fold": fold,
        "probe_fold": table["probe_fold"].to_numpy(dtype=int),
        "n_compounds": int(table.loc[~is_dmso, "compound"].nunique()),
        "n_wells": int(len(table)),
        "n_treated_wells": int((~is_dmso).sum()),
        "n_dmso_wells": int(is_dmso.sum()),
    }
