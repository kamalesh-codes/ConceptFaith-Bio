#!/usr/bin/env python3
"""Shared utilities for ConceptFaith-Bio profile models (Day 4-6)."""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CONCEPTFAITH_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "sources/downloads/data"
EXPERIMENTS = ROOT / "experiments"
RUNS = EXPERIMENTS / "runs"

CONCEPTS = [
    "nuclear_area",
    "nuclear_eccentricity",
    "chromatin_condensation",
    "nuclear_dapi_content",
    "nuclear_to_cell_area_ratio",
    "microtubule_intensity",
    "microtubule_texture_contrast",
    "actin_intensity",
    "actin_texture_contrast",
    "cortical_actin_index",
    "cell_area",
    "cell_eccentricity",
    "cell_density",
    "cell_cell_contact",
]
DMSO = "DMSO"


def load_table():
    """Load 632-well table: 516 mean features + cell_density + 14 concepts + metadata/folds."""
    mean = pd.read_csv(DATA / "bbbc021_per_well_mean.csv.gz")
    meta = pd.read_csv(EXPERIMENTS / "splits/wells_632_metadata.csv")
    feat = pd.read_csv(EXPERIMENTS / "concept-features.csv")
    # align keys
    mean = mean.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    meta = meta.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    feat = feat.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    # mean feature columns
    feature_cols = [c for c in mean.columns if c not in ("plate", "well")]
    assert len(feature_cols) == 516, len(feature_cols)
    # meta has labels and fold info; select needed columns
    meta_cols = [
        "plate",
        "well",
        "compound",
        "compound_n",
        "concentration",
        "treatment_id",
        "moa",
        "label",
        "is_dmso",
        "n_fields_image_csv",
        "n_fields_with_counts",
        "gallery_n_sites",
        "Count_Cells_sum",
        "Count_Cells_mean_per_field",
        "Count_Nuclei_sum",
        "Count_Nuclei_mean_per_field",
        "primary_fold",
        "random_fold",
        "plate_fold",
    ]
    df = mean.merge(meta[meta_cols], on=["plate", "well"], how="left", validate="1:1")
    df = df.merge(feat[["plate", "well"] + CONCEPTS], on=["plate", "well"], how="left", validate="1:1")
    assert len(df) == 632
    assert df[CONCEPTS].notna().all().all()
    assert df["primary_fold"].notna().all()
    # Add the 517th model input feature: cell_density (gallery Count_Cells per field)
    df["cell_density_feature"] = df["Count_Cells_mean_per_field"].astype(float)
    feature_cols_517 = feature_cols + ["cell_density_feature"]
    assert len(feature_cols_517) == 517
    return df, feature_cols_517, feature_cols


CLASSES13 = None


def get_classes(df):
    classes = sorted(df["label"].unique().tolist())
    # Ensure 13 classes: 12 MoA + DMSO
    assert len(classes) == 13, classes
    assert DMSO in classes
    classes12 = [c for c in classes if c != DMSO]
    assert len(classes12) == 12
    return classes, classes12


def encode_labels(labels, classes):
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx[c] for c in labels], dtype=np.int64)


def class_weights(y_int, n_classes):
    n = len(y_int)
    w = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        nc = (y_int == c).sum()
        w[c] = n / (n_classes * max(nc, 1))
    return w


def fit_preprocess(X, lo=1.0, hi=99.0):
    X = np.asarray(X, dtype=np.float64)
    lower = np.percentile(X, lo, axis=0)
    upper = np.percentile(X, hi, axis=0)
    Xw = np.clip(X, lower, upper)
    mu = Xw.mean(axis=0)
    sd = Xw.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    return {"lower": lower, "upper": upper, "mu": mu, "sd": sd}


def apply_preprocess(X, params):
    X = np.asarray(X, dtype=np.float64)
    Xw = np.clip(X, params["lower"], params["upper"])
    return (Xw - params["mu"]) / params["sd"]


def greedy_balanced_folds(items, n_folds, seed, weight=None, distinct_by=None):
    """Copy of split builder logic for inner compound-disjoint folds."""
    rng = np.random.default_rng(int(seed))
    counts = defaultdict(int)
    weights = defaultdict(int)
    assign = {}
    if distinct_by is not None:
        groups = defaultdict(list)
        for item in items:
            groups[distinct_by(item)].append(item)
        order = sorted(groups, key=lambda g: (-len(groups[g]), str(g)))
        for g in order:
            members = list(groups[g])
            members = [members[i] for i in rng.permutation(len(members))]
            used = set()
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


def make_inner_compound_folds(train_df, n_folds=3, seed=0):
    """Return train_df index -> inner fold (0..n_folds-1) for treated compounds; DMSO -> -1."""
    treated = train_df[~train_df["is_dmso"]]
    comp_moa = treated.drop_duplicates("compound_n").set_index("compound_n")["moa"].to_dict()
    comp_wells = treated.groupby("compound_n").size().to_dict()
    assign = greedy_balanced_folds(
        list(comp_moa.keys()),
        n_folds=n_folds,
        seed=seed,
        weight=lambda c: comp_wells[c],
        distinct_by=lambda c: comp_moa[c],
    )
    fold = train_df["compound_n"].map(assign).fillna(-1).astype(int).to_numpy()
    return fold


def set_torch_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1_13(y_true, y_pred, labels12):
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=labels12, average="macro", zero_division=0))


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
