"""OOF CSV / head-weight schemas compatible with the frozen pipeline.

Column names and ordering match ``experiments/runs/<mode>/<model>_*.csv`` and
``*_head_weights.json`` so ``scripts/evaluate_profile_models.py``,
``scripts/compute_faithfulness_metrics.py`` and the new
``conceptfaith.cli.eval_profile`` can all read the outputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROB_BASE = [
    "plate",
    "well",
    "compound",
    "concentration",
    "treatment_id",
    "moa",
    "fold",
    "seed",
    "y_true_idx",
    "y_true_label",
    "pred_idx_13",
    "pred_label_13",
    "pred_label_12",
]

CONCEPT_BASE = [
    "plate",
    "well",
    "compound",
    "concentration",
    "treatment_id",
    "moa",
    "fold",
    "seed",
    "y_true_idx",
]

VBM_CONCEPT_FIELDS = [
    "c_hat",
    "z_hat",
    "z_true",
    "train_mean_c_hat",
    "train_sd_c_hat",
    "train_q10_z_hat",
    "train_q90_z_hat",
]
CO_TRUE_CONCEPT_FIELDS = [
    "z_true",
    "train_mean_z_true",
    "train_sd_z_true",
    "train_q10_z_true",
    "train_q90_z_true",
]


def prob_columns(classes: list[str]) -> list[str]:
    return PROB_BASE + [f"p_{c}" for c in classes]


def concept_columns(concepts: list[str], mode: str) -> list[str]:
    if mode == "co_true":
        fields = CO_TRUE_CONCEPT_FIELDS
    elif mode in ("cbm", "ibcbm"):
        fields = VBM_CONCEPT_FIELDS
    else:
        raise ValueError(f"unknown concept schema mode: {mode!r}")
    cols = CONCEPT_BASE + [f"{f}_{c}" for c in concepts for f in fields]
    return cols


def _ordered_frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"rows missing required columns: {missing[:5]}")
    return df[columns]


def write_oof_probs(rows: list[dict], classes: list[str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = _ordered_frame(rows, prob_columns(classes))
    df.to_csv(path, index=False)
    return path


def write_oof_concepts(rows: list[dict], concepts: list[str], mode: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = _ordered_frame(rows, concept_columns(concepts, mode))
    df.to_csv(path, index=False)
    return path


def write_head_weights(heads: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(heads, indent=2, default=str))
    return path


def read_oof_probs(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def classes_from_oof(df: pd.DataFrame) -> list[str]:
    return [c[2:] for c in df.columns if c.startswith("p_")]


def make_prob_row(
    meta: dict,
    fold: int,
    seed: int,
    y_true_idx: int,
    classes: list[str],
    probs: np.ndarray,
    dmso_index: int | None,
) -> dict:
    probs = np.asarray(probs, dtype=float)
    pred13 = int(np.argmax(probs))
    p12 = probs.copy()
    if dmso_index is not None:
        p12[dmso_index] = -np.inf
    pred12 = int(np.argmax(p12))
    row = {
        "plate": meta["plate"],
        "well": meta["well"],
        "compound": meta["compound"],
        "concentration": meta["concentration"],
        "treatment_id": meta["treatment_id"],
        "moa": meta["moa"],
        "fold": int(fold),
        "seed": int(seed),
        "y_true_idx": int(y_true_idx),
        "y_true_label": classes[int(y_true_idx)],
        "pred_idx_13": pred13,
        "pred_label_13": classes[pred13],
        "pred_label_12": classes[pred12],
    }
    for j, cname in enumerate(classes):
        row[f"p_{cname}"] = float(probs[j])
    return row
