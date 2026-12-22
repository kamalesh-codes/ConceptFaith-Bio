"""Loading of the 632-well primary analysis table.

The table matches the one used by the frozen pipeline in ``scripts/model_utils.py``:
516 CellProfiler mean-profile features + ``cell_density_feature`` (517 inputs),
14 concept features, 13 labels (12 MoA + DMSO) and the pre-registered fold
columns (``primary_fold``, ``random_fold``, ``plate_fold``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import Paths, as_dict
from ..constants import CLASSES12, CONCEPTS, DMSO, REDUCED8_CONCEPTS, class_index

META_COLUMNS = [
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

N_MEAN_FEATURES = 516


@dataclass
class ProfileTable:
    df: pd.DataFrame
    feature_cols: list[str]
    concept_cols: list[str]
    classes: list[str]
    y: np.ndarray
    is_dmso: np.ndarray
    dmso_index: int | None
    meta: dict

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_concepts(self) -> int:
        return len(self.concept_cols)

    def features(self) -> np.ndarray:
        return np.asarray(self.df[self.feature_cols].to_numpy(dtype=np.float64))

    def concepts(self) -> np.ndarray:
        return np.asarray(self.df[self.concept_cols].to_numpy(dtype=np.float64))


def _resolve_data_path(value: Any, default: Path) -> Path:
    if value in (None, ""):
        return default
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (default.parent / p).resolve()


def concept_selection(data_cfg: dict, bank_path: Path | None = None) -> list[str]:
    """Return the ordered concept list after subset/drop overrides."""
    concepts = list(CONCEPTS)
    subset = data_cfg.get("concept_subset")
    if subset in (None, "", "full"):
        concepts = list(CONCEPTS)
    elif subset == "reduced8":
        concepts = list(REDUCED8_CONCEPTS)
    elif isinstance(subset, (list, tuple)):
        concepts = [str(c) for c in subset]
    else:
        raise ValueError(f"unknown concept_subset: {subset!r}")

    drop = data_cfg.get("drop_concepts") or []
    if isinstance(drop, str):
        drop = [drop]
    concepts = [c for c in concepts if c not in set(drop)]
    if not concepts:
        raise ValueError("concept selection is empty")
    missing = [c for c in concepts if c not in CONCEPTS]
    if missing:
        raise ValueError(f"unknown concepts requested: {missing}")
    return concepts


def load_profile_table(paths: Paths, data_cfg: Any) -> ProfileTable:
    cfg = as_dict(data_cfg)
    if cfg.get("kind", "profile") != "profile":
        raise ValueError(f"load_profile_table expects data.kind=profile, got {cfg.get('kind')!r}")

    mean_path = _resolve_data_path(cfg.get("mean_csv"), paths.data_root / "bbbc021_per_well_mean.csv.gz")
    meta_path = _resolve_data_path(
        cfg.get("metadata_csv"), paths.experiments_dir / "splits" / "wells_632_metadata.csv"
    )
    feat_path = _resolve_data_path(cfg.get("concept_features_csv"), paths.experiments_dir / "concept-features.csv")

    for p, name in ((mean_path, "mean profile CSV"), (meta_path, "well metadata CSV"), (feat_path, "concept features CSV")):
        if not p.exists():
            raise FileNotFoundError(f"{name} not found: {p}")

    mean = pd.read_csv(mean_path)
    meta = pd.read_csv(meta_path)
    feat = pd.read_csv(feat_path)

    mean = mean.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    meta = meta.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    feat = feat.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})

    feature_cols = [c for c in mean.columns if c not in ("plate", "well")]
    if len(feature_cols) != N_MEAN_FEATURES:
        raise ValueError(f"expected {N_MEAN_FEATURES} mean-profile features, found {len(feature_cols)}")

    keep_meta = [c for c in META_COLUMNS if c in meta.columns]
    df = mean.merge(meta[keep_meta], on=["plate", "well"], how="left", validate="1:1")
    if len(df) != 632:
        raise ValueError(f"expected 632 wells, found {len(df)}")

    concepts = concept_selection(cfg)
    df = df.merge(feat[["plate", "well"] + list(CONCEPTS)], on=["plate", "well"], how="left", validate="1:1")
    if df[concepts].isna().any().any():
        raise ValueError("concept features contain missing values after merge")

    df = df.copy()
    add_density = bool(cfg.get("add_cell_density", True))
    if add_density:
        if "Count_Cells_mean_per_field" not in df.columns:
            raise ValueError("add_cell_density=true but Count_Cells_mean_per_field is missing")
        df["cell_density_feature"] = df["Count_Cells_mean_per_field"].astype(float)
        feature_cols = feature_cols + ["cell_density_feature"]

    include_dmso = bool(cfg.get("include_dmso", True))
    if include_dmso:
        classes = list(CLASSES12) + [DMSO]
        dmso_index: int | None = len(classes) - 1
    else:
        df = df[~df["is_dmso"].astype(bool)].reset_index(drop=True)
        classes = list(CLASSES12)
        dmso_index = None

    df = df.reset_index(drop=True)
    unknown = sorted(set(df["label"].unique()) - set(classes))
    if unknown:
        raise ValueError(f"labels not in class list: {unknown}")

    y = np.asarray([class_index(classes)[lab] for lab in df["label"]], dtype=np.int64)
    is_dmso = df["is_dmso"].astype(bool).to_numpy()

    # Fold columns are stored as floats because DMSO uses -1; normalise to int.
    for col in ("primary_fold", "random_fold", "plate_fold"):
        if col in df.columns:
            df[col] = df[col].astype(int)

    meta_info = {
        "n_wells": int(len(df)),
        "n_treated": int((~is_dmso).sum()),
        "n_dmso": int(is_dmso.sum()),
        "n_features": len(feature_cols),
        "n_concepts": len(concepts),
        "classes": classes,
        "dmso_index": dmso_index,
        "concept_cols": concepts,
        "mean_csv": str(mean_path),
        "metadata_csv": str(meta_path),
        "concept_features_csv": str(feat_path),
    }
    return ProfileTable(
        df=df,
        feature_cols=feature_cols,
        concept_cols=concepts,
        classes=classes,
        y=y,
        is_dmso=is_dmso,
        dmso_index=dmso_index,
        meta=meta_info,
    )
