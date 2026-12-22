#!/usr/bin/env python3
"""Build the Day-1 data artifacts for ConceptFaith-Bio:
  - experiments/splits/wells_632_metadata.csv
  - experiments/splits/primary_compound_folds.csv
  - experiments/splits/heldout_moa_folds.csv
  - experiments/splits/plate_folds.csv
  - experiments/splits/nanda_fields_mapped.csv
  - experiments/splits/nanda_wells_summary.csv
  - experiments/splits/split_manifest.json

All splits are deterministic (seed = 20261221). No model training or
performance evaluation is done here.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/downloads/data"
OUT = ROOT / "experiments/splits"
SEED = 20261221
PRIMARY_K = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def greedy_balanced_folds(items, n_folds: int, rng, weight=None, distinct_by=None):
    """Assign items to n_folds balanced by count and optional weight.

    If distinct_by is a key function, items with the same key are forced into
    distinct folds (used to spread compounds of the same MoA across folds).
    Returns dict item -> fold.
    """
    counts = defaultdict(int)
    weights = defaultdict(int)
    assign = {}
    if distinct_by is not None:
        groups = defaultdict(list)
        for item in items:
            groups[distinct_by(item)].append(item)
        # Larger groups first, deterministic tie-break
        order = sorted(groups, key=lambda g: (-len(groups[g]), str(g)))
        for g in order:
            members = list(groups[g])
            members = [members[i] for i in rng.permutation(len(members))]
            used = set()
            for m in members:
                cand = [f for f in range(n_folds) if f not in used]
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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    img = pd.read_csv(DATA / "BBBC021_v1_image.csv")
    moa = pd.read_csv(DATA / "BBBC021_v1_moa.csv")
    mean = pd.read_csv(DATA / "bbbc021_per_well_mean.csv.gz")
    counts = pd.read_csv(DATA / "gallery_well_counts.csv")
    nanda = pd.read_csv(DATA / "nanda/main_split_indices.csv")

    img["compound_n"] = img.Image_Metadata_Compound.astype(str).str.strip().str.lower()
    img["conc_n"] = pd.to_numeric(img.Image_Metadata_Concentration, errors="coerce").round(6)
    moa["compound_n"] = moa.compound.astype(str).str.strip().str.lower()
    moa["conc_n"] = pd.to_numeric(moa.concentration, errors="coerce").round(6)

    # Well-level metadata from image.csv (one compound/conc per well)
    wells_all = (
        img.groupby(["Image_Metadata_Plate_DAPI", "Image_Metadata_Well_DAPI"])
        .agg(
            compound=("Image_Metadata_Compound", "first"),
            concentration=("Image_Metadata_Concentration", "first"),
            compound_n=("compound_n", "first"),
            conc_n=("conc_n", "first"),
            n_fields_image_csv=("ImageNumber", "size"),
            n_compounds_in_well=("Image_Metadata_Compound", "nunique"),
            n_concs_in_well=("Image_Metadata_Concentration", "nunique"),
        )
        .reset_index()
        .rename(
            columns={
                "Image_Metadata_Plate_DAPI": "Image_Metadata_Plate",
                "Image_Metadata_Well_DAPI": "Image_Metadata_Well",
            }
        )
    )
    assert wells_all.n_compounds_in_well.max() == 1
    assert wells_all.n_concs_in_well.max() == 1

    # Mean-profile well table (632 rows)
    mw = mean[["Image_Metadata_Plate", "Image_Metadata_Well"]].copy()
    mw["in_mean_profile"] = True
    df = mw.merge(
        wells_all.drop(columns=["n_compounds_in_well", "n_concs_in_well"]),
        on=["Image_Metadata_Plate", "Image_Metadata_Well"],
        how="left",
        validate="1:1",
    )
    df = df.merge(
        moa[["compound_n", "conc_n", "moa"]],
        on=["compound_n", "conc_n"],
        how="left",
        validate="many_to_one",
    )
    assert len(df) == 632
    assert df.Image_Metadata_Plate.notna().all()
    assert df.moa.notna().all(), "every mean-profile well should map to MoA or DMSO"
    df["is_dmso"] = df.compound.str.strip().str.lower().eq("dmso")
    df["label"] = np.where(df.is_dmso, "DMSO", df.moa)
    df["treatment_id"] = df.compound.str.strip() + "@" + df.concentration.map(lambda x: f"{float(x):g}")

    # Attach Image.csv cell counts fetched from gallery
    cnt = counts[
        [
            "Image_Metadata_Plate",
            "Image_Metadata_Well",
            "n_fields_with_counts",
            "n_sites",
            "Count_Cells_sum",
            "Count_Cells_mean_per_field",
            "Count_Nuclei_sum",
            "Count_Nuclei_mean_per_field",
        ]
    ].copy()
    cnt = cnt.rename(columns={"n_sites": "gallery_n_sites"})
    df = df.merge(cnt, on=["Image_Metadata_Plate", "Image_Metadata_Well"], how="left", validate="1:1")
    assert df.Count_Cells_mean_per_field.notna().all(), "missing gallery counts"
    assert (df.n_fields_with_counts == 4).all()
    assert (df.n_fields_image_csv == 4).all()

    # ---------------- Primary: compound-grouped 4-fold CV ----------------
    # Only treated wells are split by compound; DMSO wells are in every training fold.
    cpd = (
        df[~df.is_dmso][["compound", "compound_n", "moa"]]
        .drop_duplicates("compound_n")
        .sort_values("compound_n")
        .reset_index(drop=True)
    )
    assert len(cpd) == 38
    cpd_wells = df[~df.is_dmso].groupby("compound_n").size().to_dict()
    rng = np.random.default_rng(SEED)
    cpd_fold = greedy_balanced_folds(
        list(cpd.compound_n),
        n_folds=PRIMARY_K,
        rng=rng,
        weight=lambda c: cpd_wells[c],
        distinct_by=lambda c: cpd.loc[cpd.compound_n == c, "moa"].iloc[0],
    )
    cpd_fold_n = {c: int(cpd_fold[c]) for c in cpd.compound_n}
    cpd["primary_fold"] = cpd.compound_n.map(cpd_fold_n)

    # Verify no compound appears in more than one fold; each fold has compounds
    assert cpd.primary_fold.nunique() == PRIMARY_K
    df["primary_fold"] = np.where(df.is_dmso, -1, df.compound_n.map(cpd_fold_n))
    assert df[~df.is_dmso].primary_fold.notna().all()
    assert df[df.is_dmso].primary_fold.eq(-1).all()

    # ---------------- Random well-level split control ----------------
    # Stratified by MoA but ignores compound grouping (deliberate data-leakage control).
    rng2 = np.random.default_rng(SEED + 1)
    random_fold = {}
    treated = df[~df.is_dmso].copy()
    counts_by_fold = defaultdict(int)
    # process classes in deterministic order, shuffle wells within each class
    for moa_name in sorted(treated.moa.unique()):
        w = treated[treated.moa == moa_name].index.to_numpy()
        w = w[rng2.permutation(len(w))]
        for idx in w:
            f = min(range(PRIMARY_K), key=lambda f: (counts_by_fold[f], f))
            random_fold[idx] = f
            counts_by_fold[f] += 1
    df["random_fold"] = -1
    for idx, f in random_fold.items():
        df.loc[idx, "random_fold"] = f
    assert (df.loc[~df.is_dmso, "random_fold"] >= 0).all()
    assert (df.loc[df.is_dmso, "random_fold"] == -1).all()

    # ---------------- Plate-grouped 4-fold robustness ----------------
    plates = sorted(df.Image_Metadata_Plate.unique())
    assert len(plates) == 55
    rng3 = np.random.default_rng(SEED + 2)
    plate_wells = df.groupby("Image_Metadata_Plate").size().to_dict()
    plate_fold = greedy_balanced_folds(plates, n_folds=PRIMARY_K, rng=rng3, weight=lambda p: plate_wells[p])
    df["plate_fold"] = df.Image_Metadata_Plate.map(plate_fold).astype(int)
    plate_df = pd.DataFrame(
        {"plate": plates, "plate_fold": [int(plate_fold[p]) for p in plates], "n_wells_in_mean": [plate_wells[p] for p in plates]}
    )

    # ---------------- Held-out-MoA folds ----------------
    moa_classes = sorted(df.loc[~df.is_dmso, "moa"].unique())
    assert len(moa_classes) == 12
    hmoa = (
        df[~df.is_dmso]
        .groupby("moa")
        .agg(n_compounds=("compound_n", "nunique"), n_wells=("moa", "size"), n_treatments=("treatment_id", "nunique"))
        .reindex(moa_classes)
        .reset_index()
    )
    hmoa["heldout_fold"] = range(len(hmoa))

    # ---------------- Nanda split mapped to BBBC021 metadata ----------------
    nanda = nanda.copy()
    nanda["bbbc_row_index"] = nanda.image_id.str.replace("image_", "", regex=False).astype(int)
    assert nanda.bbbc_row_index.between(0, len(img) - 1).all()
    nf = img.iloc[nanda.bbbc_row_index].reset_index(drop=True)
    nf["nanda_split"] = nanda.split.values
    nf = nf.rename(
        columns={
            "Image_Metadata_Plate_DAPI": "Image_Metadata_Plate",
            "Image_Metadata_Well_DAPI": "Image_Metadata_Well",
        }
    )
    nf = nf.merge(moa[["compound_n", "conc_n", "moa"]], on=["compound_n", "conc_n"], how="left", validate="many_to_one")
    nf["bbbc_row_index"] = nanda.bbbc_row_index.values
    nf["image_id"] = nanda.image_id.values
    wk = set(zip(mean.Image_Metadata_Plate, mean.Image_Metadata_Well))
    nf["compound"] = nf["Image_Metadata_Compound"]
    nf["concentration"] = nf["Image_Metadata_Concentration"]
    nf["in_mean_profile"] = [(p, w) in wk for p, w in zip(nf.Image_Metadata_Plate, nf.Image_Metadata_Well)]
    nanda_fields = nf[
        [
            "image_id",
            "bbbc_row_index",
            "nanda_split",
            "Image_Metadata_Plate",
            "Image_Metadata_Well",
            "compound",
            "concentration",
            "moa",
            "in_mean_profile",
        ]
    ].copy()
    nanda_fields = nanda_fields.rename(
        columns={
            "Image_Metadata_Plate": "plate",
            "Image_Metadata_Well": "well",
            "compound": "compound",
            "concentration": "concentration",
            "moa": "moa",
        }
    )

    nw = (
        nf.groupby(["Image_Metadata_Plate", "Image_Metadata_Well"], as_index=False)
        .agg(
            n_fields=("image_id", "size"),
            nanda_split_nunique=("nanda_split", "nunique"),
            nanda_split=("nanda_split", "first"),
            compound=("compound", "first"),
            concentration=("concentration", "first"),
            moa=("moa", "first"),
            in_mean_profile=("in_mean_profile", "first"),
        )
    )
    assert nw.n_fields.eq(4).all()
    assert nw.nanda_split_nunique.eq(1).all()
    nw = nw.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})

    # ---------------- Save ----------------
    well_cols = [
        "Image_Metadata_Plate",
        "Image_Metadata_Well",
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
    df[well_cols].to_csv(OUT / "wells_632_metadata.csv", index=False)
    cpd[["compound", "compound_n", "moa", "primary_fold"]].to_csv(OUT / "primary_compound_folds.csv", index=False)
    hmoa.to_csv(OUT / "heldout_moa_folds.csv", index=False)
    plate_df.to_csv(OUT / "plate_folds.csv", index=False)
    nanda_fields.to_csv(OUT / "nanda_fields_mapped.csv", index=False)
    nw.to_csv(OUT / "nanda_wells_summary.csv", index=False)

    # ---------------- Manifest / checks ----------------
    checks = {}
    checks["n_wells_mean_profile"] = int(len(df))
    checks["n_treated_wells"] = int((~df.is_dmso).sum())
    checks["n_dmso_wells"] = int(df.is_dmso.sum())
    checks["n_treatments_treated"] = int(df.loc[~df.is_dmso, "treatment_id"].nunique())
    checks["n_compounds_treated"] = int(df.loc[~df.is_dmso, "compound_n"].nunique())
    checks["n_moa_classes"] = int(df.loc[~df.is_dmso, "moa"].nunique())
    checks["wells_per_treatment_treated"] = df.loc[~df.is_dmso].groupby("treatment_id").size().value_counts().to_dict()
    checks["primary_folds"] = {}
    for f in range(PRIMARY_K):
        sub = df[(df.primary_fold == f) & (~df.is_dmso)]
        checks["primary_folds"][int(f)] = {
            "n_compounds": int(cpd[cpd.primary_fold == f].shape[0]),
            "n_wells": int(len(sub)),
            "n_classes": int(sub.moa.nunique()),
            "n_treatments": int(sub.treatment_id.nunique()),
            "compounds": sorted(cpd.loc[cpd.primary_fold == f, "compound"].tolist()),
            "classes": sorted(sub.moa.unique().tolist()),
        }
    checks["compound_overlap_primary_folds"] = 0
    checks["random_fold_wells"] = {int(f): int((df.random_fold == f).sum()) for f in range(PRIMARY_K)}
    checks["plate_fold_wells"] = {int(f): int((df.plate_fold == f).sum()) for f in range(PRIMARY_K)}
    checks["plate_counts_per_fold"] = {int(f): int((plate_df.plate_fold == f).sum()) for f in range(PRIMARY_K)}
    checks["nanda"] = {
        "n_fields": int(len(nanda_fields)),
        "n_wells": int(len(nw)),
        "n_compounds": int(nw.compound.nunique()),
        "n_plates": int(nw.plate.nunique()),
        "fields_by_split": nanda_fields.nanda_split.value_counts().to_dict(),
        "wells_by_split": nw.nanda_split.value_counts().to_dict(),
        "moa_by_split": pd.crosstab(nanda_fields.moa, nanda_fields.nanda_split).to_dict(),
        "n_fields_in_mean": int(nanda_fields.in_mean_profile.sum()),
        "n_wells_in_mean": int(nw.in_mean_profile.sum()),
        "fields_in_mean_by_split": nanda_fields[nanda_fields.in_mean_profile].nanda_split.value_counts().to_dict(),
        "wells_in_mean_by_split": nw[nw.in_mean_profile].nanda_split.value_counts().to_dict(),
        "compounds_by_split": {
            s: sorted(nw.loc[nw.nanda_split == s, "compound"].unique().tolist()) for s in ["train", "val", "test"]
        },
        "missing_wells": nw.loc[~nw.in_mean_profile, ["plate", "well", "compound", "concentration", "moa", "nanda_split"]].to_dict("records"),
    }
    checks["source_sha256"] = {
        str(p.relative_to(DATA)): sha256(p)
        for p in [
            DATA / "BBBC021_v1_image.csv",
            DATA / "BBBC021_v1_moa.csv",
            DATA / "bbbc021_per_well_mean.csv.gz",
            DATA / "gallery_well_counts.csv",
            DATA / "nanda/main_split_indices.csv",
        ]
    }
    manifest = {
        "date": "2026-12-21",
        "seed": SEED,
        "primary_fold_count": PRIMARY_K,
        "split_rule_primary": "compound-grouped folds stratified by MoA; DMSO wells are training-only (fold=-1), evaluation on treated wells",
        "split_rule_random": "random well-level folds stratified by MoA ignoring compound grouping; DMSO train-only; data-leakage control",
        "split_rule_plate": "plate-grouped folds (55 plates -> 4 folds); all wells assigned",
        "split_rule_heldout_moa": "12 folds, each holds out all compounds of one MoA class; DMSO train-only",
        "checks": checks,
    }
    with open(OUT / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(json.dumps(checks, indent=2, default=str)[:6000])
    print("\nwrote files to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
