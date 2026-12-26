#!/usr/bin/env python3
"""Aggregate frozen Zenodo field embeddings to our 632 BBBC021 wells (protocol v3.0).

For one backbone (or several), load ``<name>.npz`` + ``<name>_meta.csv`` from the
extracted Zenodo archive, aggregate the 4 field embeddings of every well of
``experiments/splits/wells_632_metadata.csv`` into an unweighted well mean, and check
the metadata mapping (plate, well, compound, concentration, MoA, DMSO flag) against
our frozen table.

Outputs (new, non-frozen):
  experiments/embeddings/<backbone>_well_means.npz   X (632, d) float32, keys, row order
  experiments/embeddings/embedding_data_checks.json  verification log

Usage:
  python scripts/prepare_embedding_well_means.py --backbone dinov2_b_perchannel_pct_t256
  python scripts/prepare_embedding_well_means.py --backbone all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZENODO = ROOT / "sources/downloads/data/zenodo_24653767"
OUT = ROOT / "experiments/embeddings"
WELLS = ROOT / "experiments/splits/wells_632_metadata.csv"

PRIMARY = "dinov2_b_perchannel_pct_t256"
SECONDARY = [
    "resnet50_in1k_rgb_pct_t256",
    "dinov2_b_rgb_pct_t256",
    "celldino_cp_native_pct_t128",
    "dinov3_b_perchannel_pct_t256",
]


def find_pair(name: str) -> tuple[Path, Path]:
    """Locate the frozen (not fine-tuned) npz + meta pair for ``name``."""
    hits = sorted(ZENODO.glob(f"embeddings/**/{name}.npz"))
    if not hits:
        raise FileNotFoundError(f"no npz for {name} under {ZENODO}")
    # frozen files live under kaggle_step1; fine-tuned variants under kaggle_step2/3
    frozen = [h for h in hits if "kaggle_step1" in str(h)]
    if len(frozen) == 1:
        npz = frozen[0]
    elif len(hits) == 1:
        npz = hits[0]
    else:
        raise RuntimeError(f"ambiguous npz for {name}: {hits}")
    meta = npz.with_name(npz.stem + "_meta.csv")
    if not meta.exists():
        raise FileNotFoundError(meta)
    return npz, meta


def build_one(name: str, wells: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    npz_path, meta_path = find_pair(name)
    z = np.load(npz_path, allow_pickle=True)
    emb = z["emb"].astype(np.float32)
    row = z["row"].astype(np.int64)
    n_tiles = z["n_tiles"].astype(np.int64)
    meta = pd.read_csv(meta_path)
    meta = meta.iloc[row].reset_index(drop=True)
    assert len(meta) == len(emb), (len(meta), len(emb))

    meta["key"] = meta["plate"].astype(str) + "|" + meta["well"].astype(str)
    ours = wells.copy()
    ours["key"] = ours["Image_Metadata_Plate"].astype(str) + "|" + ours["Image_Metadata_Well"].astype(str)

    checks: dict = {"backbone": name, "npz": str(npz_path.relative_to(ROOT)),
                    "meta": str(meta_path.relative_to(ROOT)),
                    "dim": int(emb.shape[1]), "n_fields": int(emb.shape[0])}
    mrow = manifest.loc[manifest["file"].str.endswith(f"/{npz_path.name}"), "md5"]
    checks["manifest_md5"] = mrow.iloc[0] if len(mrow) else None

    # --- mapping checks -----------------------------------------------------
    missing = sorted(set(ours["key"]) - set(meta["key"]))
    assert not missing, f"{name}: {len(missing)} of our wells missing in meta, e.g. {missing[:5]}"
    counts = meta["key"].value_counts()
    nf = ours["key"].map(counts).to_numpy()
    assert (nf == 4).all(), f"{name}: field counts per well != 4: {np.unique(nf, return_counts=True)}"

    # label agreement on every well
    g = meta.groupby("key")
    moa_u = g["moa"].agg(lambda s: s.dropna().unique().tolist())
    comp_v = g["compound"].first()
    conc_v = g["concentration"].agg(lambda s: sorted(set(s.tolist())))
    ctl_v = g["is_control"].first()
    j = ours.merge(pd.DataFrame({"key": moa_u.index,
                                 "meta_moa": [x[0] if len(x) == 1 else ("MIXED" if len(x) > 1 else None) for x in moa_u],
                                 "meta_compound": comp_v.to_numpy(),
                                 "meta_conc": conc_v.to_numpy(),
                                 "meta_is_control": ctl_v.to_numpy()}), on="key", how="left",
                   validate="1:1")
    moa_bad = int((j["meta_moa"].fillna("__NA__") != j["moa"].astype(str)).sum())
    compound_bad = int((j["meta_compound"].astype(str).str.lower() != j["compound"].astype(str).str.lower()).sum())
    conc_bad = int(sum(1 for a, b in zip(j["meta_conc"], j["concentration"])
                       if len(a) != 1 or abs(float(a[0]) - float(b)) > 1e-9))
    ctl_bad = int((j["meta_is_control"].astype(bool) != j["is_dmso"].astype(bool)).sum())
    checks.update({"moa_mismatches": moa_bad, "compound_mismatches": compound_bad,
                   "concentration_mismatches": conc_bad, "dmso_flag_mismatches": ctl_bad,
                   "treated_wells": int((~j["is_dmso"]).sum()), "dmso_wells": int(j["is_dmso"].sum()),
                   "fields_per_well_all_4": bool((nf == 4).all())})
    assert moa_bad == 0 and compound_bad == 0 and conc_bad == 0 and ctl_bad == 0, checks

    # --- well means in our row order ---------------------------------------
    order = [np.where(meta["key"].to_numpy() == k)[0] for k in ours["key"]]
    X = np.stack([emb[idx].mean(axis=0) for idx in order]).astype(np.float32)
    tiles = np.array([n_tiles[idx].sum() for idx in order], dtype=np.int64)
    checks.update({"X_shape": list(X.shape), "finite": bool(np.isfinite(X).all()),
                   "field_tiles_min": int(tiles.min()), "field_tiles_max": int(tiles.max()),
                   "emb_abs_max": float(np.abs(X).max())})
    assert np.isfinite(X).all(), f"{name}: non-finite embeddings"

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}_well_means.npz",
                        X=X, key=ours["key"].to_numpy().astype(str),
                        plate=ours["Image_Metadata_Plate"].to_numpy().astype(str),
                        well=ours["Image_Metadata_Well"].to_numpy().astype(str),
                        is_dmso=ours["is_dmso"].to_numpy().astype(bool),
                        n_tiles=tiles)
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=PRIMARY,
                    help=f"backbone name, comma list, or 'all' ({PRIMARY} + secondaries)")
    args = ap.parse_args()
    if args.backbone == "all":
        names = [PRIMARY] + SECONDARY
    else:
        names = [b.strip() for b in args.backbone.split(",") if b.strip()]

    wells = pd.read_csv(WELLS)
    manifest = pd.read_csv(ZENODO / "MANIFEST.csv")
    out_checks = {}
    chk_path = OUT / "embedding_data_checks.json"
    if chk_path.exists():
        out_checks = json.loads(chk_path.read_text())
    for name in names:
        c = build_one(name, wells, manifest)
        out_checks[name] = c
        print(f"[{name}] d={c['dim']} fields={c['n_fields']} treated={c['treated_wells']} "
              f"dmso={c['dmso_wells']} mismatches=0 tiles={c['field_tiles_min']}..{c['field_tiles_max']} "
              f"-> {OUT / (name + '_well_means.npz')}")
    chk_path.write_text(json.dumps(out_checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
