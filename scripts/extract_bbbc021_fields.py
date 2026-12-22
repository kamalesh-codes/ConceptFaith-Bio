#!/usr/bin/env python3
"""Extract BBBC021 TIFF triples for the 632 labelled wells from the 55 plate ZIPs.

Downloads are expected in --zips (see scripts/download_bbbc021_images.sh).
Only the 2,528 fields belonging to the 632 labelled wells (302 treated + 330 DMSO)
are extracted from the 55 BBBC021_v1_images_*.zip archives.

Outputs
-------
<out>/raw/...                extracted TIFFs (archive paths preserved)
<out>/fields_manifest.csv    one row per field with DAPI/Tubulin/Actin paths and labels

Example
-------
python scripts/extract_bbbc021_fields.py \
  --zips ~/bbbc021/zips --out ~/bbbc021/fields

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_CSV = ROOT / "sources/downloads/data/BBBC021_v1_image.csv"
DEFAULT_WELLS = ROOT / "experiments/splits/wells_632_metadata.csv"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zips", default=str(Path.home() / "bbbc021/zips"), help="directory with BBBC021_v1_images_*.zip")
    ap.add_argument("--out", default=str(Path.home() / "bbbc021/fields"), help="output directory")
    ap.add_argument("--image-csv", default=str(DEFAULT_IMAGE_CSV))
    ap.add_argument("--wells", default=str(DEFAULT_WELLS), help="wells_632_metadata.csv")
    args = ap.parse_args()

    zips_dir = Path(args.zips).expanduser()
    out = Path(args.out).expanduser()
    raw = out / "raw"
    zips = sorted(zips_dir.glob("*.zip"))
    if not zips:
        print(f"ERROR: no .zip files in {zips_dir}", file=sys.stderr)
        return 1

    img = pd.read_csv(args.image_csv)
    meta = pd.read_csv(args.wells)
    keys = set(zip(meta["Image_Metadata_Plate"], meta["Image_Metadata_Well"]))
    img["_key"] = list(zip(img["Image_Metadata_Plate_DAPI"], img["Image_Metadata_Well_DAPI"]))
    sub = img[img["_key"].isin(keys)].drop(columns=["_key"]).copy()
    print(f"wells requested: {len(keys)}; fields found in image CSV: {len(sub)} (expected {len(keys) * 4})")
    if len(sub) != len(keys) * 4:
        print("WARNING: field count differs from 4 per well", file=sys.stderr)

    file_cols = ["Image_FileName_DAPI", "Image_FileName_Tubulin", "Image_FileName_Actin"]
    wanted = set()
    for c in file_cols:
        wanted.update(Path(x).name for x in sub[c].astype(str))
    found: dict[str, str] = {}
    raw.mkdir(parents=True, exist_ok=True)
    for zp in zips:
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print(f"WARNING: bad zip {zp}", file=sys.stderr)
            continue
        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if base not in wanted:
                    continue
                dest = raw / info.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not (dest.exists() and dest.stat().st_size == info.file_size):
                    zf.extract(info, raw)
                found[base] = str((Path("raw") / info.filename).as_posix())
        print(f"scanned {zp.name}: matched {len(found)}/{len(wanted)} files so far")

    missing = sorted(wanted - set(found))
    if missing:
        print(f"WARNING: {len(missing)} wanted files not found in zips, e.g. {missing[:3]}", file=sys.stderr)

    meta2 = meta.rename(
        columns={
            "Image_Metadata_Plate": "Image_Metadata_Plate_DAPI",
            "Image_Metadata_Well": "Image_Metadata_Well_DAPI",
        }
    )
    keep = [
        "Image_Metadata_Plate_DAPI",
        "Image_Metadata_Well_DAPI",
        "compound",
        "compound_n",
        "concentration",
        "treatment_id",
        "moa",
        "label",
        "is_dmso",
        "primary_fold",
        "random_fold",
        "plate_fold",
    ]
    m = sub.merge(meta2[keep], on=["Image_Metadata_Plate_DAPI", "Image_Metadata_Well_DAPI"], how="left", validate="many_to_one")

    rows = []
    for _, r in m.iterrows():
        dapi = Path(str(r["Image_FileName_DAPI"])).name
        tub = Path(str(r["Image_FileName_Tubulin"])).name
        act = Path(str(r["Image_FileName_Actin"])).name
        match = re.search(r"_s(\d+)_", dapi) or re.search(r"_s(\d+)_", tub) or re.search(r"_s(\d+)_", act)
        site = int(match.group(1)) if match else -1
        rows.append(
            {
                "field_id": f"{r['Image_Metadata_Plate_DAPI']}__{r['Image_Metadata_Well_DAPI']}__s{site}",
                "plate": r["Image_Metadata_Plate_DAPI"],
                "well": r["Image_Metadata_Well_DAPI"],
                "site": site,
                "DAPI": found.get(dapi, ""),
                "Tubulin": found.get(tub, ""),
                "Actin": found.get(act, ""),
                "compound": r["compound"],
                "compound_n": r["compound_n"],
                "concentration": r["concentration"],
                "treatment_id": r["treatment_id"],
                "moa": r["moa"],
                "label": r["label"],
                "is_dmso": r["is_dmso"],
                "primary_fold": r["primary_fold"],
                "random_fold": r["random_fold"],
                "plate_fold": r["plate_fold"],
            }
        )
    man = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "fields_manifest.csv", index=False)
    print(f"manifest: {out / 'fields_manifest.csv'} ({len(man)} fields)")
    n_ok = int((man[["DAPI", "Tubulin", "Actin"]] != "").all(axis=1).sum())
    print(f"fields with all three channels extracted: {n_ok}/{len(man)}")
    return 0 if n_ok == len(man) else 1


if __name__ == "__main__":
    raise SystemExit(main())
