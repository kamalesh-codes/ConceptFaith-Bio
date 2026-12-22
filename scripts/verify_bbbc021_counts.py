#!/usr/bin/env python3
"""Re-verify BBBC021 metadata counts (evidence E1-E3). Stdlib only.

Usage: python3 scripts/verify_bbbc021_counts.py
Expects the CSVs in sources/downloads/data/.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "sources" / "downloads" / "data"


def main():
    img = list(csv.DictReader(open(DATA / "BBBC021_v1_image.csv")))
    moa = list(csv.DictReader(open(DATA / "BBBC021_v1_moa.csv")))
    print("image rows", len(img))
    print("unique compounds", len({r["Image_Metadata_Compound"] for r in img}))
    print("unique compound-concentration",
          len({(r["Image_Metadata_Compound"], r["Image_Metadata_Concentration"]) for r in img}))
    wells = {(r["Image_Metadata_Plate_DAPI"], r["Image_Metadata_Well_DAPI"]) for r in img}
    print("wells", len(wells))
    print("plates", len({r["Image_Metadata_Plate_DAPI"] for r in img}))
    print("image paths", len({r["Image_PathName_DAPI"] for r in img}))
    print("DMSO fields", sum(1 for r in img if r["Image_Metadata_Compound"] == "DMSO"))
    print("replicates", Counter(r["Replicate"] for r in img))
    fields_per_well = Counter(
        (r["Image_Metadata_Plate_DAPI"], r["Image_Metadata_Well_DAPI"]) for r in img)
    print("fields per well", Counter(fields_per_well.values()))
    print("moa rows", len(moa))
    print("moa classes", Counter(m["moa"] for m in moa))
    by_class = defaultdict(set)
    for m in moa:
        by_class[m["moa"]].add(m["compound"])
    print("compounds per class", {k: len(v) for k, v in sorted(by_class.items())})


if __name__ == "__main__":
    main()
