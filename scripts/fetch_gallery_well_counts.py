#!/usr/bin/env python3
"""Fetch per-well CellProfiler Image.csv from the Cell Painting Gallery and
aggregate cell counts for the 632 wells in the BBBC021 per-well mean-profile CSV.

Only Image.csv (~16 KB/well) is downloaded, not the large per-object CSVs.
Output: sources/downloads/data/gallery_well_counts.csv

Source prefix (CC0 1.0):
  s3://cellpainting-gallery/cpg0010-caie-drugresponse/broad-az/workspace/analysis/
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    "https://cellpainting-gallery.s3.amazonaws.com/"
    "cpg0010-caie-drugresponse/broad-az/workspace/analysis"
)


def image_csv_url(plate: str, well: str) -> str:
    week = plate.split("_")[0]
    return f"{BASE}/{week}/{plate}/analysis/{plate}-{well}/Image.csv"


def fetch_well(plate: str, well: str, retries: int = 3) -> dict:
    url = image_csv_url(plate, well)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ConceptFaith-Bio/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read().decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(text)))
            if not rows:
                raise ValueError("empty Image.csv")
            counts = [float(x["Count_Cells"]) for x in rows if x.get("Count_Cells", "") != ""]
            nuclei = [float(x["Count_Nuclei"]) for x in rows if x.get("Count_Nuclei", "") != ""]
            sites = [x.get("Metadata_Site", "") for x in rows]
            return {
                "Image_Metadata_Plate": plate,
                "Image_Metadata_Well": well,
                "gallery_url": url,
                "n_fields_with_counts": len(rows),
                "n_sites": len(set(sites)),
                "Count_Cells_sum": sum(counts) if counts else float("nan"),
                "Count_Cells_mean_per_field": (sum(counts) / len(counts)) if counts else float("nan"),
                "Count_Nuclei_sum": sum(nuclei) if nuclei else float("nan"),
                "Count_Nuclei_mean_per_field": (sum(nuclei) / len(nuclei)) if nuclei else float("nan"),
                "per_field_Count_Cells": ";".join(str(int(x)) if x.is_integer() else str(x) for x in counts),
            }
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed {plate}-{well}: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mean-profile",
        default=str(ROOT / "sources/downloads/data/bbbc021_per_well_mean.csv.gz"),
    )
    ap.add_argument("--out", default=str(ROOT / "sources/downloads/data/gallery_well_counts.csv"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    mean = pd.read_csv(args.mean_profile, usecols=["Image_Metadata_Plate", "Image_Metadata_Well"])
    keys = list(mean.itertuples(index=False, name=None))
    print(f"wells to fetch: {len(keys)}")

    out_rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_well, p, w): (p, w) for p, w in keys}
        for i, fut in enumerate(as_completed(futs), 1):
            p, w = futs[fut]
            try:
                out_rows.append(fut.result())
            except Exception as e:  # noqa: BLE001
                print(f"ERROR {p}-{w}: {e}", file=sys.stderr)
                out_rows.append(
                    {
                        "Image_Metadata_Plate": p,
                        "Image_Metadata_Well": w,
                        "gallery_url": image_csv_url(p, w),
                        "n_fields_with_counts": 0,
                        "n_sites": 0,
                        "Count_Cells_sum": float("nan"),
                        "Count_Cells_mean_per_field": float("nan"),
                        "Count_Nuclei_sum": float("nan"),
                        "Count_Nuclei_mean_per_field": float("nan"),
                        "per_field_Count_Cells": "",
                    }
                )
            if i % 50 == 0 or i == len(keys):
                print(f"  {i}/{len(keys)}")

    df = pd.DataFrame(out_rows)
    # preserve mean-profile order
    order = pd.DataFrame(keys, columns=["Image_Metadata_Plate", "Image_Metadata_Well"])
    df = order.merge(df, on=["Image_Metadata_Plate", "Image_Metadata_Well"], how="left")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("wrote", args.out, df.shape)
    print("successful wells:", df.Count_Cells_sum.notna().sum(), "/", len(df))
    print(df[["Count_Cells_sum", "Count_Cells_mean_per_field", "n_fields_with_counts"]].describe().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
