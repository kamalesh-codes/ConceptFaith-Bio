"""Prepare the field cache from an already-extracted TIFF directory tree.

The public Kaggle dataset ``stanleyhua/bbbc021`` mirrors the 55 BBBC021 plate
archives as extracted TIFFs in ``BBBC021_v1_images_<plate>/<plate>/*.tif`` with
the same 39,600 file names as ``BBBC021_v1_image.csv``. ``prepare_cache`` must
therefore be able to fill the cache from such a directory tree without any ZIP
archive and without downloading anything.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from conceptfaith.config import Paths
from conceptfaith.data import bbbc021
from conceptfaith.data.bbbc021 import build_field_plan, prepare_cache

PLATES = ["P1", "P2"]
WELLS = ["A01", "B02"]
SITES = [1, 2, 3, 4]


def _metadata(root: Path):
    img_rows, well_rows = [], []
    for pi, plate in enumerate(PLATES):
        for wi, well in enumerate(WELLS):
            is_dmso = wi == 1
            well_rows.append(
                {
                    "plate": plate,
                    "well": well,
                    "compound": "DMSO" if is_dmso else f"C{pi}_{wi}",
                    "compound_n": 0 if is_dmso else pi * 2 + wi + 1,
                    "concentration": 0.0 if is_dmso else 1.0,
                    "treatment_id": "DMSO@0" if is_dmso else f"C{pi}_{wi}@1",
                    "moa": "DMSO" if is_dmso else "DNA damage",
                    "label": "DMSO" if is_dmso else "DNA damage",
                    "is_dmso": is_dmso,
                    "primary_fold": -1 if is_dmso else pi,
                    "random_fold": 0,
                    "plate_fold": pi,
                }
            )
            for site in SITES:
                row = {"Image_Metadata_Plate_DAPI": plate, "Image_Metadata_Well_DAPI": well}
                for ch in ("DAPI", "Tubulin", "Actin"):
                    row[f"Image_FileName_{ch}"] = f"{plate}_{well}_s{site}_{ch}.tif"
                img_rows.append(row)
    img_csv, wells_csv = root / "image.csv", root / "wells.csv"
    pd.DataFrame(img_rows).to_csv(img_csv, index=False)
    pd.DataFrame(well_rows).to_csv(wells_csv, index=False)
    return img_csv, wells_csv


def _write_tiff_tree(tiff_root: Path, img_csv: Path, nested: bool = True) -> None:
    img = pd.read_csv(img_csv)
    for plate in PLATES:
        sub = img[img["Image_Metadata_Plate_DAPI"] == plate]
        top = tiff_root / f"BBBC021_v1_images_{plate}"
        d = top / plate if nested else top
        d.mkdir(parents=True, exist_ok=True)
        for _, r in sub.iterrows():
            for ch in ("DAPI", "Tubulin", "Actin"):
                (d / str(r[f"Image_FileName_{ch}"])).write_bytes(b"fake-tiff-bytes")


class TiffDirPrepareTests(unittest.TestCase):
    def _run(self, nested: bool) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv = _metadata(root)
            tiff_root = root / "kaggle_input" / "bbbc021"
            _write_tiff_tree(tiff_root, img_csv, nested=nested)
            cache_dir = root / "cache"
            paths = Paths(
                root=root, data_root=root, experiments_dir=root,
                output_root=root / "out", run_dir=root / "out" / "run",
            )
            data_cfg = {
                "kind": "image",
                "image_size": 224,
                "cache_dir": str(cache_dir),
                "cache_file": "fields_224_uint16.npy",
                "manifest_file": "fields_manifest.csv",
                "preprocessing_meta": "preprocessing_metadata.json",
                "image_csv": str(img_csv),
                "wells_csv": str(wells_csv),
                "zips_dir": str(root / "no_zips"),
                "zips_search_roots": str(tiff_root),
                "urls_file": str(root / "no_urls.txt"),
                "download": False,
                "delete_zips": False,
            }
            fake = lambda data: np.full((8, 8), 4321, dtype=np.uint16)
            with mock.patch.object(bbbc021, "_read_tiff_bytes", side_effect=fake) as m:
                meta = prepare_cache(paths, data_cfg)
            self.assertTrue(meta["complete"])
            self.assertEqual(meta["n_plates_completed"], len(PLATES))
            self.assertEqual(meta["n_fields"], len(PLATES) * len(WELLS) * len(SITES))
            # 3 channels x 16 fields, read from disk, no download
            self.assertEqual(m.call_count, meta["n_fields"] * 3)
            mm = np.load(str(cache_dir / "fields_224_uint16.npy"), mmap_mode="r")
            self.assertEqual(tuple(mm.shape), (meta["n_fields"], 3, 224, 224))
            self.assertEqual(int(mm[0].max()), 4321)
            completed = json.loads((cache_dir / "completed_plates.json").read_text())
            for plate in PLATES:
                self.assertIsNone(completed[plate]["zip"])
                self.assertFalse(completed[plate]["downloaded"])
                self.assertIn(f"BBBC021_v1_images_{plate}", completed[plate]["tiff_dir"])
            plan = build_field_plan(img_csv, wells_csv)
            self.assertEqual(plan.n_fields, meta["n_fields"])

    def test_kaggle_dataset_layout(self):
        self._run(nested=True)

    def test_flat_plate_directory_layout(self):
        self._run(nested=False)

    def test_missing_tiff_dir_without_download_raises(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv = _metadata(root)
            paths = Paths(
                root=root, data_root=root, experiments_dir=root,
                output_root=root / "out", run_dir=root / "out" / "run",
            )
            data_cfg = {
                "kind": "image",
                "image_size": 224,
                "cache_dir": str(root / "cache"),
                "image_csv": str(img_csv),
                "wells_csv": str(wells_csv),
                "zips_dir": str(root / "no_zips"),
                "zips_search_roots": str(root),
                "urls_file": str(root / "no_urls.txt"),
                "download": False,
            }
            with self.assertRaises(FileNotFoundError):
                prepare_cache(paths, data_cfg)


if __name__ == "__main__":
    unittest.main()
