"""End-to-end image-cache test with *real* TIFF bytes (no monkeypatched reader).

The other image tests replace ``_read_tiff_bytes`` with a stub, so the actual
TIFF decode + ZIP member lookup path that runs on Kaggle was never exercised.
Here tiny synthetic TIFFs are written with ``tifffile`` inside plate ZIPs whose
members sit in a nested directory (as in the real BBBC021 archives), and the
whole prepare -> resume -> read pipeline is checked against a direct
recomputation of the expected cached array.

Skipped when ``tifffile`` is not installed (it is a Kaggle requirement, not a
dev requirement).
"""
from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from conceptfaith.config import Paths
from conceptfaith.data import bbbc021
from conceptfaith.data.bbbc021 import build_field_plan, prepare_cache
from conceptfaith.data.image_cache import open_cache_resolved

try:  # pragma: no cover - exercised on Kaggle / when requirements installed
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None

PLATES = ["Week1_40111", "Week1_40112"]
WELLS = ["A01", "B02"]
SITES = [1, 2, 3, 4]
SIZE = 224


def _encode(arr: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, photometric="minisblack")
    return buf.getvalue()


def _source_image(plate: str, well: str, site: int, ch: str) -> np.ndarray:
    """Distinct, non-uniform uint16 image per (plate, well, site, channel)."""
    rng = np.random.default_rng(abs(hash((plate, well, site, ch))) % (2**32))
    base = {"DAPI": 1000, "Tubulin": 20000, "Actin": 45000}[ch]
    ramp = np.linspace(0.0, 1.0, 24, dtype=np.float32)[None, :] * 300.0
    noise = rng.integers(0, 40, size=(18, 24), dtype=np.uint16)
    return np.clip(base + ramp + noise, 0, 65535).astype(np.uint16)  # 18 x 24, non-square


def _write_metadata(root: Path) -> tuple[Path, Path, dict[str, dict[str, np.ndarray]]]:
    img_rows, well_rows = [], []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for pi, plate in enumerate(PLATES):
        for wi, well in enumerate(WELLS):
            is_dmso = wi == 1
            label = "DMSO" if is_dmso else "DNA damage"
            well_rows.append(
                {
                    "plate": plate, "well": well,
                    "compound": "DMSO" if is_dmso else f"C{pi}_{wi}",
                    "compound_n": 0 if is_dmso else pi * 2 + wi + 1,
                    "concentration": 0.0 if is_dmso else 1.0,
                    "treatment_id": "DMSO@0" if is_dmso else f"C@{1.0}",
                    "moa": label, "label": label, "is_dmso": is_dmso,
                    "primary_fold": -1 if is_dmso else pi,
                    "random_fold": 0, "plate_fold": pi,
                }
            )
            for site in SITES:
                row = {"Image_Metadata_Plate_DAPI": plate, "Image_Metadata_Well_DAPI": well}
                for ch in ("DAPI", "Tubulin", "Actin"):
                    name = f"{plate}_{well}_s{site}_{ch}.tif"
                    row[f"Image_FileName_{ch}"] = name
                    arrays[name] = _source_image(plate, well, site, ch)
                img_rows.append(row)
    img_csv = root / "image.csv"
    wells_csv = root / "wells.csv"
    pd.DataFrame(img_rows).to_csv(img_csv, index=False)
    pd.DataFrame(well_rows).to_csv(wells_csv, index=False)
    return img_csv, wells_csv, arrays


def _write_plate_zips(zips_dir: Path, arrays: dict[str, dict[str, np.ndarray]]) -> None:
    zips_dir.mkdir(parents=True, exist_ok=True)
    for plate in PLATES:
        with zipfile.ZipFile(zips_dir / f"BBBC021_v1_images_{plate}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for name, arr in arrays.items():
                if name.startswith(plate + "_"):
                    # nested directory, as in the real BBBC021 plate archives
                    zf.writestr(f"BBBC021_v1_images_{plate}/{name}", _encode(arr))


@unittest.skipIf(tifffile is None, "tifffile not installed")
class PrepareRealTiffTests(unittest.TestCase):
    def _data_cfg(self, root: Path, img_csv: Path, wells_csv: Path, zips_dir: Path, cache_dir: Path) -> dict:
        return {
            "kind": "image", "image_size": SIZE,
            "cache_dir": str(cache_dir),
            "cache_file": "fields_224_uint16.npy",
            "manifest_file": "fields_manifest.csv",
            "preprocessing_meta": "preprocessing_metadata.json",
            "image_csv": str(img_csv), "wells_csv": str(wells_csv),
            "zips_dir": str(zips_dir), "urls_file": str(root / "no_urls.txt"),
            "download": False, "delete_zips": False,
        }

    def _paths(self, root: Path) -> Paths:
        return Paths(root=root, data_root=root, experiments_dir=root,
                     output_root=root / "out", run_dir=root / "out" / "run")

    def test_full_pipeline_real_tiffs_partial_then_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv, arrays = _write_metadata(root)
            zips_dir, cache_dir = root / "zips", root / "cache"
            _write_plate_zips(zips_dir, arrays)
            paths = self._paths(root)
            cfg = self._data_cfg(root, img_csv, wells_csv, zips_dir, cache_dir)

            plan = build_field_plan(img_csv, wells_csv, image_size=SIZE)
            self.assertEqual(plan.n_fields, len(PLATES) * len(WELLS) * len(SITES))

            # --- session 1: one plate only -> partial cache, training must refuse it
            meta1 = prepare_cache(paths, cfg, max_plates=1)
            self.assertFalse(meta1["complete"])
            self.assertEqual(meta1["processed_this_session"], [PLATES[0]])
            self.assertEqual(meta1["missing_plates"], [PLATES[1]])
            self.assertEqual(meta1["n_plates_completed"], 1)
            with self.assertRaises(RuntimeError):
                open_cache_resolved(cfg, paths, require_complete=True)
            partial, _src = open_cache_resolved(cfg, paths, require_complete=False)
            self.assertEqual(partial.n_fields, plan.n_fields)

            # --- session 2: resume -> completes, must not redo plate 1
            meta2 = prepare_cache(paths, cfg)
            self.assertTrue(meta2["complete"])
            self.assertEqual(meta2["processed_this_session"], [PLATES[1]])
            self.assertEqual(meta2["missing_plates"], [])

            # --- session 3: idempotent, nothing to do
            meta3 = prepare_cache(paths, cfg)
            self.assertEqual(meta3["processed_this_session"], [])
            self.assertTrue(meta3["complete"])

            cache, _src2 = open_cache_resolved(cfg, paths, require_complete=True)
            mm = np.load(str(cache.cache_path), mmap_mode="r")
            self.assertEqual(mm.shape, (plan.n_fields, 3, SIZE, SIZE))
            self.assertEqual(mm.dtype, np.uint16)
            self.assertEqual(cache.meta["shape"], [plan.n_fields, 3, SIZE, SIZE])
            self.assertEqual(cache.meta["channels"], ["DAPI", "Tubulin", "Actin"])

            # every field equals the direct resize of its three source TIFFs,
            # in channel order DAPI, Tubulin, Actin
            manifest = cache.manifest
            self.assertEqual(len(manifest), plan.n_fields)
            for _, row in manifest.iterrows():
                expected = np.stack(
                    [
                        bbbc021._resize_uint16(arrays[row[f"{k}_file"]], SIZE)
                        for k in ("dapi", "tubulin", "actin")
                    ],
                    axis=0,
                )
                got = np.asarray(mm[int(row["cache_index"])])
                np.testing.assert_array_equal(got, expected, err_msg=f"field {row['field_id']}")
                # channel identity: the three source channels are far apart
                means = got.reshape(3, -1).mean(axis=1)
                self.assertLess(means[0], means[1])
                self.assertLess(means[1], means[2])

            # manifest labels/joins survived the cache build
            self.assertEqual(set(manifest["plate"]), set(PLATES))
            self.assertEqual(int(manifest["is_dmso"].sum()), len(PLATES) * len(SITES))
            self.assertEqual(sorted(manifest["site"].unique().tolist()), SITES)
            self.assertEqual(manifest["field_id"].nunique(), plan.n_fields)
            # ordering: sorted by plate, well, site and cache_index 0..N-1
            self.assertEqual(manifest["cache_index"].tolist(), list(range(plan.n_fields)))
            self.assertTrue(manifest[["plate", "well", "site"]].equals(
                manifest[["plate", "well", "site"]].sort_values(["plate", "well", "site"], kind="mergesort").reset_index(drop=True)
            ))

    def test_delete_zips_removes_archives_after_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv, arrays = _write_metadata(root)
            zips_dir, cache_dir = root / "zips", root / "cache"
            _write_plate_zips(zips_dir, arrays)
            paths = self._paths(root)
            cfg = self._data_cfg(root, img_csv, wells_csv, zips_dir, cache_dir)
            cfg["delete_zips"] = True
            meta = prepare_cache(paths, cfg)
            self.assertTrue(meta["complete"])
            self.assertEqual(sorted(p.name for p in zips_dir.glob("*.zip")), [])

    def test_uint8_tiff_is_promoted_to_uint16_range(self):
        arr8 = np.full((18, 24), 200, dtype=np.uint8)
        out = bbbc021._resize_uint16(bbbc021._read_tiff_bytes(_encode(arr8)), SIZE)
        self.assertEqual(out.dtype, np.uint16)
        self.assertEqual(out.shape, (SIZE, SIZE))
        # uint8 200 -> 200*257 = 51400, flat image stays flat under bilinear resize
        self.assertTrue(np.all(out == 51400), f"got {np.unique(out)[:5]}")

    def test_missing_member_in_zip_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv, arrays = _write_metadata(root)
            zips_dir, cache_dir = root / "zips", root / "cache"
            zips_dir.mkdir(parents=True)
            # plate 1 archive deliberately drops one actin file
            with zipfile.ZipFile(zips_dir / f"BBBC021_v1_images_{PLATES[0]}.zip", "w") as zf:
                for name, arr in arrays.items():
                    if name.startswith(PLATES[0] + "_") and not name.endswith("_Actin.tif"):
                        zf.writestr(f"BBBC021_v1_images_{PLATES[0]}/{name}", _encode(arr))
            paths = self._paths(root)
            cfg = self._data_cfg(root, img_csv, wells_csv, zips_dir, cache_dir)
            with self.assertRaises(FileNotFoundError) as ctx:
                prepare_cache(paths, cfg, plates=[PLATES[0]])
            self.assertIn("Actin", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
