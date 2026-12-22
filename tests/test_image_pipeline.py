"""Image cache, partial prepare/resume, Kaggle auto-discovery and BB-CNN tests."""
from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from conceptfaith.audit.robustness import RobustnessSettings, perturb_batch
from conceptfaith.config import Paths
from conceptfaith.data import bbbc021, image_cache
from conceptfaith.data.bbbc021 import build_field_plan, prepare_cache
from conceptfaith.data.image_cache import (
    FieldDataset,
    NormalizationStats,
    augment_fields,
    create_cache,
    open_cache,
    open_cache_resolved,
    resolve_cache_dir,
)
from conceptfaith.explain.gradcam import GradCAM, default_target_layer
from conceptfaith.models.cnn import aggregate_well_logits, build_bbcnn

PLATES = ["P1", "P2"]
WELLS = ["A01", "B02"]
SITES = [1, 2, 3, 4]


def _make_synthetic_metadata(root: Path) -> tuple[Path, Path]:
    img_rows = []
    well_rows = []
    for pi, plate in enumerate(PLATES):
        for wi, well in enumerate(WELLS):
            is_dmso = wi == 1
            label = "DMSO" if is_dmso else "DNA damage"
            well_rows.append(
                {
                    "plate": plate,
                    "well": well,
                    "compound": "DMSO" if is_dmso else f"C{pi}_{wi}",
                    "compound_n": 0 if is_dmso else pi * 2 + wi + 1,
                    "concentration": 0.0 if is_dmso else 1.0,
                    "treatment_id": "DMSO@0" if is_dmso else f"C@{1.0}",
                    "moa": label,
                    "label": label,
                    "is_dmso": is_dmso,
                    "primary_fold": -1 if is_dmso else pi,
                    "random_fold": 0,
                    "plate_fold": pi,
                }
            )
            for site in SITES:
                row = {
                    "Image_Metadata_Plate_DAPI": plate,
                    "Image_Metadata_Well_DAPI": well,
                }
                for ch in ("DAPI", "Tubulin", "Actin"):
                    row[f"Image_FileName_{ch}"] = f"{plate}_{well}_s{site}_{ch}.tif"
                img_rows.append(row)
    img_csv = root / "image.csv"
    wells_csv = root / "wells.csv"
    pd.DataFrame(img_rows).to_csv(img_csv, index=False)
    pd.DataFrame(well_rows).to_csv(wells_csv, index=False)
    return img_csv, wells_csv


def _make_fake_zips(zips_dir: Path, img_csv: Path) -> None:
    zips_dir.mkdir(parents=True, exist_ok=True)
    img = pd.read_csv(img_csv)
    for plate in PLATES:
        sub = img[img["Image_Metadata_Plate_DAPI"] == plate]
        with zipfile.ZipFile(zips_dir / f"BBBC021_v1_images_{plate}.zip", "w") as zf:
            for _, r in sub.iterrows():
                for ch in ("DAPI", "Tubulin", "Actin"):
                    zf.writestr(str(r[f"Image_FileName_{ch}"]), b"fake-tiff-bytes")


class BBBC021PrepareTests(unittest.TestCase):
    def test_resize_uint16_preserves_range_and_shape(self):
        a = np.arange(16, dtype=np.uint16).reshape(4, 4) * 4000
        out = bbbc021._resize_uint16(a, 224)
        self.assertEqual(out.shape, (224, 224))
        self.assertEqual(out.dtype, np.uint16)
        self.assertGreater(int(out.max()), 0)

    def test_partial_prepare_resumes_and_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_csv, wells_csv = _make_synthetic_metadata(root)
            zips_dir = root / "zips"
            _make_fake_zips(zips_dir, img_csv)
            cache_dir = root / "cache"
            paths = Paths(root=root, data_root=root, experiments_dir=root,
                          output_root=root / "out", run_dir=root / "out" / "run")
            data_cfg = {
                "kind": "image",
                "image_size": 224,
                "cache_dir": str(cache_dir),
                "cache_file": "fields_224_uint16.npy",
                "manifest_file": "fields_manifest.csv",
                "preprocessing_meta": "preprocessing_metadata.json",
                "image_csv": str(img_csv),
                "wells_csv": str(wells_csv),
                "zips_dir": str(zips_dir),
                "urls_file": str(root / "no_urls.txt"),
                "download": False,
                "delete_zips": False,
            }
            fake_tiff = lambda data: np.full((6, 6), 1234, dtype=np.uint16)
            with mock.patch.object(bbbc021, "_read_tiff_bytes", side_effect=fake_tiff), \
                 mock.patch("conceptfaith.data.bbbc021.tifffile", create=True):
                meta1 = prepare_cache(paths, data_cfg, max_plates=1)
                self.assertFalse(meta1["complete"])
                self.assertEqual(meta1["n_plates_completed"], 1)
                self.assertEqual(meta1["n_plates"], len(PLATES))
                self.assertEqual(meta1["n_fields"], len(PLATES) * len(WELLS) * len(SITES))
                self.assertEqual(len(meta1["missing_plates"]), 1)
                # Partial cache cannot be opened for training.
                with self.assertRaises(RuntimeError):
                    open_cache_resolved(data_cfg, paths, require_complete=True)
                # Resume processes only the remaining plate.
                meta2 = prepare_cache(paths, data_cfg)
                self.assertTrue(meta2["complete"])
                self.assertEqual(meta2["n_plates_completed"], len(PLATES))
                self.assertEqual(meta2["processed_this_session"], meta1["missing_plates"])
                self.assertEqual(meta2["missing_plates"], [])
            cache, info = open_cache_resolved(data_cfg, paths, require_complete=True)
            self.assertEqual(info["source"], "config:data.cache_dir")
            self.assertEqual(cache.manifest.shape[0], meta2["n_fields"])
            mm = np.load(str(cache.cache_path), mmap_mode="r")
            self.assertEqual(tuple(mm.shape), (meta2["n_fields"], 3, 224, 224))
            self.assertEqual(int(mm[0].max()), 1234)
            plan = build_field_plan(img_csv, wells_csv)
            self.assertEqual(plan.n_fields, 16)
            self.assertEqual(len(plan.plates), 2)

    def test_kaggle_auto_discovery_and_readonly_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_input = root / "kaggle_input"
            ds = fake_input / "my_private_cache"
            ds.mkdir(parents=True)
            n = 5
            mm = create_cache(ds / "fields_224_uint16.npy", n_fields=n, size=8)
            mm[:] = 100
            mm.flush()
            pd.DataFrame([{"plate": "P", "well": "A01", "label": "DMSO"} for _ in range(n)]).to_csv(
                ds / "fields_manifest.csv", index=False
            )
            paths = Paths(root=root, data_root=root, experiments_dir=root,
                          output_root=root / "out", run_dir=root / "out" / "run")
            data_cfg = {"cache_dir": str(root / "does_not_exist"), "kaggle_input_root": str(fake_input)}
            cache_dir, info = resolve_cache_dir(data_cfg, paths, for_write=False)
            self.assertEqual(cache_dir, ds.resolve())
            self.assertTrue(info["source"].startswith("kaggle_autodiscovery:"))
            cache, _ = open_cache_resolved(data_cfg, paths, require_complete=True)
            self.assertEqual(cache.n_fields, n)

            # Writes into the Kaggle input root are refused.
            with mock.patch.object(image_cache, "KAGGLE_INPUT_ROOT", str(fake_input)):
                with self.assertRaises(PermissionError):
                    resolve_cache_dir({"cache_dir": str(fake_input / "out")}, paths, for_write=True)

            # Environment variable override.
            env_cache = root / "env_cache"
            env_cache.mkdir()
            mm2 = create_cache(env_cache / "fields_224_uint16.npy", n_fields=2, size=8)
            mm2[:] = 1
            mm2.flush()
            pd.DataFrame([{"plate": "P", "well": "A01", "label": "DMSO"}] * 2).to_csv(
                env_cache / "fields_manifest.csv", index=False
            )
            with mock.patch.dict(os.environ, {"CONCEPTFAITH_IMAGE_CACHE": str(env_cache)}):
                d, info2 = resolve_cache_dir({}, paths, for_write=False)
                self.assertEqual(d, env_cache.resolve())
                self.assertEqual(info2["source"], "env:CONCEPTFAITH_IMAGE_CACHE")


class ImageDatasetAndModelTests(unittest.TestCase):
    def _small_cache(self, root: Path, n: int = 4, size: int = 16):
        cache_path = root / "fields_224_uint16.npy"
        mm = create_cache(cache_path, n_fields=n, size=size)
        rng = np.random.default_rng(0)
        mm[:] = rng.integers(0, 65535, size=(n, 3, size, size), dtype=np.uint16)
        mm.flush()
        stats = NormalizationStats(mean=[0.3, 0.4, 0.5], std=[0.2, 0.25, 0.3],
                                   p01=[0.05, 0.05, 0.05], p99=[0.9, 0.9, 0.9], n_fields=n)
        return cache_path, stats

    def test_field_dataset_shapes_and_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_path, stats = self._small_cache(root, n=4, size=16)
            ds = FieldDataset(cache_path, [0, 2], labels=[1, 3], stats=stats, augment=False, size=16)
            self.assertEqual(len(ds), 2)
            x, y, ci = ds[0]
            self.assertEqual(tuple(x.shape), (3, 16, 16))
            self.assertEqual(int(y), 1)
            self.assertEqual(int(ci), 0)
            raw_x, _, _ = FieldDataset(cache_path, [0], return_raw=True, size=16)[0]
            self.assertGreaterEqual(float(raw_x.min()), 0.0)
            self.assertLessEqual(float(raw_x.max()), 1.0)
            aug = augment_fields(raw_x.unsqueeze(0), torch.Generator().manual_seed(0))
            self.assertEqual(tuple(aug.shape), (1, 3, 16, 16))
            # Augmentations are flips/rotations only: pixel multiset preserved.
            self.assertTrue(torch.allclose(torch.sort(aug.flatten()).values, torch.sort(raw_x.flatten()).values))

    def test_bbcnn_forward_backward_2x3x224x224(self):
        torch.manual_seed(0)
        try:
            torch.set_num_threads(2)
        except Exception:
            pass
        model = build_bbcnn(13, pretrained=False, dropout=0.0)
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 12], dtype=torch.long)
        model.train()
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 13))
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.fc.weight.grad)
        self.assertEqual(tuple(model.fc.weight.grad.shape), (13, 512))
        self.assertTrue(torch.isfinite(model.fc.weight.grad).all())

    def test_well_logit_aggregation_and_gradcam_small(self):
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
        well_ids = torch.tensor([0, 0, 1])
        out, counts = aggregate_well_logits(logits, well_ids, 3)
        self.assertTrue(torch.allclose(out[0], torch.tensor([2.0, 3.0])))
        self.assertTrue(torch.allclose(out[1], torch.tensor([10.0, 20.0])))
        self.assertTrue(torch.allclose(out[2], torch.zeros(2)))
        self.assertTrue(torch.allclose(counts, torch.tensor([2.0, 1.0, 0.0])))

        # Tiny model exposing the ResNet-style layer4[-1].conv2 hook point.
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv2 = torch.nn.Conv2d(4, 4, 3, padding=1)

            def forward(self, x):
                return torch.relu(self.conv2(x))

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = torch.nn.Conv2d(3, 4, 3, padding=1)
                self.layer4 = torch.nn.ModuleList([Block()])
                self.fc = torch.nn.Linear(4, 3)

            def forward(self, x):
                h = torch.relu(self.stem(x))
                h = self.layer4[0](h)
                return self.fc(h.mean(dim=(2, 3)))

        tiny = Tiny()
        self.assertIs(default_target_layer(tiny), tiny.layer4[-1].conv2)
        gc = GradCAM(tiny)
        try:
            cams, logits = gc(torch.randn(1, 3, 8, 8), torch.tensor([1]))
        finally:
            gc.remove()
        self.assertEqual(tuple(cams.shape), (1, 8, 8))
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertGreaterEqual(float(cams.min()), 0.0)
        self.assertLessEqual(float(cams.max()), 1.0 + 1e-6)

    def test_robustness_perturbations(self):
        settings = RobustnessSettings(n_jitter_draws=2)
        raw = np.full((2, 3, 8, 8), 0.5, dtype=np.float32)
        idx = np.array([10, 11])
        stats = NormalizationStats(mean=[0.5] * 3, std=[0.2] * 3, p01=[0.0] * 3, p99=[1.0] * 3)
        clean = perturb_batch(raw, idx, 0, "clean", stats, settings)
        self.assertTrue(np.allclose(clean, raw))
        jit = perturb_batch(raw, idx, 0, "jitter", stats, settings)
        self.assertEqual(jit.shape, raw.shape)
        self.assertTrue(np.any(np.abs(jit - raw) > 1e-4))
        self.assertGreaterEqual(float(jit.min()), 0.0)
        self.assertLessEqual(float(jit.max()), 1.0)
        ill = perturb_batch(raw, idx, 0, "illumination", stats, settings)
        # Mean-centred horizontal gradient: left and right halves differ.
        self.assertTrue(np.any(np.abs(ill[..., 0] - ill[..., -1]) > 1e-4))
        both = perturb_batch(raw, idx, 0, "both", stats, settings)
        self.assertFalse(np.allclose(both, jit))
        self.assertFalse(np.allclose(both, ill))


if __name__ == "__main__":
    unittest.main()
