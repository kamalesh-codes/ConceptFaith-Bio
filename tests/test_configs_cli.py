"""Configuration tree and CLI smoke tests (CPU-only, no real data needed)."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from conceptfaith.cli import (
    aggregate,
    audit_h1,
    eval_bbcnn_robustness,
    eval_profile,
    gradcam_bbcnn,
    prepare_bbbc021,
    run_ablations,
    train_bbcnn,
    train_profile,
)
from conceptfaith.cli.common import compose_config
from conceptfaith.config import Paths, as_dict, resolve_paths

CONFIGS = [
    "experiment/eval_profile",
    "experiment/audit_h1",
    "experiment/ablations",
    "experiment/prepare_bbbc021",
    "experiment/train_profile_primary",
    "experiment/train_profile_random",
    "experiment/train_profile_plate",
    "experiment/train_profile_loco",
    "experiment/train_profile_pgcbm",
    "experiment/train_bbcnn_primary",
    "experiment/train_bbcnn_random",
    "experiment/train_bbcnn_plate",
    "experiment/eval_bbcnn_robustness",
    "experiment/gradcam_bbcnn",
]

CLI_JOBS = [
    (train_profile, "experiment/train_profile_primary"),
    (eval_profile, "experiment/eval_profile"),
    (audit_h1, "experiment/audit_h1"),
    (run_ablations, "experiment/ablations"),
    (prepare_bbbc021, "experiment/prepare_bbbc021"),
    (train_bbcnn, "experiment/train_bbcnn_primary"),
    (eval_bbcnn_robustness, "experiment/eval_bbcnn_robustness"),
    (gradcam_bbcnn, "experiment/gradcam_bbcnn"),
    (aggregate, "experiment/train_profile_primary"),
]


class ConfigTreeTests(unittest.TestCase):
    def test_all_experiment_configs_compose(self):
        for name in CONFIGS:
            with self.subTest(config=name):
                cfg = compose_config(name)
                raw = as_dict(cfg)
                self.assertIn("paths", raw)
                self.assertIn("seeds", raw)
                self.assertIn("eval", raw)
                self.assertIn("audit", raw)
                self.assertIn("ablations", raw)
                self.assertIsNotNone(raw["paths"].get("run_name"))
                self.assertIn("wandb", raw)

    def test_profile_and_image_configs_have_expected_blocks(self):
        prof = as_dict(compose_config("experiment/train_profile_primary"))
        self.assertEqual(prof["data"]["kind"], "profile")
        self.assertEqual(prof["model"]["kind"], "ibcbm")
        self.assertEqual(prof["split"]["name"], "primary")
        self.assertIn("beta_grid", prof["model"])
        self.assertEqual(len(prof["model"]["beta_grid"]), 4)
        self.assertEqual(prof["paths"]["run_name"], "primary")

        img = as_dict(compose_config("experiment/train_bbcnn_primary"))
        self.assertEqual(img["data"]["kind"], "image")
        self.assertEqual(img["model"]["kind"], "bbcnn")
        self.assertEqual(img["model"]["arch"], "resnet18")
        self.assertEqual(img["data"]["image_size"], 224)
        self.assertTrue(img["train"]["augment"])
        plate = as_dict(compose_config("experiment/train_bbcnn_plate"))
        self.assertEqual(plate["split"]["name"], "plate")
        self.assertEqual(plate["paths"]["run_name"], "plate")

    def test_overrides_applied(self):
        cfg = compose_config(
            "experiment/train_profile_primary",
            ["model.hidden=64", "paths.output_root=/tmp/opencode/x", "train.resume=false"],
        )
        raw = as_dict(cfg)
        self.assertEqual(raw["model"]["hidden"], 64)
        self.assertEqual(raw["paths"]["output_root"], "/tmp/opencode/x")
        self.assertFalse(raw["train"]["resume"])

    def test_cli_cfg_job_entrypoints(self):
        for module, config_name in CLI_JOBS:
            with self.subTest(cli=module.__name__):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = module.main(["--config-name", config_name, "--cfg", "job"])
                self.assertEqual(rc, 0)
                text = buf.getvalue()
                self.assertIn("paths:", text)
                parsed = OmegaConf.create(text)
                self.assertIsNotNone(parsed.get("paths"))
                self.assertIsNotNone(parsed.get("seed"))


class PathGuardTests(unittest.TestCase):
    def _cfg(self, run_name: str, root: str, **paths_extra):
        base = {
            "paths": {
                "root": root,
                "output_root": root,
                "run_name": run_name,
                **paths_extra,
            }
        }
        return OmegaConf.create(base)

    def test_protected_dirs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in ("results/x", "draft/x", "notes/x", "sources/downloads/x"):
                with self.subTest(run_name=bad):
                    with self.assertRaises(PermissionError):
                        resolve_paths(self._cfg(bad, td))
            with self.assertRaises(PermissionError):
                resolve_paths(self._cfg(f"{td}/results/foo", td))

    def test_experiments_runs_guard(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(PermissionError):
                resolve_paths(
                    OmegaConf.create(
                        {
                            "paths": {
                                "root": td,
                                "output_root": f"{td}/experiments/runs",
                                "run_name": "primary",
                            }
                        }
                    )
                )
            paths = resolve_paths(
                OmegaConf.create(
                    {
                        "paths": {
                            "root": td,
                            "output_root": f"{td}/experiments/runs",
                            "run_name": "primary",
                            "allow_experiments_runs": True,
                        }
                    }
                )
            )
            self.assertEqual(paths.run_dir.name, "primary")

    def test_portable_output_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out = Path(td) / "out"
            cfg = OmegaConf.create(
                {
                    "paths": {
                        "root": str(root),
                        "output_root": str(out),
                        "run_name": "demo",
                    }
                }
            )
            paths = resolve_paths(cfg)
            self.assertEqual(paths.run_dir, (out / "demo").resolve())


if __name__ == "__main__":
    unittest.main()
