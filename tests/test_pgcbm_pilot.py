"""Tests for the pre-registered PG-CBM inner-CV weight pilot (``audit/pgcbm_pilot.py``)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from conceptfaith.audit import pgcbm_pilot as P
from conceptfaith.cli.common import compose_config, model_cfg_for
from conceptfaith.config import as_dict, resolve_paths
from conceptfaith.constants import CLASSES12, CONCEPTS, DMSO
from conceptfaith.data.profiles import load_profile_table
from conceptfaith.data.splits import build_folds
from conceptfaith.training.profile_runner import ProfileRunner


class GridAndSelectionTests(unittest.TestCase):
    def test_grid_is_the_approved_four_combos(self):
        self.assertEqual(
            set(P.PILOT_GRID),
            {(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)},
        )
        self.assertEqual(len(P.PILOT_GRID), 4)
        self.assertEqual(P.variant_name(1.0, 0.1), "pgcbm_ld1_sc0.1")
        self.assertEqual(P.variant_name(0.1, 1.0), "pgcbm_ld0.1_sc1")
        self.assertEqual(set(P.grid_variants()), {
            "pgcbm_ld0.1_sc0.1", "pgcbm_ld0.1_sc1", "pgcbm_ld1_sc0.1", "pgcbm_ld1_sc1",
        })

    def test_select_weights_max_mean(self):
        means = {
            "pgcbm_ld0.1_sc0.1": 0.50,
            "pgcbm_ld0.1_sc1": 0.60,
            "pgcbm_ld1_sc0.1": 0.40,
            "pgcbm_ld1_sc1": 0.62,
        }
        sel = P.select_weights(means)
        self.assertEqual(sel["variant"], "pgcbm_ld1_sc1")
        self.assertEqual(sel["lambda_ld"], 1.0)
        self.assertEqual(sel["lambda_supcon"], 1.0)
        self.assertEqual(len(sel["ranking"]), 4)
        self.assertEqual(sel["ranking"][0]["variant"], "pgcbm_ld1_sc1")

    def test_tie_break_toward_smaller_weights(self):
        # All equal -> smallest weight sum (0.1 + 0.1).
        sel = P.select_weights({k: 0.5 for k in P.grid_variants()})
        self.assertEqual(sel["variant"], "pgcbm_ld0.1_sc0.1")
        # Tie at sum 1.1 -> smaller lambda_ld first.
        means = {"pgcbm_ld0.1_sc0.1": 0.4, "pgcbm_ld0.1_sc1": 0.7, "pgcbm_ld1_sc0.1": 0.7,
                 "pgcbm_ld1_sc1": 0.4}
        sel = P.select_weights(means)
        self.assertEqual(sel["variant"], "pgcbm_ld0.1_sc1")

    def test_summarize_selection_uses_all_metas(self):
        metas = [
            {"variant": P.REFERENCE_VARIANT, "val_macro_f1": 0.60, "val_loss": 1.0},
            {"variant": P.REFERENCE_VARIANT, "val_macro_f1": 0.64, "val_loss": 0.9},
            {"variant": "pgcbm_ld1_sc1", "val_macro_f1": 0.70, "val_loss": 0.8},
            {"variant": "pgcbm_ld1_sc1", "val_macro_f1": 0.66, "val_loss": 0.85},
            {"variant": "pgcbm_ld0.1_sc0.1", "val_macro_f1": 0.55, "val_loss": 1.2},
            {"variant": "pgcbm_ld0.1_sc0.1", "val_macro_f1": 0.57, "val_loss": 1.1},
        ]
        out = P.summarize_selection(metas)
        self.assertEqual(out["selection"]["variant"], "pgcbm_ld1_sc1")
        self.assertAlmostEqual(out["per_variant"][P.REFERENCE_VARIANT]["mean_val_macro_f1"], 0.62)
        self.assertAlmostEqual(out["selection"]["mean_val_macro_f1"], 0.68)
        self.assertAlmostEqual(out["selection"]["delta_val_macro_f1_vs_reference"], 0.06)


def _synthetic_frames(with_signal: bool = True, n_per_fold: int = 60, folds=(0, 1), seeds=(0, 1)):
    rng = np.random.default_rng(0)
    parts: dict[tuple[str, int, int, int], dict] = {}
    for v in (P.REFERENCE_VARIANT, "pgcbm_ld1_sc1"):
        for f in folds:
            for s in seeds:
                for k in range(3):
                    y = np.tile(np.arange(12), n_per_fold // 12 + 1)[:n_per_fold]
                    noise = rng.normal(scale=0.5, size=(n_per_fold, 4))
                    if with_signal and v == "pgcbm_ld1_sc1":
                        resid = noise + 2.0 * np.eye(12, 4)[y]
                    else:
                        resid = noise
                    parts[(v, f, s, k)] = {
                        "z_hat": resid + 0.1,
                        "z_true": np.full_like(resid, 0.1),
                        "y_true_idx": y.astype(np.int64),
                        "inner_fold": np.full(n_per_fold, k, dtype=np.int64),
                        "compound": np.array([f"C{(i + 3 * k) % 6}" for i in range(n_per_fold)], dtype=str),
                    }
    return parts


class InnerLambdaAndBootstrapTests(unittest.TestCase):
    def test_inner_frames_and_lambda_summary(self):
        parts = _synthetic_frames()
        variants = [P.REFERENCE_VARIANT, "pgcbm_ld1_sc1"]
        frames = P.inner_frames_from_parts(parts, variants, [0, 1], [0, 1], 3)
        self.assertEqual(len(frames), 2 * 2 * 2)
        fr = frames[("pgcbm_ld1_sc1", 0, 0)]
        self.assertEqual(fr["proba"].shape, (180, 12))
        self.assertEqual(fr["resid"].shape, (180, 4))
        summ = P.inner_lambda_summary(frames, variants, [0, 1], [0, 1])
        self.assertGreater(summ["pgcbm_ld1_sc1"]["lambda_mean"], summ[P.REFERENCE_VARIANT]["lambda_mean"] + 0.1)
        self.assertIn("0", summ["pgcbm_ld1_sc1"]["per_seed"])
        self.assertEqual(set(summ["pgcbm_ld1_sc1"]["per_seed"]), {"0", "1"})

    def test_bootstrap_delta_inner_shape_and_sign(self):
        parts = _synthetic_frames()
        variants = [P.REFERENCE_VARIANT, "pgcbm_ld1_sc1"]
        frames = P.inner_frames_from_parts(parts, variants, [0, 1], [0, 1], 3)
        out = P.bootstrap_delta_inner(
            frames, "pgcbm_ld1_sc1", P.REFERENCE_VARIANT, [0, 1], [0, 1], n_boot=25, seed=1
        )
        self.assertEqual(out["n_boot"], 25)
        self.assertGreater(out["delta_boot_mean"], 0.0)
        lo, hi = out["delta_ci95"]
        self.assertLessEqual(lo, hi)
        self.assertEqual(len(out["lambda_a_ci95"]), 2)

    def test_paired_block_boot_and_kill_criteria(self):
        b = P.paired_block_boot([-0.01, 0.02, 0.0, -0.03], n_boot=50, seed=0)
        self.assertEqual(b["n"], 4)
        self.assertLessEqual(b["ci95"][0], b["ci95"][1])

        ok = P.apply_kill_criteria(-0.05, -0.02)
        self.assertTrue(ok["continue_to_outer"])
        no_red = P.apply_kill_criteria(0.0, 0.01)
        self.assertFalse(no_red["continue_to_outer"])
        self.assertFalse(no_red["lambda_reduced"])
        acc = P.apply_kill_criteria(-0.10, -0.031)
        self.assertFalse(acc["continue_to_outer"])
        self.assertFalse(acc["accuracy_ok"])
        edge = P.apply_kill_criteria(-0.01, -0.03)
        self.assertTrue(edge["continue_to_outer"])


class PilotIntegrationTests(unittest.TestCase):
    def test_pilot_one_fold_runs_and_caches(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            root = Path(td)
            n = 632
            labels = np.array([CLASSES12[i % 12] for i in range(302)] + [DMSO] * 330, dtype=object)
            rows = []
            for i in range(n):
                is_d = i >= 302
                cn = 1 + (i % 38)
                fold = (cn - 1) % 4
                rows.append({
                    "plate": f"P{i % 22:02d}", "well": f"W{i}",
                    "compound": "DMSO" if is_d else f"C{cn}",
                    "compound_n": 0 if is_d else cn,
                    "concentration": 0.0 if is_d else 1.0,
                    "treatment_id": f"T{i}", "moa": DMSO if is_d else labels[i],
                    "label": labels[i], "is_dmso": is_d,
                    "Count_Cells_mean_per_field": float(rng.uniform(10, 100)),
                    "primary_fold": -1 if is_d else fold,
                    "random_fold": -1 if is_d else fold,
                    "plate_fold": -1 if is_d else fold,
                })
            meta = pd.DataFrame(rows)
            meta_csv = root / "meta.csv"
            meta.to_csv(meta_csv, index=False)
            mean = pd.DataFrame(rng.normal(size=(n, 516)), columns=[f"f{j}" for j in range(516)])
            mean.insert(0, "well", meta["well"])
            mean.insert(0, "plate", meta["plate"])
            mean_csv = root / "mean.csv.gz"
            mean.to_csv(mean_csv, index=False, compression="gzip")
            feat = pd.DataFrame(rng.normal(size=(n, len(CONCEPTS))), columns=CONCEPTS)
            feat.insert(0, "well", meta["well"])
            feat.insert(0, "plate", meta["plate"])
            feat_csv = root / "concepts.csv"
            feat.to_csv(feat_csv, index=False)
            cfg = compose_config("experiment/train_profile_pgcbm", [
                f"paths.output_root={root / 'out'}",
                f"data.mean_csv={mean_csv}", f"data.metadata_csv={meta_csv}",
                f"data.concept_features_csv={feat_csv}",
                "seeds=[0]", "train.amp=false", "train.max_epochs=1", "train.patience=1",
                "train.num_threads=1",
            ])
            raw = as_dict(cfg)
            paths = resolve_paths(cfg)
            table = load_profile_table(paths, raw["data"])
            folds = build_folds(table.df, raw["split"], table.is_dmso)
            runner = ProfileRunner(cfg, paths, table)
            cache_dir = root / "pilot_cache"
            summary = P.run_pilot(
                runner, folds[:1], [0], cache_dir,
                grid=((1.0, 1.0),), n_boot=10, log=lambda *a, **k: None,
            )
            self.assertEqual(summary["protocol"]["n_parts"], 6)
            self.assertEqual(summary["selection"]["lambda_ld"], 1.0)
            self.assertEqual(summary["selection"]["lambda_supcon"], 1.0)
            self.assertIn(P.REFERENCE_VARIANT, summary["inner_lambda"])
            self.assertIn("pgcbm_ld1_sc1", summary["inner_lambda"])
            self.assertIn("continue_to_outer", summary["kill_criteria"])
            parts = sorted((cache_dir / "parts").glob("*.npz"))
            self.assertEqual(len(parts), 6)
            meta_files = list((cache_dir / "parts").glob("*.json"))
            self.assertEqual(len(meta_files), 6)
            m = json.loads(meta_files[0].read_text())
            for key in ("variant", "lambda_ld", "lambda_supcon", "outer_fold", "inner_fold",
                        "seed", "best_epoch", "val_loss", "val_macro_f1", "n_train", "n_val"):
                self.assertIn(key, m)
            # Rerun is a cache hit and returns the same selection.
            again = P.run_pilot(
                runner, folds[:1], [0], cache_dir,
                grid=((1.0, 1.0),), n_boot=10, log=lambda *a, **k: None,
            )
            self.assertEqual(again["selection"]["variant"], summary["selection"]["variant"])


if __name__ == "__main__":
    unittest.main()
