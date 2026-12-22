"""Profile-level model, OOF schema, head/part resume and aggregation tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from conceptfaith.cli.aggregate import aggregate_run, merge_csv_parts
from conceptfaith.cli.common import compose_config, model_cfg_for
from conceptfaith.config import Paths, as_dict, resolve_paths
from conceptfaith.constants import CLASSES12, CLASSES13, CONCEPTS, DMSO
from conceptfaith.data.profiles import load_profile_table
from conceptfaith.data.splits import build_folds
from conceptfaith.data.preprocess import fit_standardizer, preprocess_spec
from conceptfaith.eval.oof import (
    concept_columns,
    make_prob_row,
    prob_columns,
    write_head_weights,
    write_oof_concepts,
    write_oof_probs,
)
from conceptfaith.models.profile import CBMEncoder, ConceptMLP, IBConceptBottleneck, MLPBB
from conceptfaith.training.loop import TrainSettings, evaluate_net, predict_probs
from conceptfaith.training.profile_runner import ProfileRunner
from conceptfaith.training.checkpoint import (
    CheckpointManager,
    PartStore,
    capture_rng_state,
    restore_rng_state,
)


class ProfileModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(8, 517)
        self.c = torch.randn(8, 14)
        self.y = torch.randint(0, 13, (8,))

    def test_ibcbm_one_batch_forward_backward(self):
        model = IBConceptBottleneck(517, 14, 13, hidden=128)
        model.train()
        logits, z, mu, logvar = model(self.x)
        self.assertEqual(tuple(logits.shape), (8, 13))
        self.assertEqual(tuple(z.shape), (8, 14))
        self.assertEqual(tuple(mu.shape), (8, 14))
        self.assertEqual(tuple(logvar.shape), (8, 14))
        ce = F.cross_entropy(logits, self.y)
        mse = F.mse_loss(z, self.c)
        kl = IBConceptBottleneck.kl_divergence(mu, logvar)
        loss = ce + mse + 1e-2 * kl
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        model.eval()
        with torch.no_grad():
            eval_logits, eval_z, _, _ = model(self.x)
            self.assertTrue(torch.allclose(eval_z, model.concepts(self.x)))
            self.assertEqual(tuple(eval_logits.shape), (8, 13))

    def test_other_profile_models_shapes(self):
        enc = CBMEncoder(517, 14, 13, hidden=64)
        out = enc(self.x)
        self.assertEqual(tuple(out[0].shape), (8, 13))
        self.assertEqual(tuple(out[1].shape), (8, 14))
        mlp = MLPBB(517, 13, hidden=(64, 32))
        self.assertEqual(tuple(mlp(self.x).shape), (8, 13))
        co = ConceptMLP(14, 13, hidden=16)
        self.assertEqual(tuple(co(self.c).shape), (8, 13))

    def test_standardizer_train_only_and_clip(self):
        rng = np.random.default_rng(0)
        xtr = rng.normal(size=(20, 5))
        xte = xtr * 10.0
        pp = fit_standardizer(xtr, **preprocess_spec({"winsor": [1.0, 99.0], "clip_sd": 5.0}))
        z = pp.transform(xte)
        self.assertEqual(z.shape, xte.shape)
        self.assertLessEqual(float(np.max(np.abs(z))), 5.0 + 1e-9)
        pp2 = fit_standardizer(xtr, **preprocess_spec({"winsor": None, "clip_sd": None}))
        d = pp2.to_dict()
        self.assertIsNone(d["winsor"])
        self.assertIsNone(d["clip_sd"])


class OofSchemaTests(unittest.TestCase):
    def test_prob_schema_and_class_order(self):
        self.assertEqual(len(CLASSES13), 13)
        self.assertEqual(CLASSES13[-1], DMSO)
        self.assertEqual(CLASSES13, sorted(CLASSES13[:-1]) + [DMSO])
        probs = np.arange(13, dtype=float) / 13.0
        row = make_prob_row(
            {"plate": "P", "well": "A01", "compound": "X", "concentration": 1.0,
             "treatment_id": "X@1", "moa": "DNA damage"},
            0, 0, 3, CLASSES13, probs, 12,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "oof.csv"
            write_oof_probs([row], CLASSES13, p)
            df = pd.read_csv(p)
            self.assertEqual(list(df.columns), prob_columns(CLASSES13))
            self.assertEqual(df.loc[0, "pred_label_13"], CLASSES13[int(np.argmax(probs))])
            self.assertEqual(df.loc[0, "pred_label_12"], CLASSES13[int(np.argmax(probs[:12]))])

    def test_concept_schemas(self):
        base = {"plate": "P", "well": "A01", "compound": "X", "concentration": 1.0,
                "treatment_id": "X@1", "moa": "DNA damage", "fold": 0, "seed": 0, "y_true_idx": 1}
        cbm = dict(base)
        co = dict(base)
        for c in CONCEPTS:
            cbm[f"c_hat_{c}"] = 0.1
            cbm[f"z_hat_{c}"] = 0.2
            cbm[f"z_true_{c}"] = 0.3
            cbm[f"train_mean_c_hat_{c}"] = 0.0
            cbm[f"train_sd_c_hat_{c}"] = 1.0
            cbm[f"train_q10_z_hat_{c}"] = -1.0
            cbm[f"train_q90_z_hat_{c}"] = 1.0
            co[f"z_true_{c}"] = 0.3
            co[f"train_mean_z_true_{c}"] = 0.0
            co[f"train_sd_z_true_{c}"] = 1.0
            co[f"train_q10_z_true_{c}"] = -1.0
            co[f"train_q90_z_true_{c}"] = 1.0
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "cbm.csv"
            p2 = Path(td) / "co.csv"
            write_oof_concepts([cbm], CONCEPTS, "cbm", p1)
            write_oof_concepts([co], CONCEPTS, "co_true", p2)
            self.assertEqual(list(pd.read_csv(p1).columns), concept_columns(CONCEPTS, "cbm"))
            self.assertEqual(list(pd.read_csv(p2).columns), concept_columns(CONCEPTS, "co_true"))
            hp = Path(td) / "head.json"
            write_head_weights({"fold_0_seed_0": {"classes13": CLASSES13, "concepts": CONCEPTS}}, hp)
            self.assertTrue(hp.exists())


class ResumeAndAggregateTests(unittest.TestCase):
    def test_part_store_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as td:
            store = PartStore(Path(td) / "parts")
            self.assertFalse(store.exists("fold0_seed0"))
            store.save("fold0_seed0", {"probs": np.eye(3)}, {"fold": 0, "seed": 0})
            self.assertTrue(store.exists("fold0_seed0"))
            arrays, meta = store.load("fold0_seed0")
            np.testing.assert_allclose(arrays["probs"], np.eye(3))
            self.assertEqual(meta["seed"], 0)
            self.assertEqual(store.keys(), ["fold0_seed0"])

            cm = CheckpointManager(Path(td) / "ckpt.pt")
            self.assertIsNone(cm.load())
            torch.manual_seed(123)
            state = capture_rng_state()
            a = torch.randn(3)
            cm.save({"epoch": 1, "rng": state, "model": {"w": torch.ones(2)}})
            torch.manual_seed(999)
            _ = torch.randn(3)
            payload = cm.load()
            self.assertEqual(payload["epoch"], 1)
            restore_rng_state(payload["rng"])
            b = torch.randn(3)
            self.assertTrue(torch.allclose(a, b))

    def test_aggregate_merges_parts_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "primary"
            parts = run_dir / "oof_parts" / "BB-LR"
            rows = []
            for fold in (0, 1):
                meta = {"plate": "P", "well": f"A{fold:02d}", "compound": "X", "concentration": 1.0,
                        "treatment_id": "X@1", "moa": "DNA damage"}
                r = make_prob_row(meta, fold, 0, 3, CLASSES13, np.eye(13)[3], 12)
                rows.append((fold, r))
            for fold, r in rows:
                write_oof_probs([r], CLASSES13, parts / f"fold{fold}_seed0_oof_probs.csv")
            # Duplicate parts must not be appended twice; order is fold, seed.
            n, header = merge_csv_parts(parts, "_oof_probs.csv", run_dir / "BB-LR_oof_probs.csv")
            self.assertEqual(n, 2)
            self.assertEqual(header, prob_columns(CLASSES13))
            df = pd.read_csv(run_dir / "BB-LR_oof_probs.csv")
            self.assertEqual(len(df), 2)
            self.assertEqual(df["fold"].tolist(), [0, 1])

            # Synthetic well metadata for expected-grid calculation (4 folds).
            meta_rows = []
            for f in range(4):
                meta_rows.append({
                    "plate": "P", "well": f"A{f:02d}", "compound": f"C{f}",
                    "label": "DNA damage", "moa": "DNA damage", "is_dmso": False,
                    "primary_fold": f, "random_fold": f, "plate_fold": f,
                })
            meta_csv = root / "wells.csv"
            pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
            paths = Paths(root=root, data_root=root, experiments_dir=root,
                          output_root=root, run_dir=run_dir)
            raw = {
                "seeds": [0, 1, 2],
                "split": {"name": "primary", "n_folds": 4, "include_dmso_in_test": False},
                "model": {"name": "BB-LR", "kind": "bb_lr"},
                "data": {"metadata_csv": str(meta_csv)},
            }
            report = aggregate_run(run_dir, raw, paths)
            self.assertEqual(report["models"]["BB-LR"]["completed"], 2)
            self.assertEqual(report["models"]["BB-LR"]["expected"], 4)
            self.assertFalse(report["all_complete"])
            status = pd.read_json(run_dir / "oof_status" / "BB-LR.json", typ="series")
            self.assertEqual(len(status["missing"]), 2)
            self.assertFalse(bool(status["complete"]))


class ProfileLoopRegressionTests(unittest.TestCase):
    def test_evaluate_and_predict_concept_modes(self):
        torch.manual_seed(0)
        x = torch.randn(6, 517)
        y = torch.randint(0, 13, (6,))
        c = torch.randn(6, 14)
        for mode, model in (
            ("vcbm", CBMEncoder(517, 14, 13, hidden=32)),
            ("ibcbm", IBConceptBottleneck(517, 14, 13, hidden=32)),
        ):
            with self.subTest(mode=mode):
                settings = TrainSettings(mode=mode, beta=0.01, amp=False)
                out = evaluate_net(model, x, y, c, settings, torch.device("cpu"))
                self.assertEqual(out["c_hat"].shape, (6, 14))
                self.assertEqual(out["probs"].shape, (6, 13))
                probs, concepts = predict_probs(model, x.numpy(), mode, torch.device("cpu"))
                self.assertEqual(probs.shape, (6, 13))
                self.assertEqual(concepts.shape, (6, 14))

    def test_profile_runner_selected_fold_seed_and_resume(self):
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
            cfg = compose_config("experiment/train_profile_primary", [
                f"paths.output_root={root / 'out'}",
                f"data.mean_csv={mean_csv}", f"data.metadata_csv={meta_csv}",
                f"data.concept_features_csv={feat_csv}",
                "seeds=[0,1]", "train.amp=false",
            ])
            raw = as_dict(cfg)
            paths = resolve_paths(cfg)
            table = load_profile_table(paths, raw["data"])
            folds = build_folds(table.df, raw["split"], table.is_dmso)
            runner = ProfileRunner(cfg, paths, table)
            mcfg = model_cfg_for(cfg, "BB-LR")
            runner.run_model("BB-LR", folds[:1], mcfg, seeds=[0],
                             expected_folds=folds, expected_seeds=[0, 1])
            marker = paths.run_dir / "completed" / "BB-LR_fold0_seed0.json"
            self.assertTrue(marker.exists())
            self.assertTrue((paths.run_dir / "BB-LR_oof_probs.csv").exists())
            st1 = __import__("json").loads((paths.run_dir / "oof_status" / "BB-LR.json").read_text())
            self.assertEqual(st1["n_parts_expected"], 8)
            self.assertEqual(st1["n_parts_completed"], 1)
            self.assertIn("fold1_seed0", st1["missing"])
            before = marker.read_text()
            # Second call with the same selection must skip the cached (fold, seed).
            runner.run_model("BB-LR", folds[:1], mcfg, seeds=[0],
                             expected_folds=folds, expected_seeds=[0, 1])
            self.assertEqual(marker.read_text(), before)


if __name__ == "__main__":
    unittest.main()
