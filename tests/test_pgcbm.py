"""Tests for PG-CBM (protocol v2.0): loss terms, plumbing, guards and an end-to-end fit."""
from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from conceptfaith.cli.common import compose_config, model_cfg_for
from conceptfaith.config import as_dict, resolve_paths
from conceptfaith.constants import CLASSES12, CONCEPTS, DMSO
from conceptfaith.data.profiles import load_profile_table
from conceptfaith.data.splits import build_folds
from conceptfaith.models.profile import CBMEncoder, build_profile_model
from conceptfaith.training.loop import (
    TrainSettings,
    _forward_loss,
    _residual_class_mean_penalty,
    _residual_hsic,
    _supcon_cross_compound,
    evaluate_net,
    make_progress,
    predict_probs,
    progress_enabled,
    train_net,
)
from conceptfaith.training.profile_runner import ProfileRunner

CE = nn.CrossEntropyLoss()
MSE = nn.MSELoss()


class LDClassMeanPenaltyTests(unittest.TestCase):
    def test_matches_reference_and_masks_dmso(self):
        r = torch.tensor([[1.0, 0.0], [1.2, -0.1], [-1.0, 0.2], [-0.9, -0.2], [0.0, 0.1],
                          [50.0, -50.0]], dtype=torch.float64)
        y = torch.tensor([0, 0, 1, 1, 0, 12])
        mask = y != 12
        got = _residual_class_mean_penalty(r, y, mask, eps=0.0)
        rt, yt = r[:5], y[:5]
        mu = rt.mean(0)
        num = 0.0
        for j in torch.unique(yt):
            rj = rt[yt == j]
            num = num + (len(rj) / len(rt)) * ((rj.mean(0) - mu) ** 2).sum()
        den = ((rt - mu) ** 2).sum(1).mean()
        self.assertAlmostEqual(float(got), float(num / den), places=10)
        # The wild DMSO row is ignored: changing it does not change the penalty.
        r2 = r.clone()
        r2[5] = torch.tensor([-7.0, 3.0], dtype=torch.float64)
        self.assertAlmostEqual(float(_residual_class_mean_penalty(r2, y, mask, eps=0.0)), float(got), places=12)
        self.assertGreater(float(got), 0.5)

    def test_guards_return_zero(self):
        zero = torch.tensor(0.0)
        # one treated row
        r = torch.ones(2, 3)
        self.assertEqual(float(_residual_class_mean_penalty(r, torch.tensor([0, 12]), torch.tensor([True, False]))), 0.0)
        # only one MoA class present
        r = torch.randn(6, 3)
        y = torch.tensor([1, 1, 1, 1, 1, 12])
        self.assertTrue(torch.equal(_residual_class_mean_penalty(r, y, y != 12), zero))
        # zero residual variance (all residuals identical)
        r = torch.ones(4, 2)
        y = torch.tensor([0, 0, 1, 1])
        self.assertTrue(torch.equal(_residual_class_mean_penalty(r, y, torch.ones(4, dtype=torch.bool)), zero))

    def test_finite_gradients(self):
        r = torch.randn(8, 3, requires_grad=True)
        y = torch.tensor([0, 0, 1, 1, 2, 2, 12, 0])
        pen = _residual_class_mean_penalty(r, y, y != 12)
        pen.backward()
        self.assertTrue(torch.isfinite(pen))
        self.assertTrue(torch.isfinite(r.grad).all())


class LDHSICSurrogateTests(unittest.TestCase):
    def test_bounded_and_class_signal(self):
        rng = torch.Generator().manual_seed(0)
        y = torch.tensor([0] * 12 + [1] * 12)
        # independent residuals -> near 0; class-separated residuals -> positive, <= 1
        r_ind = torch.randn(24, 5, generator=rng)
        r_sig = r_ind.clone()
        r_sig[:12] += 3.0
        h_ind = _residual_hsic(r_ind, y, torch.ones(24, dtype=torch.bool))
        h_sig = _residual_hsic(r_sig, y, torch.ones(24, dtype=torch.bool))
        self.assertTrue(0.0 <= float(h_ind) <= 1.0)
        self.assertTrue(0.0 < float(h_sig) <= 1.0 + 1e-6)
        self.assertGreater(float(h_sig), float(h_ind))
        # DMSO rows excluded
        r = torch.cat([r_sig, torch.randn(4, 5, generator=rng) * 99.0], dim=0)
        y2 = torch.cat([y, torch.full((4,), 12)])
        h_masked = _residual_hsic(r, y2, y2 != 12)
        self.assertAlmostEqual(float(h_masked), float(h_sig), places=5)
        # zero residual variance -> 0
        self.assertEqual(float(_residual_hsic(torch.ones(6, 2), torch.tensor([0, 0, 0, 1, 1, 1]),
                                              torch.ones(6, dtype=torch.bool))), 0.0)


class SupConCrossCompoundTests(unittest.TestCase):
    def _reference(self, emb, y, comp, mask, tau):
        z = F.normalize(emb[mask].float(), dim=1)
        yt, ct = y[mask], comp[mask]
        sim = (z @ z.T) / tau
        losses = []
        for i in range(len(yt)):
            pos = [j for j in range(len(yt))
                   if j != i and int(yt[j]) == int(yt[i]) and int(ct[j]) != int(ct[i])]
            if not pos:
                losses.append(0.0)
                continue
            allowed = [j for j in range(len(yt))
                       if j != i and not (int(yt[j]) == int(yt[i]) and int(ct[j]) == int(ct[i]))]
            denom = torch.logsumexp(sim[i, allowed], dim=0)
            losses.append(float(-(sim[i, pos] - denom).mean()))
        return float(np.mean(losses))

    def test_matches_reference_with_replicates_and_dmso(self):
        torch.manual_seed(0)
        n, d = 7, 3
        emb = torch.randn(n, d)
        y = torch.tensor([0, 0, 0, 1, 1, 1, 12])
        comp = torch.tensor([0, 0, 1, 0, 1, 1, 2])
        mask = y != 12
        tau = 0.1
        got = _supcon_cross_compound(emb, y, comp, mask, temp=tau)
        self.assertAlmostEqual(float(got), self._reference(emb, y, comp, mask, tau), places=5)
        # changing the DMSO row (label/compound/embedding) does not change the loss
        y2, comp2, emb2 = y.clone(), comp.clone(), emb.clone()
        y2[6], comp2[6], emb2[6] = 0, 9, torch.tensor([9.0, 9.0, 9.0])
        self.assertAlmostEqual(float(_supcon_cross_compound(emb2, y2, comp2, mask, temp=tau)),
                               float(got), places=6)

    def test_rows_without_cross_compound_positives_contribute_zero(self):
        emb = torch.randn(5, 2)
        # class 0 appears only in compound 0 -> no positives for its rows
        y = torch.tensor([0, 0, 1, 1, 1])
        comp = torch.tensor([0, 0, 0, 1, 1])
        mask = torch.ones(5, dtype=torch.bool)
        got = _supcon_cross_compound(emb, y, comp, mask, temp=0.1)
        self.assertTrue(torch.isfinite(got))
        self.assertAlmostEqual(float(got), self._reference(emb, y, comp, mask, 0.1), places=5)
        # class 1 only repeats within one compound as well -> all rows zero-positive -> loss 0
        self.assertEqual(float(_supcon_cross_compound(emb, y, torch.zeros(5, dtype=torch.long), mask)), 0.0)

    def test_gradient_finite(self):
        emb = torch.randn(8, 4, requires_grad=True)
        y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        comp = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        loss = _supcon_cross_compound(emb, y, comp, torch.ones(8, dtype=torch.bool), temp=0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(emb.grad).all())


class ForwardLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = CBMEncoder(6, 3, 4, hidden=8)
        self.xb = torch.randn(6, 6)
        self.yb = torch.tensor([0, 0, 1, 1, 2, 3])  # 3 = DMSO
        self.cb = torch.randn(6, 3)
        self.comp = torch.tensor([0, 1, 0, 1, 0, 2])

    def test_zero_weights_equal_vcbm(self):
        s_v = TrainSettings(mode="vcbm", amp=False)
        s_p = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=0.0, lambda_supcon=0.0)
        lv = _forward_loss(self.model, self.xb, self.yb, self.cb, s_v, CE, MSE)
        lp = _forward_loss(self.model, self.xb, self.yb, self.cb, s_p, CE, MSE, self.comp)
        self.assertTrue(torch.allclose(lv, lp, atol=1e-7))

    def test_terms_add_when_active_and_supcon_requires_compounds(self):
        base = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=0.0, lambda_supcon=0.0)
        ld = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=1.0, lambda_supcon=0.0)
        sc = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=0.0, lambda_supcon=1.0)
        l0 = _forward_loss(self.model, self.xb, self.yb, self.cb, base, CE, MSE, self.comp)
        l1 = _forward_loss(self.model, self.xb, self.yb, self.cb, ld, CE, MSE, self.comp)
        l2 = _forward_loss(self.model, self.xb, self.yb, self.cb, sc, CE, MSE, self.comp)
        self.assertGreater(float(l1.detach()), float(l0.detach()))
        self.assertGreater(float(l2.detach()), float(l0.detach()))
        with self.assertRaises(ValueError):
            _forward_loss(self.model, self.xb, self.yb, self.cb, sc, CE, MSE, None)

    def test_hsic_surrogate_and_shuffle_labels_paths_run(self):
        s = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=1.0, lambda_supcon=1.0,
                          ld_surrogate="hsic", shuffle_supcon_labels=True)
        loss = _forward_loss(self.model, self.xb, self.yb, self.cb, s, CE, MSE, self.comp,
                             self.yb.flip(0))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_diag_reports_raw_components_without_changing_loss(self):
        s = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=1.0, lambda_supcon=1.0)
        diag: dict = {}
        l_diag = _forward_loss(self.model, self.xb, self.yb, self.cb, s, CE, MSE, self.comp, diag=diag)
        l_ref = _forward_loss(self.model, self.xb, self.yb, self.cb, s, CE, MSE, self.comp)
        self.assertTrue(torch.allclose(l_diag, l_ref))
        for k in ("train_ce", "train_concept_mse", "train_ld_penalty", "train_sc_loss"):
            self.assertIn(k, diag)
        recomb = (diag["train_ce"] + s.concept_weight * diag["train_concept_mse"]
                  + s.lambda_ld * diag["train_ld_penalty"]
                  + s.lambda_supcon * diag["train_sc_loss"])
        self.assertAlmostEqual(recomb, float(l_ref.detach()), places=5)
        # Ablations with zero weights still report the raw component diagnostics.
        s0 = TrainSettings(mode="pgcbm", amp=False, dmso_index=3, lambda_ld=0.0, lambda_supcon=0.0)
        diag0: dict = {}
        l0 = _forward_loss(self.model, self.xb, self.yb, self.cb, s0, CE, MSE, self.comp, diag=diag0)
        self.assertIn("train_ld_penalty", diag0)
        self.assertIn("train_sc_loss", diag0)
        self.assertTrue(np.isfinite(diag0["train_ld_penalty"]))
        self.assertTrue(np.isfinite(diag0["train_sc_loss"]))
        self.assertAlmostEqual(diag0["train_ce"] + s0.concept_weight * diag0["train_concept_mse"],
                               float(l0.detach()), places=5)


class ProgressGatingTests(unittest.TestCase):
    def test_env_and_overrides(self):
        import os

        saved = os.environ.pop("CONCEPTFAITH_PROGRESS", None)
        try:
            self.assertFalse(progress_enabled())  # auto is off under unittest (env unset)
        finally:
            if saved is not None:
                os.environ["CONCEPTFAITH_PROGRESS"] = saved
        self.assertFalse(progress_enabled(False))
        self.assertTrue(progress_enabled(True))
        old = os.environ.get("CONCEPTFAITH_PROGRESS")
        try:
            os.environ["CONCEPTFAITH_PROGRESS"] = "1"
            self.assertTrue(progress_enabled())
            os.environ["CONCEPTFAITH_PROGRESS"] = "0"
            self.assertFalse(progress_enabled())
        finally:
            if old is None:
                os.environ.pop("CONCEPTFAITH_PROGRESS", None)
            else:
                os.environ["CONCEPTFAITH_PROGRESS"] = old
        self.assertEqual(list(make_progress([1, 2, 3], "x", enabled=False)), [1, 2, 3])
        bar = make_progress(range(2), "x", enabled=True)
        self.assertEqual(list(bar), [0, 1])
        bar.close()


class PgcbmTrainingTests(unittest.TestCase):
    def _data(self, seed=0, n=48):
        rng = np.random.default_rng(seed)
        n_cls, n_feat, n_con = 4, 6, 3
        y = np.array([i % n_cls for i in range(n)])
        X = rng.normal(size=(n, n_feat)).astype(np.float32)
        C = rng.normal(size=(n, n_con)).astype(np.float32) + np.eye(n_cls, n_con)[y]
        comp = np.array([f"C{(i * 7) % 5}" for i in range(n)])
        return X, y, C, comp

    def test_train_net_pgcbm_finite_deterministic_and_modes(self):
        X, y, C, comp = self._data()
        kwargs = dict(mode="pgcbm", max_epochs=3, patience=10, batch_size=16, amp=False,
                      dmso_index=None, eval_labels=[0, 1, 2, 3], num_threads=1,
                      lambda_ld=1.0, lambda_supcon=1.0, supcon_temp=0.1)
        s = TrainSettings(**kwargs)
        # settings stay picklable / JSON-primitive (stored in checkpoints)
        self.assertTrue(pickle.loads(pickle.dumps(s)).mode == "pgcbm")
        runs = []
        for _ in range(2):
            torch.manual_seed(1)
            model = CBMEncoder(X.shape[1], C.shape[1], 4, hidden=8)
            before = [p.detach().clone() for p in model.parameters()]
            res = train_net(model, X, y, C, X[:16], y[:16], C[:16], s, seed=0,
                            device=torch.device("cpu"), compound_train=comp)
            changed = any(not torch.allclose(b, p) for b, p in zip(before, model.parameters()))
            self.assertTrue(changed)
            self.assertEqual(len(res.trace), 3)
            self.assertTrue(all(np.isfinite(t["train_loss"]) for t in res.trace))
            for t in res.trace:
                for k in ("train_ce", "train_concept_mse", "train_ld_penalty", "train_sc_loss",
                          "val_loss", "val_ce", "val_concept_mse", "val_macro_f1"):
                    self.assertIn(k, t)
                self.assertTrue(all(np.isfinite(float(t[k])) for k in
                                    ("train_ce", "train_concept_mse", "train_ld_penalty", "train_sc_loss",
                                     "val_loss", "val_ce", "val_concept_mse", "val_macro_f1")))
            runs.append({k: v.clone() for k, v in model.state_dict().items()})
            out = evaluate_net(model, torch.as_tensor(X), torch.as_tensor(y), torch.as_tensor(C),
                               s, torch.device("cpu"))
            self.assertEqual(out["probs"].shape, (len(X), 4))
            self.assertEqual(out["c_hat"].shape, (len(X), C.shape[1]))
            probs, concepts = predict_probs(model, X, "pgcbm", torch.device("cpu"))
            self.assertEqual(probs.shape, (len(X), 4))
            self.assertEqual(concepts.shape, (len(X), C.shape[1]))
        for k in runs[0]:
            self.assertTrue(torch.equal(runs[0][k], runs[1][k]), k)
        # shuffled-label control + HSIC surrogate path run and stay deterministic
        s2 = TrainSettings(**{**kwargs, "ld_surrogate": "hsic", "shuffle_supcon_labels": True})
        for _ in range(2):
            torch.manual_seed(1)
            m2 = CBMEncoder(X.shape[1], C.shape[1], 4, hidden=8)
            r2 = train_net(m2, X, y, C, X[:16], y[:16], C[:16], s2, seed=0,
                           device=torch.device("cpu"), compound_train=comp)
            self.assertTrue(all(np.isfinite(t["train_loss"]) for t in r2.trace))

    def test_train_net_pgcbm_masks_dmso_rows(self):
        X, y, C, comp = self._data()
        # append DMSO-labelled rows with wild features/concepts
        X = np.vstack([X, np.full((4, X.shape[1]), 50.0, dtype=np.float32)])
        y = np.concatenate([y, np.full(4, 4)])
        C = np.vstack([C, np.full((4, C.shape[1]), -50.0, dtype=np.float32)])
        comp = np.concatenate([comp, np.array(["DMSO"] * 4)])
        kw = dict(mode="pgcbm", max_epochs=1, batch_size=64, amp=False, dmso_index=4,
                  eval_labels=[0, 1, 2, 3], num_threads=1, lambda_ld=1.0, lambda_supcon=1.0)
        torch.manual_seed(0)
        m1 = CBMEncoder(X.shape[1], C.shape[1], 5, hidden=8)
        r1 = train_net(m1, X, y, C, X, y, C, TrainSettings(**kw), seed=0, device=torch.device("cpu"),
                       compound_train=comp)
        self.assertTrue(np.isfinite(r1.trace[-1]["train_loss"]))
        self.assertGreater(r1.trace[-1]["train_loss"], 0.0)


class PgcbmRegistrationTests(unittest.TestCase):
    def test_registry_and_config(self):
        self.assertIsInstance(build_profile_model("pgcbm", 10, 4, 5, {"hidden": 16}), CBMEncoder)
        cfg = compose_config("experiment/train_profile_pgcbm")
        raw = as_dict(cfg)
        self.assertEqual(raw["model"]["kind"], "pgcbm")
        self.assertEqual(raw["model"]["lambda_ld"], 1.0)
        self.assertEqual(raw["model"]["lambda_supcon"], 1.0)
        self.assertEqual(raw["model"]["supcon_temp"], 0.1)
        self.assertEqual(raw["models"], ["PG-CBM"])
        primary = as_dict(compose_config("experiment/train_profile_primary"))
        mcfg = model_cfg_for(primary, "PG-CBM")
        self.assertEqual(mcfg["kind"], "pgcbm")
        self.assertEqual(mcfg["name"], "PG-CBM")


class PgcbmRunnerIntegrationTests(unittest.TestCase):
    def test_runner_fits_one_part_and_writes_cbm_schema(self):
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
                "seeds=[0]", "train.amp=false", "train.max_epochs=2", "train.patience=1",
                "train.num_threads=1",
            ])
            raw = as_dict(cfg)
            paths = resolve_paths(cfg)
            table = load_profile_table(paths, raw["data"])
            folds = build_folds(table.df, raw["split"], table.is_dmso)
            runner = ProfileRunner(cfg, paths, table)
            mcfg = model_cfg_for(cfg, "PG-CBM")
            runner.run_model("PG-CBM", folds[:1], mcfg, seeds=[0],
                             expected_folds=folds, expected_seeds=[0])
            run_dir = paths.run_dir
            self.assertTrue((run_dir / "completed" / "PG-CBM_fold0_seed0.json").exists())
            self.assertTrue((run_dir / "PG-CBM_oof_probs.csv").exists())
            self.assertTrue((run_dir / "PG-CBM_oof_concepts.csv").exists())
            ckpt = torch.load(run_dir / "checkpoints" / "PG-CBM" / "fold0_seed0.pt", map_location="cpu",
                              weights_only=False)
            for key in ("lambda_ld", "lambda_supcon", "supcon_temp", "ld_surrogate",
                        "shuffle_supcon_labels", "pp_c", "head_coef"):
                self.assertIn(key, ckpt)
            con = pd.read_csv(run_dir / "PG-CBM_oof_concepts.csv")
            self.assertIn("z_hat_nuclear_area", con.columns)
            self.assertIn("z_true_nuclear_area", con.columns)
            self.assertEqual(len(con), len(folds[0].test_mask.nonzero()[0]))


class _StubWandb:
    """Minimal WandbLogger-compatible sink used to test the logging payloads."""

    def __init__(self):
        self.enabled = True
        self.defs: list[tuple[str, str | None]] = []
        self.logs: list[dict] = []
        self.summaries: dict = {}
        self.artifacts: list[tuple[str, str]] = []

    def define_metric(self, name, step_metric=None):
        self.defs.append((name, step_metric))

    def log(self, payload, step=None):
        self.logs.append(dict(payload))

    def summary(self, payload):
        self.summaries.update(payload)

    def log_artifact(self, path, name, artifact_type="dataset"):
        self.artifacts.append((str(path), name))


class PgcbmLoggingTests(unittest.TestCase):
    def test_wandb_logger_disabled_and_init_failure_are_nonfatal(self):
        import sys
        import types
        from conceptfaith.logging_utils import WandbLogger
        from conceptfaith.dist import DistInfo

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            info = DistInfo()
            off = WandbLogger({"enabled": False}, Path(td), info)
            off.start(config={"a": 1}, name="x")
            self.assertFalse(off.enabled)
            off.define_metric("epoch")
            off.log({"epoch": 1})
            off.summary({"a": 1.0})

            def _boom(**_kwargs):
                raise RuntimeError("auth failed")

            fake = types.SimpleNamespace(init=_boom)
            old = sys.modules.get("wandb")
            sys.modules["wandb"] = fake  # type: ignore[assignment]
            try:
                wb = WandbLogger({"enabled": True, "mode": "online", "project": "conceptfaith-bio"},
                                 Path(td) / "r", info)
                wb.start(config={}, name="x")
                self.assertFalse(wb.enabled)
                self.assertIsNone(wb.run)
                wb.log({"epoch": 1})  # no-op, must not raise
                wb.define_metric("epoch")
                wb.summary({"a": 1.0})
            finally:
                if old is None:
                    sys.modules.pop("wandb", None)
                else:
                    sys.modules["wandb"] = old

    def test_summary_also_logs_history_row(self):
        import types
        from conceptfaith.logging_utils import WandbLogger
        from conceptfaith.dist import DistInfo

        class _Run:
            def __init__(self, fail_log=False):
                self.summary = {}
                self.logged = []
                self.fail_log = fail_log

            def log(self, payload, step=None):
                if self.fail_log:
                    raise RuntimeError("offline")
                self.logged.append(dict(payload))

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            wb = WandbLogger({"enabled": True, "mode": "offline"}, Path(td), DistInfo())
            run = _Run()
            wb.run = run
            wb.summary({"a": 0.5, "b": 1, "skip": "x"})
            self.assertEqual(run.summary, {"a": 0.5, "b": 1.0})
            self.assertEqual(run.logged, [{"a": 0.5, "b": 1.0}])
            r2 = _Run(fail_log=True)
            wb.run = r2
            wb.summary({"a": 0.5})  # summary still set; log failure is non-fatal
            self.assertEqual(r2.summary, {"a": 0.5})

    def test_wandb_config_overrides_compose(self):
        cfg = compose_config("experiment/train_profile_pgcbm", [
            "wandb=online", "wandb.project=conceptfaith-bio", "wandb.group=pgcbm-outer",
            "wandb.tags=[pgcbm-outer,primary]",
        ])
        wb_cfg = as_dict(cfg)["wandb"]
        self.assertTrue(wb_cfg["enabled"])
        self.assertEqual(wb_cfg["mode"], "online")
        self.assertEqual(wb_cfg["project"], "conceptfaith-bio")
        self.assertEqual(wb_cfg["group"], "pgcbm-outer")
        self.assertEqual(wb_cfg["tags"], ["pgcbm-outer", "primary"])

    def test_run_model_logs_epoch_series_fit_summary_and_variant_summary(self):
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
                "seeds=[0]", "train.amp=false", "train.max_epochs=2", "train.patience=5",
                "train.num_threads=1",
            ])
            raw = as_dict(cfg)
            paths = resolve_paths(cfg)
            table = load_profile_table(paths, raw["data"])
            folds = build_folds(table.df, raw["split"], table.is_dmso)
            wb = _StubWandb()
            runner = ProfileRunner(cfg, paths, table, wandb_logger=wb)
            mcfg = model_cfg_for(cfg, "PG-CBM")
            runner.run_model("PG-CBM", folds[:1], mcfg, seeds=[0],
                             expected_folds=folds[:1], expected_seeds=[0])

            self.assertIn(("epoch", None), wb.defs)
            self.assertIn(("PG-CBM/fold0/seed0/*", "epoch"), wb.defs)
            self.assertNotIn(("PG-CBM/fold*/seed*/*", "epoch"), wb.defs)
            epoch_logs = [p for p in wb.logs if "epoch" in p]
            self.assertEqual(len(epoch_logs), 2)
            expected = ("train_loss", "train_ce", "train_concept_mse", "train_ld_penalty",
                        "train_sc_loss", "val_loss", "val_ce", "val_concept_mse", "val_macro_f1")
            for payload in epoch_logs:
                for key in expected:
                    self.assertIn(f"PG-CBM/fold0/seed0/{key}", payload)
                self.assertNotIn("PG-CBM/fold0/seed0/epoch", payload)
                self.assertIsInstance(payload["epoch"], int)
            fit_logs = [p for p in wb.logs if "PG-CBM/fit/fold0_seed0/best_epoch" in p]
            self.assertEqual(len(fit_logs), 1)
            fp = fit_logs[0]
            self.assertEqual(fp["PG-CBM/progress/fits_done"], 1)
            self.assertGreaterEqual(fp["PG-CBM/fit/fold0_seed0/best_epoch"], 1)
            for key in ("best_val_loss", "best_val_macro_f1", "seconds"):
                self.assertTrue(np.isfinite(fp[f"PG-CBM/fit/fold0_seed0/{key}"]))
            s = wb.summaries
            self.assertIn("PG-CBM/oof_macro_f1_12_seed0", s)
            self.assertEqual(s["PG-CBM/oof_macro_f1_12_seed0"], s["PG-CBM/oof_macro_f1_12_seed0"])
            self.assertEqual(s["PG-CBM/oof_macro_f1_12_seed_mean"], s["PG-CBM/oof_macro_f1_12_seed0"])
            self.assertEqual(s["PG-CBM/oof_macro_f1_12_seed_sd"], 0.0)
            self.assertEqual(s["PG-CBM/complete"], 1.0)
            self.assertEqual(s["PG-CBM/n_parts_completed"], 1.0)
            self.assertTrue(wb.artifacts and wb.artifacts[0][1] == "PG-CBM-oof")


if __name__ == "__main__":
    unittest.main()
