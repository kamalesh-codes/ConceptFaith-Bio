"""Tests for the JUMP-MOA v2.2 audit data module and run-script helpers.

Covers:
* ``scripts/jump_moa_data.py`` — task shapes, label/fold structure, concept
  formulas on raw profiles, secondary conditions and the random 2-fold arm.
* ``scripts/run_jump_moa_pgcbm.py`` — settings, macro-F1 helper, fold arrays
  and an end-to-end synthetic ``compute_arm_metrics`` check.
"""
from __future__ import annotations

import os

# Keep the local synthetic probe single-threaded (no heavy local compute).
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import jump_moa_data as J  # noqa: E402

_run_spec = importlib.util.spec_from_file_location(
    "run_jump_moa_pgcbm", SCRIPTS / "run_jump_moa_pgcbm.py")
A = importlib.util.module_from_spec(_run_spec)
assert _run_spec.loader is not None
_run_spec.loader.exec_module(A)

_COND_CACHE: dict[str, dict] = {}


def _get_cond(name: str) -> dict:
    if name not in _COND_CACHE:
        _COND_CACHE[name] = J.build_condition(name)
    return _COND_CACHE[name]


def _synthetic_oof() -> pd.DataFrame:
    """344 treated wells (43 classes x 8 wells), 2 seeds, 2 models, 3 concepts.

    vCBM residuals carry a class-specific signal (+ noise) -> high Lambda;
    PG-CBM residuals are pure noise -> near-chance Lambda.
    """
    rng = np.random.default_rng(20261226)
    n_classes = 43
    concepts = ["a", "b", "c"]
    deltas = rng.normal(0.0, 3.0, size=(n_classes, len(concepts)))

    n_wells = 0
    meta = []
    for c in range(n_classes):
        for j in range(2):
            comp = f"c{c:02d}{'a' if j == 0 else 'b'}"
            fold = 2 * c + j
            for _w in range(4):
                meta.append({
                    "well": f"w{n_wells:03d}",
                    "compound": comp,
                    "y_true_idx": c,
                    "fold": fold,
                    "probe_fold": (c + 2 * j) % 4,
                })
                n_wells += 1
    assert n_wells == 344
    meta_df = pd.DataFrame(meta)
    z_true = rng.normal(size=(n_wells, len(concepts)))

    rows = []
    for model in ("vCBM", "PG-CBM"):
        for seed in (0, 1):
            for i in range(n_wells):
                if model == "vCBM":
                    resid = deltas[int(meta_df.loc[i, "y_true_idx"])] + rng.normal(
                        0.0, 0.2, size=len(concepts))
                else:
                    resid = rng.normal(0.0, 1.0, size=len(concepts))
                y = int(meta_df.loc[i, "y_true_idx"])
                if model == "vCBM":
                    pred = y
                else:
                    pred = y if (i % 20) != 0 else (y + 1) % n_classes
                row = {
                    "model": model,
                    "seed": seed,
                    "well": meta_df.loc[i, "well"],
                    "compound": meta_df.loc[i, "compound"],
                    "y_true_idx": y,
                    "fold": int(meta_df.loc[i, "fold"]),
                    "probe_fold": int(meta_df.loc[i, "probe_fold"]),
                    "pred_idx": pred,
                }
                for j, cn in enumerate(concepts):
                    row[f"z_hat_{cn}"] = float(z_true[i, j] + resid[j])
                    row[f"z_true_{cn}"] = float(z_true[i, j])
                rows.append(row)
    return pd.DataFrame(rows)


class TestJumpData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary = _get_cond("primary")
        cls.conds = {
            name: _get_cond(name)
            for name in ("sec_nikon", "sec_pe", "sec_moldev", "sec_us")
        }

    def test_primary_shapes(self):
        p = self.primary
        self.assertEqual(p["n_wells"], 368)
        self.assertEqual(p["n_treated_wells"], 344)
        self.assertEqual(p["n_dmso_wells"], 24)
        self.assertEqual(p["n_compounds"], 86)
        self.assertEqual(p["n_treated_classes"], 43)
        self.assertEqual(p["n_classes"], 44)
        self.assertEqual(p["dmso_index"], 43)
        self.assertEqual(len(p["concepts"]), 17)
        self.assertEqual(len(p["feature_cols"]), 386)
        self.assertEqual(p["X"].shape, (368, len(p["feature_cols"])))
        self.assertEqual(p["C"].shape, (368, 17))
        self.assertTrue(np.isfinite(p["X"]).all())
        self.assertTrue(np.isfinite(p["C"]).all())

    def test_label_structure(self):
        p = self.primary
        t = p["table"]
        treated = t.loc[~t["is_dmso"]]
        self.assertEqual(treated["moa"].nunique(), 43)
        self.assertTrue((treated.groupby("moa").size() == 8).all())
        self.assertEqual(treated["compound"].nunique(), 86)
        self.assertTrue((treated.groupby("compound").size() == 4).all())

        dmso = t.loc[t["is_dmso"]]
        self.assertEqual(len(dmso), 24)
        self.assertTrue((dmso["compound"] == J.DMSO).all())
        self.assertTrue((dmso["y_true_idx"] == 43).all())

        np.testing.assert_array_equal(p["y"], t["y_true_idx"].to_numpy())

    def test_loco_folds(self):
        p = self.primary
        fold = p["fold"]
        is_dmso = p["table"]["is_dmso"].to_numpy(dtype=bool)
        self.assertEqual(sorted(set(fold[fold >= 0].tolist())), list(range(86)))
        self.assertTrue((fold[is_dmso] == -1).all())
        for k in range(86):
            m = fold == k
            self.assertEqual(int(m.sum()), 4)
            self.assertTrue(bool((~is_dmso[m]).all()))
            self.assertEqual(int(p["table"].loc[m, "compound"].nunique()), 1)
        per_comp = p["table"].loc[~is_dmso].groupby("compound")["fold"].nunique()
        self.assertTrue((per_comp == 1).all())

    def test_probe_folds(self):
        p = self.primary
        pf = p["probe_fold"]
        t = p["table"]
        is_dmso = t["is_dmso"].to_numpy(dtype=bool)
        self.assertTrue((pf[is_dmso] == -1).all())
        self.assertEqual(set(pf[~is_dmso].tolist()), {0, 1, 2, 3})
        per_comp = t.loc[~is_dmso].groupby("compound")["probe_fold"].nunique()
        self.assertTrue((per_comp == 1).all())
        for k in range(4):
            train = t.loc[(~t["is_dmso"]) & (pf != k)]
            self.assertEqual(train["moa"].nunique(), 43)

    def test_concept_formulas(self):
        p = self.primary
        raw = pd.read_csv(J.DATA / J.CONDITIONS["primary"]["normalized"])
        raw = raw.set_index("Metadata_Well")
        spec = {item["concept"]: item for item in J.load_concept_spec()}
        wells = p["table"]["well"].astype(str).tolist()
        rng = np.random.default_rng(20261226)
        idx = rng.choice(len(wells), size=3, replace=False)
        for cname in ("nuclear_area", "nuclear_to_cell_area_ratio"):
            cols = spec[cname]["columns"]
            sub = raw.loc[[wells[i] for i in idx], cols].astype(float)
            if len(cols) == 2:
                manual = (sub[cols[0]] / sub[cols[1]]).to_numpy()
            else:
                manual = sub[cols[0]].to_numpy()
            j = p["concepts"].index(cname)
            np.testing.assert_allclose(p["C"][idx, j], manual, rtol=1e-12, atol=0.0)

    def test_secondary_conditions(self):
        expected_n_features = {
            "sec_nikon": 399,
            "sec_pe": 542,
            "sec_moldev": 430,
            "sec_us": 401,
        }
        expected_absent = {
            "sec_nikon": {"rna_mean_intensity", "rna_texture_contrast"},
            "sec_pe": {"agp_mean_intensity", "cortical_agp_index"},
            "sec_moldev": {"agp_mean_intensity", "cortical_agp_index"},
            "sec_us": set(),
        }
        expected_n_concepts = {
            "sec_nikon": 15,
            "sec_pe": 15,
            "sec_moldev": 15,
            "sec_us": 17,
        }
        all_concepts = {item["concept"] for item in J.load_concept_spec()}
        for name, cond in self.conds.items():
            with self.subTest(condition=name):
                self.assertEqual(cond["n_wells"], 368)
                self.assertEqual(cond["n_treated_wells"], 344)
                self.assertEqual(cond["n_treated_classes"], 43)
                self.assertEqual(len(cond["concepts"]), expected_n_concepts[name])
                self.assertEqual(
                    all_concepts - set(cond["concepts"]), expected_absent[name])
                self.assertEqual(
                    len(cond["feature_cols"]), expected_n_features[name])
                self.assertEqual(
                    cond["X"].shape, (368, len(cond["feature_cols"])))
                self.assertTrue(np.isfinite(cond["X"]).all())
                self.assertTrue(np.isfinite(cond["C"]).all())
                self.assertTrue(
                    np.array_equal(cond["fold"], self.primary["fold"]))

    def test_random_split_folds(self):
        f1 = J.random_split_folds(368, n_folds=2, seed=20261221)
        f2 = J.random_split_folds(368, n_folds=2, seed=20261221)
        np.testing.assert_array_equal(f1, f2)
        self.assertEqual(set(f1.tolist()), {0, 1})
        self.assertEqual(np.bincount(f1).tolist(), [184, 184])
        self.assertFalse(np.array_equal(f1, np.arange(368) % 2))


class TestJumpRunHelpers(unittest.TestCase):
    def test_make_settings(self):
        cw = np.ones(44)
        pg = A.make_settings(
            {"mode": "pgcbm", "lambda_ld": 1.0, "lambda_supcon": 0.1},
            cw, 43, 44)
        self.assertEqual(pg.lambda_ld, 1.0)
        self.assertAlmostEqual(pg.lambda_supcon, 0.1)
        self.assertEqual(pg.mode, "pgcbm")
        self.assertEqual(pg.dmso_index, 43)
        self.assertEqual(pg.eval_labels, list(range(43)))
        self.assertEqual(pg.metric, "ce")
        self.assertIs(pg.class_weight, cw)
        self.assertFalse(pg.shuffle_supcon_labels)
        self.assertEqual(pg.max_epochs, 200)
        self.assertEqual(pg.patience, 25)
        self.assertEqual(pg.num_threads, 4)

        vc = A.make_settings(
            {"mode": "vcbm", "lambda_ld": 0.0, "lambda_supcon": 0.0},
            cw, 43, 44)
        self.assertEqual(vc.lambda_ld, 0.0)
        self.assertEqual(vc.lambda_supcon, 0.0)
        self.assertEqual(vc.mode, "vcbm")

    def test_macro_f1_from_pred(self):
        y = np.array([0] * 4 + [1] * 4 + [2] * 4)
        perfect = y.copy()
        self.assertAlmostEqual(A.macro_f1_from_pred(y, perfect), 1.0)

        pred = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 0, 0, 1])
        expected = f1_score(
            y, pred, labels=np.unique(y), average="macro", zero_division=0)
        self.assertAlmostEqual(A.macro_f1_from_pred(y, pred), float(expected))

        # Classes absent from y are ignored (two-class y, predictions all 0).
        y2 = np.array([0] * 4 + [1] * 4)
        pred2 = np.zeros(8, dtype=int)
        expected2 = f1_score(
            y2, pred2, labels=np.unique(y2), average="macro", zero_division=0)
        self.assertAlmostEqual(A.macro_f1_from_pred(y2, pred2), float(expected2))

        # Prediction labels not present in y are not turned into extra classes.
        pred3 = np.array([0] * 4 + [7] * 4)
        expected3 = f1_score(
            y2, pred3, labels=np.unique(y2), average="macro", zero_division=0)
        self.assertAlmostEqual(A.macro_f1_from_pred(y2, pred3), float(expected3))

    def test_fold_array(self):
        p = _get_cond("primary")
        np.testing.assert_array_equal(A.fold_array(p, "loco"), p["fold"])
        rand = A.fold_array(p, "random")
        self.assertEqual(len(rand), 368)
        self.assertEqual(set(np.unique(rand).tolist()), {0, 1})
        self.assertEqual(np.bincount(rand).tolist(), [184, 184])
        with self.assertRaises(ValueError):
            A.fold_array(p, "bogus")


class TestComputeArmMetrics(unittest.TestCase):
    # Small synthetic settings so the whole local module stays fast (<30 s, 1 thread).
    N_BOOT = 2
    N_PERM = 2

    @classmethod
    def setUpClass(cls):
        cls.oof = _synthetic_oof()
        kwargs = dict(
            n_classes=43, n_compounds=86, n_wells=344,
            n_boot=cls.N_BOOT, n_perm=cls.N_PERM, n_jobs=1,
        )
        cls.res1 = A.compute_arm_metrics(
            "primary", "primary", "loco", cls.oof, **kwargs)
        cls.res2 = A.compute_arm_metrics(
            "primary", "primary", "loco", cls.oof, **kwargs)

    def test_result_structure_and_nulls(self):
        res = self.res1
        required = {
            "arm", "condition", "split", "n_wells", "n_compounds",
            "n_classes", "seeds", "models", "config", "per_model",
            "paired_delta_lambda", "paired_delta_macro_f1",
            "replication_supported", "decision_rule",
        }
        self.assertTrue(required.issubset(res.keys()))
        self.assertEqual(res["arm"], "primary")
        self.assertEqual(res["condition"], "primary")
        self.assertEqual(res["split"], "loco")
        self.assertEqual(res["n_wells"], 344)
        self.assertEqual(res["n_compounds"], 86)
        self.assertEqual(res["n_classes"], 43)
        self.assertEqual(res["seeds"], [0, 1])
        self.assertIn("vCBM", res["models"])
        self.assertIn("PG-CBM", res["models"])
        self.assertEqual(res["config"]["n_boot"], self.N_BOOT)
        self.assertEqual(res["config"]["n_perm"], self.N_PERM)
        self.assertIsInstance(res["replication_supported"], bool)

        pm = res["per_model"]
        self.assertEqual(set(pm.keys()), {"vCBM", "PG-CBM"})
        base_keys = {
            "lambda_point_seeds", "lambda_mean", "lambda_sd",
            "null_macro_auroc_mean", "null_macro_auroc_sd", "null_q95",
            "p_perm", "leakage_present", "bootstrap_lambda",
            "macro_f1_seeds", "macro_f1_mean", "macro_f1_sd",
            "accuracy_seeds", "accuracy_mean",
            "concept_r2_mean", "concept_r2",
        }
        for model, blk in pm.items():
            with self.subTest(model=model):
                self.assertTrue(base_keys.issubset(blk.keys()))
                boot = blk["bootstrap_lambda"]
                self.assertTrue(np.isfinite(blk["null_macro_auroc_mean"]))
                self.assertTrue(np.isfinite(blk["null_macro_auroc_sd"]))
                self.assertEqual(len(blk["lambda_point_seeds"]), 2)
                self.assertTrue(np.isfinite(blk["null_q95"]))
                self.assertGreaterEqual(blk["p_perm"], 0.0)
                self.assertLessEqual(blk["p_perm"], 1.0)
                self.assertIsInstance(blk["leakage_present"], bool)
                self.assertEqual(len(blk["macro_f1_seeds"]), 2)
                self.assertEqual(len(blk["accuracy_seeds"]), 2)
                self.assertEqual(set(blk["concept_r2"].keys()), {"a", "b", "c"})
                # Bootstrap Lambda draws and CI.
                self.assertEqual(
                    len(boot["draws"]), self.N_BOOT)
                self.assertEqual(boot["n_boot"], self.N_BOOT)
                ci = boot["ci95"]
                self.assertEqual(len(ci), 2)
                self.assertTrue(all(isinstance(v, float) for v in ci))
                self.assertTrue(all(np.isfinite(ci)))
                self.assertLessEqual(ci[0], ci[1])

    def test_leakage_signal_separation(self):
        pm = self.res1["per_model"]
        lam_v = pm["vCBM"]["lambda_mean"]
        lam_pg = pm["PG-CBM"]["lambda_mean"]
        self.assertGreater(lam_v, 0.8)
        self.assertLess(lam_pg, 0.8)
        self.assertGreater(lam_v, lam_pg + 0.15)
        self.assertGreater(pm["vCBM"]["p_perm"], 0.0)

        pdl = self.res1["paired_delta_lambda"]
        self.assertAlmostEqual(
            pdl["delta_lambda_point"], lam_pg - lam_v, places=8)
        self.assertTrue(np.isfinite(pdl["delta_boot_mean"]))
        self.assertTrue(np.isfinite(pdl["delta_boot_sd"]))
        self.assertIsInstance(pdl["ci_upper_lt_zero"], bool)
        self.assertIsInstance(pdl["ci_excludes_zero"], bool)
        self.assertEqual(len(pdl["ci95"]), 2)
        self.assertTrue(all(np.isfinite(pdl["ci95"])))

        pdf = self.res1["paired_delta_macro_f1"]
        self.assertAlmostEqual(pdf["non_inferiority_margin"], -0.03)
        self.assertIsInstance(pdf["non_inferior_ci_lower_ge_margin"], bool)
        self.assertTrue(np.isfinite(pdf["delta_macro_f1_point"]))
        b = pdf["bootstrap"]
        self.assertEqual(b["n_boot"], self.N_BOOT)
        self.assertEqual(b["seed"], A.BOOT_SEED)
        self.assertTrue(np.isfinite(b["mean"]))
        self.assertTrue(np.isfinite(b["sd"]))
        self.assertEqual(len(b["ci95"]), 2)
        self.assertTrue(all(np.isfinite(b["ci95"])))

    def test_determinism(self):
        for model in ("vCBM", "PG-CBM"):
            b1 = self.res1["per_model"][model]
            b2 = self.res2["per_model"][model]
            self.assertEqual(b1["lambda_mean"], b2["lambda_mean"])
            self.assertEqual(
                b1["bootstrap_lambda"]["mean"], b2["bootstrap_lambda"]["mean"])
            self.assertEqual(
                b1["bootstrap_lambda"]["draws"], b2["bootstrap_lambda"]["draws"])
            self.assertEqual(b1["p_perm"], b2["p_perm"])
        self.assertEqual(
            self.res1["paired_delta_lambda"]["delta_boot_mean"],
            self.res2["paired_delta_lambda"]["delta_boot_mean"])


class TestJumpMonitor(unittest.TestCase):
    """W&B monitor is optional: no-op when disabled, never raises, logs keys."""

    _PER_MODEL = {
        "vCBM": {"lambda_mean": 0.5, "lambda_sd": 0.01, "null_q95": 0.52,
                 "p_perm": 0.4, "macro_f1_mean": 0.2, "accuracy_mean": 0.25,
                 "bootstrap_ci95": [0.45, 0.55]},
    }
    _BLOCK = {
        "per_model": _PER_MODEL,
        "paired_delta_lambda": {"delta_lambda_point": -0.1, "ci95": [-0.2, -0.02]},
        "paired_delta_macro_f1": {"delta_macro_f1_point": 0.0,
                                  "bootstrap": {"ci95": [-0.02, 0.02]}},
        "replication_supported": False,
    }

    def _exercise(self, m):
        m.fit(arm="primary", model="vCBM", fold=0, seed=0, best_epoch=3,
              val_loss=1.0, seconds=0.1, n_train=364, n_test=4)
        m.metric_event("primary", "lambda_point",
                       {"model": "vCBM", "seed": 0, "value": 0.5})
        m.metric_event("primary", "permutation_null",
                       {"model": "vCBM", "seed": 0, "mean": 0.5})
        m.metric_event("primary", "bootstrap",
                       {"model": "vCBM", "mean": 0.5, "ci95": [0.4, 0.6]})
        m.metric_event("primary", "f1_bootstrap", {"done": 10, "total": 100})
        m.arm_metrics("primary", self._BLOCK)
        m.stage("run_end")
        m.finish()

    def test_disabled_is_noop(self):
        import jump_moa_monitor as MON

        m = MON.JumpMonitor(enabled=False)
        self._exercise(m)
        self.assertFalse(m.enabled)
        self.assertIsNone(m._wandb)
        self.assertFalse(m.status()["enabled"])

    def test_enabled_logs_payloads_via_fake_wandb(self):
        import jump_moa_monitor as MON

        ev: list[tuple[str, dict]] = []
        finished: list[bool] = []

        class _FakeWandb:
            @staticmethod
            def init(**kwargs):
                ev.append(("init", dict(kwargs)))
                return object()

            @staticmethod
            def log(payload):
                ev.append(("log", dict(payload)))

            @staticmethod
            def finish():
                finished.append(True)

        prev = sys.modules.get("wandb")
        sys.modules["wandb"] = _FakeWandb
        try:
            m = MON.JumpMonitor(enabled=True, project="p", group="g", name="n")
            self._exercise(m)
        finally:
            if prev is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = prev
        kinds = [k for k, _ in ev]
        self.assertEqual(kinds[0], "init")
        self.assertEqual(ev[0][1]["project"], "p")
        self.assertEqual(ev[0][1]["group"], "g")
        keys = set().union(*[set(p) for k, p in ev if k == "log"])
        for want in ("fit/total", "fit/primary/vCBM/inner_val_loss",
                     "metrics/primary/vCBM/lambda_point_seed0",
                     "metrics/primary/vCBM/bootstrap_ci_low",
                     "metrics/f1_bootstrap_done", "metrics/primary/vCBM/lambda_mean",
                     "metrics/primary/delta_lambda", "stage/run_end"):
            self.assertIn(want, keys)
        self.assertEqual(len(finished), 1)

    def test_init_and_log_failures_degrade_to_noop(self):
        import jump_moa_monitor as MON

        class _BadInit:
            @staticmethod
            def init(**kwargs):
                raise RuntimeError("no key")

        class _BadLog:
            @staticmethod
            def init(**kwargs):
                return object()

            @staticmethod
            def log(payload):
                raise RuntimeError("network down")

            @staticmethod
            def finish():
                return None

        for fake, needle in ((_BadInit, "no key"), (_BadLog, "network down")):
            prev = sys.modules.get("wandb")
            sys.modules["wandb"] = fake
            try:
                m = MON.JumpMonitor(enabled=True, project="p", group="g", name="n")
                self._exercise(m)  # must not raise
                st = m.status()
            finally:
                if prev is None:
                    sys.modules.pop("wandb", None)
                else:
                    sys.modules["wandb"] = prev
            self.assertFalse(m.enabled)
            self.assertIn(needle, (st["init_error"] or "") + (st["log_error"] or ""))


if __name__ == "__main__":
    unittest.main()
