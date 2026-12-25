"""Tests for the pre-registered H1 leakage metric Λ (``audit/leakage.py``)."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from conceptfaith.audit import leakage as L

ROOT = Path(__file__).resolve().parents[1]


def _synthetic(n=120, d=4, k=12, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    X = rng.normal(size=(n, d))
    fold = rng.integers(0, 4, size=n)
    comp = np.array([f"c{i % 20}" for i in range(n)])
    return X, y, fold, comp


class TestMacroAurocAndProbe(unittest.TestCase):
    def test_macro_auroc_matches_sklearn(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 12, size=150)
        P = rng.dirichlet(np.ones(12), size=150)
        ref = roc_auc_score(
            y, P, labels=list(range(12)), multi_class="ovr", average="macro"
        )
        self.assertAlmostEqual(L.macro_auroc(y, P), ref, places=10)

    def test_macro_auroc_skips_absent_class(self):
        y = np.array([0, 0, 1, 1, 1])
        P = np.zeros((5, 3))
        P[:, 0] = [0.9, 0.8, 0.2, 0.1, 0.3]
        P[:, 1] = 1.0 - P[:, 0]
        auc = L.macro_auroc(y, P, n_classes=3)
        ref = roc_auc_score(y, P[:, 1])
        self.assertAlmostEqual(auc, ref, places=10)

    def test_macro_f1_proba(self):
        y = np.array([0, 1, 2, 2])
        P = np.array(
            [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4]]
        )
        self.assertAlmostEqual(
            L.macro_f1_proba(y, P, n_classes=3),
            f1_score(y, P.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0),
            places=12,
        )

    def test_padded_proba_maps_missing_classes(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 3))
        y = rng.integers(0, 3, size=40)  # class 2 absent? ensure only 0/1 present
        y = np.where(y == 2, 0, y)
        clf = L.fit_probe(X, y)
        P = L.padded_proba(clf, X, n_classes=5)
        self.assertEqual(P.shape, (40, 5))
        self.assertTrue(np.all(P[:, 2:] == 0))
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))

    def test_probe_cv_crossfit_holds_out_fold_labels(self):
        # Predictions for fold 0 must not depend on fold-0 labels (probe is fit on
        # the other folds only), provided classes remain present in training.
        X, y, fold, _ = _synthetic(n=240, seed=3)
        y = np.asarray(y)
        y2 = y.copy()
        m = fold == 0
        # relabel fold-0 rows among labels already present elsewhere
        uniq, counts = np.unique(y[~m], return_counts=True)
        present = uniq[counts > 2]
        y2[m] = present[0]
        P1 = L.probe_cv_oof(X, y, fold)
        P2 = L.probe_cv_oof(X, y2, fold)
        self.assertTrue(np.allclose(P1[m], P2[m]))
        self.assertFalse(np.allclose(P1[~m], P2[~m]))

    def test_probe_cv_deterministic(self):
        X, y, fold, _ = _synthetic(n=200, seed=4)
        P1 = L.probe_cv_oof(X, y, fold)
        P2 = L.probe_cv_oof(X, y, fold)
        self.assertTrue(np.array_equal(P1, P2))

    def test_lambda_metrics_keys(self):
        X, y, fold, _ = _synthetic(n=200, seed=5)
        out = L.lambda_metrics(X, y, fold)
        self.assertEqual(set(out), {"lambda_auroc", "probe_macro_f1", "probe_proba"})
        self.assertEqual(out["probe_proba"].shape, (200, 12))
        self.assertGreaterEqual(out["lambda_auroc"], 0.0)
        self.assertLessEqual(out["lambda_auroc"], 1.0)


class TestResidualFrame(unittest.TestCase):
    def test_extract_filters_seed_and_dmso(self):
        n = 6
        df = pd.DataFrame(
            {
                "seed": [0, 0, 0, 1, 1, 1],
                "moa": ["A", "B", "DMSO", "A", "B", "C"],
                "fold": [0, 1, 2, 0, 1, 2],
                "y_true_idx": [0, 1, 11, 0, 1, 2],
                "compound": ["c1", "c2", "DMSO", "c1", "c2", "c3"],
                "concentration": [1.0, 2.0, 0.0, 1.0, 2.0, 3.0],
                "z_hat_ca": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "z_hat_cb": [0.5, 0.6, 7.0, 0.1, 0.2, 0.3],
                "z_true_ca": [0.2, 1.0, 2.0, 3.0, 4.0, 5.0],
                "z_true_cb": [0.0, 0.6, 6.0, 0.0, 0.1, 0.2],
            }
        )
        fr = L.oof_residual_frame(df, ["ca", "cb"], seed=0)
        self.assertEqual(fr["n"], 2)
        np.testing.assert_allclose(fr["resid"], [[0.8, 0.5], [1.0, 0.0]])
        np.testing.assert_array_equal(fr["y"], [0, 1])
        np.testing.assert_array_equal(fr["fold"], [0, 1])
        np.testing.assert_array_equal(fr["compound"], ["c1", "c2"])
        np.testing.assert_allclose(fr["concentration"], [1.0, 2.0])
        np.testing.assert_array_equal(fr["moa"], ["A", "B"])

    def test_extract_no_seed_column(self):
        df = pd.DataFrame(
            {
                "fold": [0, 1],
                "y_true_idx": [0, 1],
                "z_hat_ca": [1.0, 2.0],
                "z_true_ca": [0.0, 1.0],
            }
        )
        fr = L.oof_residual_frame(df, ["ca"])
        self.assertEqual(fr["n"], 2)
        self.assertNotIn("compound", fr)


class TestNullsAndBootstrap(unittest.TestCase):
    def test_draw_permutations_reproducible_and_distinct(self):
        p1 = L.draw_permutations(50, 10, seed=7)
        p2 = L.draw_permutations(50, 10, seed=7)
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(p1.shape, (10, 50))
        for row in p1:
            self.assertEqual(sorted(row.tolist()), list(range(50)))
        self.assertFalse(np.array_equal(p1[0], p1[1]))

    def test_draw_cluster_bootstrap_shape_and_range(self):
        b1 = L.draw_cluster_bootstrap(38, 20, seed=3)
        b2 = L.draw_cluster_bootstrap(38, 20, seed=3)
        np.testing.assert_array_equal(b1, b2)
        self.assertEqual(b1.shape, (20, 38))
        self.assertGreaterEqual(b1.min(), 0)
        self.assertLessEqual(b1.max(), 37)

    def test_p_perm_upper_formula(self):
        # observed larger than every null -> p = 1/(n+1)
        self.assertAlmostEqual(L.p_perm_upper(0.9, [0.1, 0.2, 0.3]), 0.25)
        # observed equal to the maximum null counts as >=
        self.assertAlmostEqual(L.p_perm_upper(0.3, [0.1, 0.2, 0.3]), 0.5)
        self.assertAlmostEqual(L.p_perm_upper(0.0, [0.1, 0.2]), 1.0)

    def test_permutation_null_detects_signal_and_null_for_noise(self):
        rng = np.random.default_rng(11)
        n, d, k = 240, 4, 4
        y = rng.integers(0, k, size=n)
        fold = rng.integers(0, 4, size=n)
        perms = L.draw_permutations(n, 12, seed=5)
        # strong signal: residual means shift by class -> observed Λ above the null
        shift = rng.normal(size=(k, d))
        R_sig = rng.normal(scale=0.3, size=(n, d)) + shift[y]
        obs_sig = L.lambda_metrics(R_sig, y, fold, n_classes=k)["lambda_auroc"]
        out_sig = L.permutation_null(R_sig, y, fold, perms, n_classes=k)
        self.assertEqual(out_sig["n_perm"], 12)
        self.assertGreater(out_sig["null_macro_auroc_mean"], 0.35)
        self.assertLess(out_sig["null_macro_auroc_mean"], 0.65)
        self.assertGreater(obs_sig, out_sig["null_macro_auroc_q95"])
        # pure noise: observed Λ is inside the permutation null band
        R_noise = rng.normal(size=(n, d))
        obs_noise = L.lambda_metrics(R_noise, y, fold, n_classes=k)["lambda_auroc"]
        out_noise = L.permutation_null(R_noise, y, fold, perms, n_classes=k)
        self.assertLess(out_noise["null_macro_auroc_sd"], 0.1)
        self.assertGreater(obs_noise, 0.35)
        self.assertLess(obs_noise, out_noise["null_macro_auroc_q95"])
        self.assertEqual(len(out_noise["null_macro_auroc"]), 12)

    def test_label_structure_stats(self):
        R = np.array(
            [
                [0.0, 0.0],
                [2.0, 2.0],
                [10.0, 0.0],
                [10.0, 0.0],
            ]
        )
        y = np.array([0, 0, 1, 1])
        out = L.label_structure_stats(R, y, n_classes=2)
        # class means: c0 = (1,1), c1 = (10,0); gm = (5.5,0.5)
        # B = 2*((1-5.5)^2+(1-0.5)^2) + 2*((10-5.5)^2+(0-0.5)^2)
        tb = 2 * (20.25 + 0.25) + 2 * (20.25 + 0.25)
        self.assertAlmostEqual(out["trB"], tb)
        tw = 4.0  # class 0 deviations (-1,-1),(1,1): 2+2; class 1 zero
        self.assertAlmostEqual(out["trW"], tw)
        self.assertAlmostEqual(out["T_trB_trW"], tb / tw)
        self.assertAlmostEqual(out["frac_between"], tb / (tb + tw))

    def test_quadratic_null(self):
        rng = np.random.default_rng(12)
        n = 120
        y = rng.integers(0, 4, size=n)
        R = rng.normal(size=(n, 3))
        R[y == 3] += 10.0  # strong between-class structure
        perms = L.draw_permutations(n, 15, seed=8)
        out = L.quadratic_null(R, y, perms, n_classes=4)
        self.assertEqual(out["n_perm"], 15)
        self.assertGreater(out["T_trB_trW"], out["null_T_q95"])
        self.assertLess(out["p_perm_T"], 0.1)

    def test_bootstrap_lambda_series_shapes_and_pairing(self):
        rng = np.random.default_rng(13)
        n, d = 80, 3
        y = rng.integers(0, 4, size=n)
        fold = rng.integers(0, 4, size=n)
        comp = np.array([f"c{i % 10}" for i in range(n)])
        R_a = rng.normal(size=(n, d))
        R_b = R_a + rng.normal(scale=0.5, size=(n, d)) + (y[:, None] == 1) * 3.0
        choices = L.draw_cluster_bootstrap(10, 4, seed=1)
        val_a = L.bootstrap_lambda_series([R_a], y, fold, comp, choices, n_classes=4)
        val_b = L.bootstrap_lambda_series([R_b], y, fold, comp, choices, n_classes=4)
        self.assertEqual(len(val_a), 4)
        self.assertEqual(len(val_b), 4)
        # two-seed averaging: mean of per-seed resample values
        val_two = L.bootstrap_lambda_series([R_a, R_a], y, fold, comp, choices, n_classes=4)
        np.testing.assert_allclose(val_two, val_a)

    def test_cluster_index_lists(self):
        uc, idx = L.cluster_index_lists(np.array(["b", "a", "b", "c", "a"]))
        np.testing.assert_array_equal(uc, ["a", "b", "c"])
        self.assertEqual([x.tolist() for x in idx], [[1, 4], [0, 2], [3]])
        chosen = L._resample_rows(np.array([0, 0, 2]), idx)
        self.assertEqual(chosen.tolist(), [1, 4, 1, 4, 3])

    def test_point_lambda_seeds(self):
        X, y, fold, _ = _synthetic(n=160, seed=6)
        vals = L.point_lambda_seeds([X, X], y, fold)
        self.assertEqual(len(vals), 2)
        self.assertAlmostEqual(vals[0], vals[1])
        self.assertAlmostEqual(vals[0], L.lambda_metrics(X, y, fold)["lambda_auroc"])

    def test_sort_frame_by_well_aligns_all_column_arrays(self):
        fr = {
            "plate": np.array(["P2", "P1", "P1"]),
            "well": np.array(["A01", "B02", "A01"]),
            "resid": np.array([[3.0], [2.0], [1.0]]),
            "y": np.array([3, 2, 1]),
            "fold": np.array([0, 1, 2]),
            "compound": np.array(["c3", "c2", "c1"]),
            "n": 3,
        }
        out = L.sort_frame_by_well(fr)
        np.testing.assert_array_equal(out["well"], ["A01", "B02", "A01"])
        np.testing.assert_array_equal(out["plate"], ["P1", "P1", "P2"])
        np.testing.assert_array_equal(out["resid"][:, 0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(out["y"], [1, 2, 3])
        np.testing.assert_array_equal(out["compound"], ["c1", "c2", "c3"])
        self.assertEqual(out["n"], 3)

    def test_bootstrap_lambda_one_seed_shape_and_determinism(self):
        rng = np.random.default_rng(21)
        n = 90
        y = rng.integers(0, 4, size=n)
        fold = rng.integers(0, 4, size=n)
        comp = np.array([f"c{i % 12}" for i in range(n)])
        R = rng.normal(size=(n, 3))
        choices = L.draw_cluster_bootstrap(12, 6, seed=9)
        a = L.bootstrap_lambda_one_seed(R, y, fold, comp, choices, n_classes=4)
        b = L.bootstrap_lambda_one_seed(R, y, fold, comp, choices, n_classes=4)
        self.assertEqual(a.shape, (6,))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all((a >= 0) & (a <= 1)))

    def test_seed_average_boot_elementwise(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([3.0, 4.0, 5.0])
        np.testing.assert_allclose(L.seed_average_boot([a, b]), [2.0, 3.0, 4.0])
        np.testing.assert_allclose(L.seed_average_boot([a]), a)
        with self.assertRaises(ValueError):
            L.seed_average_boot([])

    def test_quantile_ci(self):
        x = np.arange(101, dtype=float)
        lo, hi = L.quantile_ci(x, 0.95)
        self.assertAlmostEqual(lo, 2.5)
        self.assertAlmostEqual(hi, 97.5)
        lo, hi = L.quantile_ci(x, 0.64)
        self.assertAlmostEqual(lo, 18.0)
        self.assertAlmostEqual(hi, 82.0)

    def test_paired_delta_ci(self):
        a = np.array([0.7, 0.8, 0.9, 1.0])
        b = np.array([0.5, 0.6, 0.7, 0.8])
        out = L.paired_delta_ci(a, b)
        np.testing.assert_allclose(out["delta_boot_mean"], 0.2)
        np.testing.assert_allclose(out["delta_boot_sd"], 0.0, atol=1e-12)
        np.testing.assert_allclose(out["ci95"], [0.2, 0.2])
        self.assertEqual(out["n"], 4)
        with self.assertRaises(ValueError):
            L.paired_delta_ci(a, b[:3])


class TestFrozenScreenReference(unittest.TestCase):
    """Regression guard against the pre-registered screen reference (protocol v2 §4.1)."""

    def _frame(self, model):
        path = ROOT / "experiments" / "runs" / "primary" / f"{model}_oof_concepts.csv"
        if not path.exists():
            raise unittest.SkipTest(f"{path} not present")
        head = pd.read_csv(path, nrows=1)
        df = pd.read_csv(path)
        concepts = [c[6:] for c in df.columns if c.startswith("z_hat_")]
        self.assertIn(len(concepts), (14,))
        return L.oof_residual_frame(df, concepts, seed=0)

    def test_vcbm_seed0_lambda_matches_screen_reference(self):
        fr = self._frame("vCBM")
        self.assertEqual(fr["n"], 302)
        out = L.lambda_metrics(fr["resid"], fr["y"], fr["fold"])
        # Protocol v2 §4.1 reference: vCBM Λ ≈ 0.784 (screen, OOF-residual CV).
        self.assertAlmostEqual(out["lambda_auroc"], 0.784, delta=0.002)
        self.assertAlmostEqual(out["probe_macro_f1"], 0.471, delta=0.002)

    def test_mcbm_seed0_lambda_matches_screen_reference(self):
        fr = self._frame("mCBM")
        out = L.lambda_metrics(fr["resid"], fr["y"], fr["fold"])
        self.assertAlmostEqual(out["lambda_auroc"], 0.316, delta=0.002)


if __name__ == "__main__":
    unittest.main()
