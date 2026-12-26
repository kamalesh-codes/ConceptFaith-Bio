"""Unit tests for the D1 fixed-probe Λ bootstrap diagnostic helpers."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

from conceptfaith.audit import leakage as L

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

_spec = importlib.util.spec_from_file_location(
    "run_lambda_fixedprobe_diagnostic", SCRIPTS / "run_lambda_fixedprobe_diagnostic.py")
D = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(D)

_macro_auroc_resampled = D._macro_auroc_resampled
fixed_probe_bootstrap = D.fixed_probe_bootstrap
make_boot_index = D.make_boot_index
model_paths = D.model_paths


class FixedProbeDiagnosticTests(unittest.TestCase):
    def test_vectorised_macro_auroc_matches_reference(self):
        rng = np.random.default_rng(0)
        n, c, seeds = 60, 12, 3
        y = rng.integers(0, c, size=n)
        y[0] = 0
        y[1] = 0  # ensure class 11 may be absent etc.
        probas = [rng.random((n, c)) for _ in range(seeds)]
        yb = y.copy()
        yb[2] = 11
        stack = np.concatenate(probas, axis=1)
        got = _macro_auroc_resampled(stack, yb, seeds, c)
        want = np.array([L.macro_auroc(yb, p, c) for p in probas])
        self.assertTrue(np.allclose(got, want, equal_nan=True))

    def test_vectorised_macro_auroc_matches_reference_with_duplicate_rows(self):
        rng = np.random.default_rng(1)
        n0, c, seeds = 30, 12, 2
        y = rng.integers(0, c, size=n0)
        probas = [rng.random((n0, c)) for _ in range(seeds)]
        idx = np.array([0, 3, 3, 7, 1, 1, 9, 12, 12, 4, 5, 6, 8, 10, 11, 13, 14, 2, 0])
        stack = np.concatenate(probas, axis=1)
        got = _macro_auroc_resampled(stack[idx], y[idx], seeds, c)
        want = np.array([L.macro_auroc(y[idx], p[idx], c) for p in probas])
        self.assertTrue(np.allclose(got, want, equal_nan=True))

    def test_fixed_probe_bootstrap_matches_bruteforce(self):
        rng = np.random.default_rng(2)
        n, c, seeds, n_boot = 24, 5, 2, 6
        y = np.array([i % c for i in range(n)])
        compound = np.array([f"c{i // 4}" for i in range(n)])
        probas = [rng.random((n, c)) for _ in range(seeds)]
        choices = L.draw_cluster_bootstrap(n_clusters=6, n_boot=n_boot, seed=123)
        idx_draws = make_boot_index(compound, choices)
        res = fixed_probe_bootstrap(probas, y, idx_draws, n_classes=c)
        self.assertEqual(res["by_seed"].shape, (seeds, n_boot))
        for b, idx in enumerate(idx_draws):
            want = np.mean([L.macro_auroc(y[idx], p[idx], c) for p in probas])
            self.assertAlmostEqual(res["seed_avg"][b], want, places=12)
        # each draw resamples the same number of rows as the original data
        self.assertTrue(all(len(idx) == n for idx in idx_draws))

    def test_model_paths_lists_seven_models(self):
        paths = model_paths("/tmp/r", "/tmp/p")
        self.assertEqual(len(paths), 7)
        self.assertIn("vCBM", paths)
        self.assertIn("mCBM", paths)
        self.assertIn("PG-CBM_primary", paths)
        self.assertTrue(str(paths["PG-CBM_primary"]).endswith("/primary/PG-CBM_oof_concepts.csv"))
        self.assertTrue(str(paths["vCBM"]).endswith("/vCBM_oof_concepts.csv"))


if __name__ == "__main__":
    unittest.main()
