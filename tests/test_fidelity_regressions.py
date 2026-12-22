"""Regression tests for frozen-pipeline fidelity and split semantics.

Two rules were pinned while validating the package against the frozen runs
(``scripts/run_profile_models.py``):

1. ``random`` / ``plate`` splits deliberately share treated compounds between
   train and test (data-leakage / robustness controls) and must not be rejected
   by the compound-disjointness guard, which applies to ``primary`` only.
2. ``select_C`` / ``select_C_from_arrays`` score inner folds with the frozen
   rule: unmasked 13-way argmax, macro-F1 over the 12 MoA labels, class weights
   recomputed on each inner-training fold.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from conceptfaith.data.preprocess import fit_standardizer
from conceptfaith.data.splits import build_folds
from conceptfaith.training.lr import C_GRID, class_weights, lr_fit_predict, select_C


def _toy_table(n_compounds: int = 6, wells_per_compound: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    n_moa = 4
    for c in range(n_compounds):
        moa = c % n_moa
        for w in range(wells_per_compound):
            rows.append(
                {
                    "plate": f"P{c % 3}",
                    "well": f"W{c:02d}{w}",
                    "compound": f"C{c}",
                    "compound_n": f"C{c}",
                    "moa": f"MOA{moa}",
                    "label": f"MOA{moa}",
                    "is_dmso": False,
                    "primary_fold": c % 2,
                    "random_fold": int(rng.integers(0, 2)),
                    "plate_fold": w % 2,  # plate folds cut across compounds (like BBBC021)
                }
            )
    # DMSO wells: train-only in primary/random
    for w in range(4):
        rows.append(
            {
                "plate": "P0",
                "well": f"WD{w}",
                "compound": "DMSO",
                "compound_n": "dmso",
                "moa": "DMSO",
                "label": "DMSO",
                "is_dmso": True,
                "primary_fold": -1,
                "random_fold": -1,
                "plate_fold": 0,
            }
        )
    return pd.DataFrame(rows)


class SplitSemanticsTests(unittest.TestCase):
    def test_primary_rejects_shared_compounds(self):
        df = _toy_table()
        cfg = {"name": "primary", "n_folds": 2, "fold_column": "random_fold"}  # random folds share compounds
        with self.assertRaises(ValueError):
            build_folds(df, cfg, df["is_dmso"].to_numpy())

    def test_random_split_allowed_and_reports_sharing(self):
        df = _toy_table()
        folds = build_folds(df, {"name": "random", "n_folds": 2}, df["is_dmso"].to_numpy())
        self.assertEqual(len(folds), 2)
        # DMSO is train-only in random mode
        dmso = df["is_dmso"].to_numpy()
        for f in folds:
            self.assertFalse(np.any(f.test_mask & dmso))
            self.assertGreater(f.n_shared_compounds, 0)
        self.assertIn("n_shared_compounds", folds[0].to_dict())

    def test_plate_split_allowed_and_keeps_dmso_in_test(self):
        df = _toy_table()
        folds = build_folds(df, {"name": "plate", "n_folds": 2}, df["is_dmso"].to_numpy())
        dmso = df["is_dmso"].to_numpy()
        self.assertTrue(any(np.any(f.test_mask & dmso) for f in folds))
        self.assertGreater(sum(f.n_shared_compounds for f in folds), 0)


class FrozenSelectionRuleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.n, self.n_classes, self.n_features = 120, 13, 6
        self.X = rng.normal(size=(self.n, self.n_features))
        # imbalanced 13-class labels
        self.y = rng.choice(self.n_classes, size=self.n, p=np.linspace(0.16, 0.04, self.n_classes) / np.linspace(0.16, 0.04, self.n_classes).sum())
        self.inner = np.arange(self.n) % 3

    def _frozen_reference(self):
        labels = list(range(self.n_classes - 1))
        scores = {}
        for C in C_GRID:
            fold_scores = []
            for k in range(3):
                val = self.inner == k
                trn = ~val
                pp = fit_standardizer(self.X[trn], winsor=None)  # z-score only, test-filtered
                Xtr, Xval = pp.transform(self.X[trn]), pp.transform(self.X[val])
                cw = class_weights(self.y[trn], self.n_classes)
                proba, _ = lr_fit_predict(Xtr, self.y[trn], Xval, C, self.n_classes, seed=0, class_weight=cw)
                pred = np.argmax(proba, axis=1)  # no DMSO masking
                fold_scores.append(float(f1_score(self.y[val], pred, labels=labels, average="macro", zero_division=0)))
            scores[str(C)] = float(np.mean(fold_scores))
        best = max(scores, key=lambda k: (scores[k], -C_GRID.index(float(k))))
        return float(best), scores

    def test_select_C_matches_frozen_rule(self):
        best_C, scores = select_C(
            self.X, self.y, self.inner, self.n_classes, n_inner_folds=3,
            seed=0, class_weight=class_weights(self.y, self.n_classes), preprocess={"winsor": None},
            dmso_index=self.n_classes - 1,
        )
        ref_C, ref_scores = self._frozen_reference()
        self.assertEqual(best_C, ref_C)
        for k in scores:
            self.assertAlmostEqual(scores[k], ref_scores[k], places=10)


if __name__ == "__main__":
    unittest.main()
