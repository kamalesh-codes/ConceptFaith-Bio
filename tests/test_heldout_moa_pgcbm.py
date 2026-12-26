"""Tests for the row-8 PG-CBM held-out-MoA script helpers (protocol v2.0 §5 row 8)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

_spec = importlib.util.spec_from_file_location(
    "run_heldout_moa_pgcbm", SCRIPTS / "run_heldout_moa_pgcbm.py")
H = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(H)


class EncodeLabelsTests(unittest.TestCase):
    def test_dmso_is_last(self):
        labels = pd.Series(["DMSO", "Actin disruptors", "Aurora kinase inhibitors"] * 2)
        classes12 = sorted(["Actin disruptors", "Aurora kinase inhibitors"])
        y, classes, dmso_index = H.encode_labels_last_dmso(labels, classes12)
        self.assertEqual(classes[-1], H.DMSO)
        self.assertEqual(dmso_index, len(classes) - 1)
        self.assertEqual(len(classes), 3)
        self.assertTrue(np.all(y[0::3] == dmso_index))

    def test_label_roundtrip(self):
        labels = pd.Series(["DMSO", "Eg5 inhibitors"])
        classes12 = ["Eg5 inhibitors"]
        y, classes, dmso_index = H.encode_labels_last_dmso(labels, classes12)
        self.assertEqual(classes[y[0]], "DMSO")
        self.assertEqual(classes[y[1]], "Eg5 inhibitors")
        self.assertEqual(dmso_index, 1)


class HeldoutFoldsTests(unittest.TestCase):
    def test_fallback_matches_rule_when_csv_missing(self):
        import tempfile
        rows = []
        for k in range(12):
            moa = f"MoA{k:02d}"
            for c in range(2):
                for w in range(3):
                    rows.append({
                        "moa": moa, "compound": f"{moa}_c{c}", "compound_n": f"{moa}_c{c}",
                        "treatment_id": f"{moa}_c{c}_{w}", "is_dmso": False,
                    })
        rows.append({"moa": "DMSO", "compound": "DMSO", "compound_n": "dmso",
                     "treatment_id": "DMSO", "is_dmso": True})
        df = pd.DataFrame(rows)
        orig = H.EXPERIMENTS
        with tempfile.TemporaryDirectory() as td:
            H.EXPERIMENTS = Path(td)
            try:
                out = H.load_heldout_folds(df)
            finally:
                H.EXPERIMENTS = orig
        self.assertEqual(len(out), 12)
        self.assertEqual(list(out["heldout_fold"]), list(range(12)))
        self.assertEqual(list(out["moa"]), sorted(df.loc[~df["is_dmso"], "moa"].unique()))
        self.assertTrue((out["n_compounds"] == 2).all())
        self.assertTrue((out["n_wells"] == 6).all())

    def test_loads_existing_csv(self):
        import tempfile
        orig = H.EXPERIMENTS
        with tempfile.TemporaryDirectory() as td:
            splits = Path(td) / "splits"
            splits.mkdir(parents=True)
            pd.DataFrame({"moa": ["A", "B"], "heldout_fold": [0, 1]}).to_csv(
                splits / "heldout_moa_folds.csv", index=False)
            H.EXPERIMENTS = Path(td)
            try:
                out = H.load_heldout_folds(pd.DataFrame())
            finally:
                H.EXPERIMENTS = orig
        self.assertEqual(list(out["moa"]), ["A", "B"])
        self.assertEqual(list(out["heldout_fold"]), [0, 1])


class SummarizeLinksTests(unittest.TestCase):
    def _rows(self):
        # two classes, 2 links each, 2 seeds
        rec = []
        base = {
            "dmso_mode": "include", "model": "vCBM", "kind": "model_activation",
            "fold": 0, "best_epoch": 5,
        }
        for moa, off in [("A", 0.1), ("B", 0.2)]:
            for j, concept in enumerate(["c1", "c2"]):
                for seed in [0, 1]:
                    val = 0.8 + off + 0.01 * seed + 0.001 * j
                    rec.append(dict(base, moa=moa, seed=seed, concept=concept,
                                    direction="up", auc_raw_other=val,
                                    auc_oriented_other=val, auc_raw_dmso=val,
                                    auc_oriented_dmso=val))
        return pd.DataFrame(rec)

    def test_seed_averaged_class_and_macro(self):
        rows = self._rows()
        per_link, per_class, macro = H.summarize_links(rows)
        self.assertEqual(len(per_link), 4)
        self.assertEqual(len(per_class), 2)
        a = per_class.set_index("moa").loc["A", "mean_oriented_auc_other"]
        expected_a = np.mean([0.905, 0.906])  # seed-mean of the two links
        self.assertAlmostEqual(a, expected_a, places=9)
        self.assertAlmostEqual(macro["mean_of_class_mean_oriented_auc_other"],
                               0.5 * (a + per_class.set_index("moa").loc["B",
                                       "mean_oriented_auc_other"]), places=9)
        self.assertEqual(macro["n_classes_with_links"], 2)
        self.assertEqual(per_class.set_index("moa").loc["A", "concordance_other"], 1.0)

    def test_concordance_counts_below_half(self):
        rows = self._rows()
        rows.loc[rows["concept"] == "c2", "auc_oriented_other"] = 0.2
        _, per_class, _ = H.summarize_links(rows)
        self.assertAlmostEqual(per_class.set_index("moa").loc["A", "concordance_other"], 0.5)


class PairedContrastTests(unittest.TestCase):
    def test_identical_series(self):
        s = pd.Series({"A": 0.6, "B": 0.7, "C": 0.8})
        out = H.paired_contrast(s, s, n_boot=200, seed=1)
        self.assertEqual(out["delta_macro"], 0.0)
        self.assertEqual(out["bootstrap"]["ci95"], [0.0, 0.0])
        self.assertEqual(out["sign_flip_permutation"]["p_two_sided"], 1.0)
        self.assertTrue(out["non_inferior_ci_lower_ge_margin"])

    def test_known_positive_shift(self):
        a = pd.Series({"A": 0.7, "B": 0.8, "C": 0.9, "D": 0.75})
        b = pd.Series({"A": 0.5, "B": 0.6, "C": 0.7, "D": 0.55})
        out = H.paired_contrast(a, b, n_boot=1000, seed=1)
        self.assertAlmostEqual(out["delta_macro"], 0.2, places=12)
        self.assertGreater(out["bootstrap"]["ci95"][0], 0.0)
        self.assertEqual(out["sign_flip_permutation"]["n_patterns"], 16)
        self.assertLess(out["sign_flip_permutation"]["p_two_sided"], 0.2)
        self.assertEqual(out["non_inferiority_margin"], H.NI_MARGIN)
        self.assertTrue(out["non_inferior_ci_lower_ge_margin"])

    def test_non_inferiority_margin(self):
        a = pd.Series({"A": 0.50, "B": 0.52, "C": 0.48, "D": 0.51})
        b = pd.Series({"A": 0.55, "B": 0.57, "C": 0.53, "D": 0.56})
        out = H.paired_contrast(a, b, n_boot=1000, seed=2)
        self.assertAlmostEqual(out["delta_macro"], -0.05, places=12)
        # lower CI bound below -0.03 -> non-inferiority not declared
        self.assertLess(out["bootstrap"]["ci95"][0], H.NI_MARGIN)
        self.assertFalse(out["non_inferior_ci_lower_ge_margin"])


if __name__ == "__main__":
    unittest.main()
