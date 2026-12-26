"""Tests for the row-9 LOCO PG-CBM audit script helpers (protocol v2.1)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from conceptfaith.constants import CLASSES12, CONCEPTS, DMSO

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

_spec = importlib.util.spec_from_file_location(
    "run_loco_pgcbm_audit", SCRIPTS / "run_loco_pgcbm_audit.py")
A = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(A)


def _synthetic_loco_dir(tmp: Path, model: str, rng: np.random.Generator) -> Path:
    """Write synthetic 38-fold x 5-seed OOF concept/prob CSVs for one model."""
    d = tmp / f"runs_{model.replace('-', '').lower()}"
    d.mkdir(parents=True, exist_ok=True)
    rows_c, rows_p = [], []
    for fold in range(38):
        moa = CLASSES12[fold % 12]
        comp = f"compound_{fold:02d}"
        for w in range(2):
            rows_meta = {
                "plate": "P1", "well": f"{fold:02d}_{w}",
                "compound": comp, "moa": moa, "fold": fold,
                "y_true_idx": CLASSES12.index(moa),
            }
            for seed in range(5):
                z_hat = rng.normal(size=len(CONCEPTS))
                z_true = rng.normal(size=len(CONCEPTS))
                c = dict(rows_meta)
                c["seed"] = seed
                for j, name in enumerate(CONCEPTS):
                    c[f"c_hat_{name}"] = float(z_hat[j])
                    c[f"z_hat_{name}"] = float(z_hat[j])
                    c[f"z_true_{name}"] = float(z_true[j])
                rows_c.append(c)
                p = dict(rows_meta)
                p["seed"] = seed
                probs = rng.dirichlet(np.ones(13))
                for j, name in enumerate(list(CLASSES12) + [DMSO]):
                    p[f"p_{name}"] = float(probs[j])
                rows_p.append(p)
    pd.DataFrame(rows_c).to_csv(d / f"{model}_oof_concepts.csv", index=False)
    pd.DataFrame(rows_p).to_csv(d / f"{model}_oof_probs.csv", index=False)
    return d


class LocoAuditHelperTests(unittest.TestCase):
    def test_seed_average_and_class_table(self):
        z = {0: np.ones((3, 14)), 1: np.zeros((3, 14))}
        avg = A.seed_average(z)
        self.assertTrue(np.allclose(avg, 0.5))
        ldf = pd.DataFrame({
            "moa": ["A", "A", "B"],
            "concept": ["c1", "c2", "c1"],
            "auc_oriented_other": [0.9, 0.3, 0.6],
        })
        ct = A.class_table(ldf)
        self.assertEqual(ct["moa"].tolist(), ["A", "B"])
        self.assertAlmostEqual(ct.loc[ct["moa"] == "A", "mean_oriented_auc"].iloc[0], 0.6)
        self.assertAlmostEqual(ct.loc[ct["moa"] == "A", "concordance"].iloc[0], 0.5)
        self.assertEqual(int(ct.loc[ct["moa"] == "A", "n_links"].iloc[0]), 2)

    def test_end_to_end_synthetic(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            vdir = _synthetic_loco_dir(tmp, "vCBM", rng)
            pdir = _synthetic_loco_dir(tmp, "PG-CBM", rng)
            out = tmp / "out"
            summary = A.run(vdir, pdir, out, n_boot=20, link_boot=10, link_perm=5, perf_boot=20)
            self.assertTrue((out / "loco_pgcbm_audit_summary.json").exists())
            self.assertTrue((out / "loco_h3_links.csv").exists())
            self.assertTrue((out / "loco_class_table.csv").exists())
            saved = json.loads((out / "loco_pgcbm_audit_summary.json").read_text())
            self.assertEqual(saved["config"]["n_folds"], 38)
            self.assertEqual(saved["config"]["n_wells"], 76)
            self.assertEqual(saved["config"]["seeds"], [0, 1, 2, 3, 4])
            pc = saved["primary_contrast_seed0"]
            self.assertEqual(pc["n_classes"], 8)
            self.assertIn("non_inferior_ci_lower_ge_margin", pc)
            self.assertIn("sign_flip_permutation", pc)
            self.assertEqual(pc["sign_flip_permutation"]["n_patterns"], 256)
            self.assertEqual(saved["performance"]["vCBM"]["n_seeds"], 5)
            self.assertEqual(saved["performance"]["PG-CBM"]["n_seeds"], 5)
            self.assertIn("delta_macro_f1", saved["paired_performance_pgcbm_minus_vcbm"])
            self.assertIn("vCBM:model_activation_seed0", saved["link_summaries"])
            self.assertIn("PG-CBM:model_activation_seedavg", saved["link_summaries"])
            self.assertEqual(summary["config"]["n_directional_links"], 22)


if __name__ == "__main__":
    unittest.main()
