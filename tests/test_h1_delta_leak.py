"""Regression test for the H1 ``Delta_leak`` point estimate (fixed 2026-12-24).

``_paired_delta_boot`` used to report the mean of per-compound macro-F1 as the point estimate
(≈ 1/12 scale, because a compound covers one MoA class) while its bootstrap CI was the macro-F1
of the pooled confusion matrix. Both must use the pooled statistic.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from conceptfaith.audit.h1 import _paired_delta_boot


def _make_oof(seed: int, n_compounds: int = 12, wells_per_compound: int = 3, accuracy: float = 0.7):
    rng = np.random.default_rng(seed)
    classes = [f"C{i}" for i in range(12)] + ["DMSO"]
    rows = []
    for c in range(n_compounds):
        y_cls = c % 12
        for w in range(wells_per_compound):
            probs = rng.random(13) * 0.3
            if rng.random() < accuracy:
                probs[y_cls] = 0.95
            else:
                probs[int(rng.integers(0, 12))] = 0.95
            row = {"plate": f"P{c % 3}", "well": f"W{c:02d}{w}", "compound": f"K{c}",
                   "y_true_idx": y_cls}
            row.update({f"p_{classes[j]}": probs[j] for j in range(13)})
            rows.append(row)
    return pd.DataFrame(rows), classes


class TestDeltaLeakPointEstimate(unittest.TestCase):
    def test_point_estimate_is_pooled_macro_f1(self):
        classes = [f"C{i}" for i in range(12)] + ["DMSO"]
        df_a, _ = _make_oof(0, accuracy=0.75)
        df_b, _ = _make_oof(1, accuracy=0.45)
        res = _paired_delta_boot(df_a, df_b, classes, dmso_index=12, n_boot=50, seed=0)

        def pooled(df):
            pmat = df[[f"p_{c}" for c in classes]].to_numpy(dtype=float, copy=True)
            pmat[:, 12] = -np.inf
            pred = np.argmax(pmat, axis=1)
            return f1_score(df["y_true_idx"].to_numpy(), pred, labels=list(range(12)),
                            average="macro", zero_division=0)

        exp_a, exp_b = pooled(df_a), pooled(df_b)
        self.assertAlmostEqual(res["model_a_macro_f1"], exp_a, places=9)
        self.assertAlmostEqual(res["model_b_macro_f1"], exp_b, places=9)
        self.assertAlmostEqual(res["delta"], exp_a - exp_b, places=9)
        # The old buggy estimate (per-compound mean) is on a ~1/12 scale.
        self.assertGreater(res["model_a_macro_f1"], 0.3)
        # CI must bracket the point delta (pooled scale).
        self.assertLessEqual(res["delta_ci_low"], res["delta"] + 1e-9)
        self.assertGreaterEqual(res["delta_ci_high"], res["delta"] - 1e-9)


if __name__ == "__main__":
    unittest.main()
