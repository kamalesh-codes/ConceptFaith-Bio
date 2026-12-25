#!/usr/bin/env python3
"""H3 biological-validity audit for the PG-CBM ablation variants (protocol v2.0 §4.3, §5).

For each pre-registered PG-CBM variant (primary + ablations) on the primary
compound-grouped split, compute the frozen H3 directional-link concordance for
``model_activation``, ``true_concept`` and signed ``attribution`` matrices, plus
top-1/top-3 attribution-in-expected-set validity. No refitting or selection.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from compute_faithfulness_metrics import (
    CONCEPTS,
    DMSO,
    PGCBM_RUNS,
    ROOT,
    attribute_matrix,
    link_metrics,
    load_links,
    load_model_bundle,
    predict_from,
)

DEFAULT_STAGES = ["primary", "ablate_ld0", "ablate_sc0", "ablate_hsic", "ablate_shuffle_sc"]


def _validity(z, W_row, pred, cdf, links):
    a = attribute_matrix(z, W_row, pred)
    top_order = np.argsort(-np.abs(a), axis=1)
    exp_map: dict = {}
    for _, l in links.iterrows():
        exp_map.setdefault(l["moa"], set()).add(l["concept"])
    valid_idx = [i for i, moa in enumerate(cdf["moa"]) if moa in exp_map]
    top1_hit, top3_hit = [], []
    per_moa: dict = {}
    for i in valid_idx:
        moa = cdf["moa"].iloc[i]
        exp = exp_map[moa]
        t1 = CONCEPTS[top_order[i, 0]]
        t3 = {CONCEPTS[top_order[i, k]] for k in range(3)}
        h1 = int(t1 in exp)
        h3 = int(len(t3 & exp) > 0)
        top1_hit.append(h1)
        top3_hit.append(h3)
        per_moa.setdefault(moa, {"n": 0, "top1_hit": 0, "top3_hit": 0})
        per_moa[moa]["n"] += 1
        per_moa[moa]["top1_hit"] += h1
        per_moa[moa]["top3_hit"] += h3
    return {
        "n_wells_with_expected_set": len(valid_idx),
        "top1_in_expected": float(np.mean(top1_hit)) if top1_hit else None,
        "top3_intersects_expected": float(np.mean(top3_hit)) if top3_hit else None,
        "per_moa": per_moa,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out-dir", default=str(ROOT / "experiments/metrics/pgcbm"))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    links = load_links()

    rows = []
    summaries: dict = {}
    for stage in stages:
        run_dir = PGCBM_RUNS / stage
        if not (run_dir / "PG-CBM_oof_concepts.csv").exists():
            print(f"skip missing stage {stage} ({run_dir})")
            continue
        bundle = load_model_bundle("primary", "PG-CBM", links, run_dir=run_dir)
        cdf = bundle["probs"][["plate", "well", "compound", "moa", "fold", "y_true_idx"]].reset_index(drop=True)
        cdf["compound"] = bundle["probs"]["compound"].to_numpy()
        cdf["moa"] = bundle["probs"]["moa"].to_numpy()
        z = bundle["z"]
        probs_intact, pred13 = predict_from(bundle, z, bundle["classes13"])
        p12 = probs_intact.copy()
        p12[:, bundle["classes13"].index(DMSO)] = -np.inf
        pred = np.argmax(p12, axis=1)
        a = attribute_matrix(z, bundle["W_row"], pred)

        stage_summary: dict = {"model": "PG-CBM", "stage": stage, "run_dir": str(run_dir)}
        for kind, mat in [("model_activation", z), ("true_concept", bundle["z_true"]),
                          ("attribution", a)]:
            link_df, summary = link_metrics(mat, cdf, links, n_boot=args.n_boot,
                                            n_perm=args.n_perm)
            link_df["stage"] = stage
            link_df["kind"] = kind
            rows.append(link_df)
            stage_summary[kind] = summary
            print(f"{stage:22s} {kind:16s} conc={summary['concordance_oriented_auc_gt_0.5']:.3f} "
                  f"mean_or={summary['mean_oriented_auc']:.3f} "
                  f"perm p={summary['permutation_null_mean_oriented']['p_perm_ge_observed']:.4f}")
        stage_summary["attribution_validity"] = _validity(z, bundle["W_row"], pred, cdf, links)
        summaries[stage] = stage_summary

    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "variant_h3_link_concordance.csv", index=False)
    payload = {
        "protocol": "protocol v2.0 §4.3 / §5 ablation matrix (H3 held-out-compound validity)",
        "generated": date.today().isoformat(),
        "config": {"n_boot": int(args.n_boot), "n_perm": int(args.n_perm),
                   "stages": stages, "model": "PG-CBM"},
        "stages": summaries,
    }
    (out / "variant_h3_summary.json").write_text(json.dumps(payload, indent=2, default=str))
    print(f"wrote {out / 'variant_h3_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
