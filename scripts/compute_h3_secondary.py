#!/usr/bin/env python3
"""H3 secondary analyses on the primary split.

1. Attribution-based link concordance: signed concept attribution
   a_{i,c} = z_{i,c} * w_{yhat_i, c} for the predicted (treated) class,
   evaluated with the same oriented-AUROC link protocol as activations.
2. True-concept MoA-vs-DMSO reference links (from frozen concept features
   and all 330 DMSO wells), summarised for the 22 directional links.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import CONCEPTS, DMSO, EXPERIMENTS, load_table, save_json
from compute_faithfulness_metrics import (
    attribute_matrix,
    auc_fast,
    link_metrics,
    load_links,
    load_model_bundle,
    predict_from,
)

ROOT = Path(os.environ.get("CONCEPTFAITH_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "experiments/metrics/primary"


def main(models=None, out_dir=None):
    out = Path(out_dir) if out_dir else OUT
    out.mkdir(parents=True, exist_ok=True)
    links = load_links()
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    rows = []
    summaries = {}
    for m in (models or ["CO-TRUE", "vCBM", "mCBM"]):
        bundle = load_model_bundle("primary", m, links)
        z = bundle["z"]
        probs_intact, pred13 = predict_from(bundle, z, bundle["classes13"])
        dmso_idx = bundle["classes13"].index(DMSO)
        p_tmp = probs_intact.copy(); p_tmp[:, dmso_idx] = -np.inf
        pred = np.argmax(p_tmp, axis=1)
        a = attribute_matrix(z, bundle["W_row"], pred)
        cdf = bundle["probs"][["plate", "well", "compound", "moa", "fold", "y_true_idx"]].reset_index(drop=True)
        link_df, summary = link_metrics(a, cdf, links)
        link_df["model"] = m
        link_df["kind"] = "attribution"
        rows.append(link_df)
        summaries[f"{m}:attribution"] = summary
        print("attribution", m, "conc=", round(summary["concordance_oriented_auc_gt_0.5"], 3),
              "mean_or=", round(summary["mean_oriented_auc"], 3),
              "perm p=", round(summary["permutation_null_mean_oriented"]["p_perm_ge_observed"], 4))
    pd.concat(rows, ignore_index=True).to_csv(out / "h3_attribution_concordance.csv", index=False)
    save_json(summaries, out / "h3_attribution_concordance_summary.json")

    # True-concept vs DMSO secondary links (all 632 wells; DMSO reference only)
    df, _, _ = load_table()
    zm = df[CONCEPTS].to_numpy(dtype=float)
    dmso = df["is_dmso"].to_numpy()
    dlinks = []
    for _, l in dir_links.iterrows():
        j = CONCEPTS.index(l["concept"])
        y = df["moa"].to_numpy() == l["moa"]
        # MoA vs other treated wells only
        mt = ~dmso
        raw = auc_fast(y[mt], zm[mt, j])
        ori = raw if l["direction"] == "up" else 1 - raw
        # compare MoA wells only against DMSO wells (exclude other treated)
        mask = y | dmso
        raw_d = auc_fast(y[mask], zm[mask, j])
        ori_d = raw_d if l["direction"] == "up" else 1 - raw_d
        dlinks.append({"concept": l["concept"], "moa": l["moa"], "direction": l["direction"],
                       "auc_oriented_other_alltreated": float(ori), "auc_oriented_vs_dmso": float(ori_d)})
    ddf = pd.DataFrame(dlinks)
    ddf.to_csv(out / "h3_true_concept_vs_dmso.csv", index=False)
    summary_d = {
        "n_links": int(len(ddf)),
        "vs_other_alltreated": {"concordance": float((ddf["auc_oriented_other_alltreated"] > 0.5).mean()),
                                 "mean_oriented_auc": float(ddf["auc_oriented_other_alltreated"].mean())},
        "vs_DMSO": {"concordance": float((ddf["auc_oriented_vs_dmso"] > 0.5).mean()),
                     "mean_oriented_auc": float(ddf["auc_oriented_vs_dmso"].mean())},
        "note": "True concepts, all 632 wells; matches Day-3 sanity check. DMSO is training-only for model endpoints; model-vs-DMSO secondary not computed.",
    }
    save_json(summary_d, out / "h3_true_concept_vs_dmso_summary.json")
    print(json.dumps(summary_d, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="CO-TRUE,vCBM,mCBM,PG-CBM")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    main([m.strip() for m in args.models.split(",") if m.strip()], args.out_dir)
