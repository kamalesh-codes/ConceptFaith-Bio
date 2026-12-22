#!/usr/bin/env python3
"""Day 3 descriptive sanity checks — NOT held-out model results.

1. Concept-MoA class means and z-scores (relative to DMSO mean/SD).
2. Pre-registered directional link checks on all treated wells (oriented AUROC
   for MoA vs other treated classes and MoA vs DMSO, Mann-Whitney p, BH-FDR).
3. Secondary dose-response Spearman checks for the 19 compounds with >=3 doses.

Outputs to experiments/day3/.
Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = "/home/iris/paper"
feat = pd.read_csv(f"{ROOT}/experiments/concept-features.csv")
bank = pd.read_csv(f"{ROOT}/experiments/concept-bank.csv")
concepts = list(bank.concept_id)

treated = feat[~feat.is_dmso].copy()
dmso = feat[feat.is_dmso].copy()

out = {}
out["n_treated_wells"] = len(treated)
out["n_dmso_wells"] = len(dmso)

# ---------- 1. class concept z-scores relative to DMSO ----------
zrows = []
for c in concepts:
    mu = dmso[c].mean()
    sd = dmso[c].std(ddof=1)
    feat["z_" + c] = (feat[c] - mu) / sd
zcols = ["z_" + c for c in concepts]
class_means = feat.groupby("label")[zcols].mean().round(3)
class_means.columns = concepts
class_means.to_csv(f"{ROOT}/experiments/day3/class_concept_zscores.csv") if False else None

from pathlib import Path
Path(f"{ROOT}/experiments/day3").mkdir(parents=True, exist_ok=True)
class_means.to_csv(f"{ROOT}/experiments/day3/class_concept_zscores.csv")
# raw class means too
feat.groupby("label")[concepts].mean().round(4).to_csv(
    f"{ROOT}/experiments/day3/class_concept_raw_means.csv"
)

# ---------- 2. directional links ----------
links = []
for _, r in bank.iterrows():
    for part in str(r.expected_links).split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        moa, d = part.split(":", 1)
        links.append({"concept": r.concept_id, "moa": moa.strip(), "direction": d.strip()})
links = pd.DataFrame(links)
links["type"] = np.where(links.direction.isin(["up", "down"]), "directional", "exploratory")

rows = []
for _, l in links.iterrows():
    c, m, d = l.concept, l.moa, l.direction
    y_m = (treated.moa == m).to_numpy()
    x = treated[c].to_numpy()
    # MoA vs other treated MoAs
    auc_raw_other = roc_auc_score(y_m, x)
    p_other = mannwhitneyu(x[y_m], x[~y_m], alternative="two-sided").pvalue
    # MoA vs DMSO
    y_d = np.concatenate([np.ones(y_m.sum()), np.zeros(len(dmso))]).astype(bool)
    x_d = np.concatenate([x[y_m], dmso[c].to_numpy()])
    auc_raw_dmso = roc_auc_score(y_d, x_d)
    p_dmso = mannwhitneyu(x[y_m], dmso[c].to_numpy(), alternative="two-sided").pvalue
    sign = 1.0 if d in ("up", "exploratory") else -1.0 if d == "down" else 1.0
    auc_orient_other = auc_raw_other if d in ("up", "exploratory") else 1 - auc_raw_other if d == "down" else auc_raw_other
    auc_orient_dmso = auc_raw_dmso if d in ("up", "exploratory") else 1 - auc_raw_dmso if d == "down" else auc_raw_dmso
    rows.append(
        {
            "concept": c,
            "moa": m,
            "direction": d,
            "type": l.type,
            "n_moa_wells": int(y_m.sum()),
            "auc_other_raw": round(float(auc_raw_other), 4),
            "auc_other_oriented": round(float(auc_orient_other), 4),
            "p_other": p_other,
            "auc_dmso_raw": round(float(auc_raw_dmso), 4),
            "auc_dmso_oriented": round(float(auc_orient_dmso), 4),
            "p_dmso": p_dmso,
            "mean_z_moa": round(float(feat.loc[feat.moa == m, "z_" + c].mean()), 3),
            "mean_z_other_treated": round(float(feat.loc[(~feat.is_dmso) & (feat.moa != m), "z_" + c].mean()), 3),
            "mean_z_dmso": 0.0,
        }
    )
res = pd.DataFrame(rows)


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        idx = order[rank - 1]
        val = min(prev, p[idx] * n / rank)
        q[idx] = val
        prev = val
    return q


for col in ["p_other", "p_dmso"]:
    res[col.replace("p_", "q_")] = bh_fdr(res[col])
res.to_csv(f"{ROOT}/experiments/day3/link_sanity_checks.csv", index=False)

dir_res = res[res.type == "directional"].copy()
expl_res = res[res.type == "exploratory"].copy()
conc_other = float((dir_res.auc_other_oriented > 0.5).mean())
conc_dmso = float((dir_res.auc_dmso_oriented > 0.5).mean())
out["directional_links"] = int(len(dir_res))
out["directional_concordance_other_oriented_auc_gt_0.5"] = round(conc_other, 3)
out["directional_mean_oriented_auc_other"] = round(float(dir_res.auc_other_oriented.mean()), 3)
out["directional_concordance_dmso_gt_0.5"] = round(conc_dmso, 3)
out["directional_mean_oriented_auc_dmso"] = round(float(dir_res.auc_dmso_oriented.mean()), 3)
out["q_other_lt_0.05"] = int((dir_res.q_other < 0.05).sum())
out["q_dmso_lt_0.05"] = int((dir_res.q_dmso < 0.05).sum())
# per MoA class mean oriented AUC across its links
per_moa = (
    dir_res.groupby("moa")
    .agg(n_links=("concept", "size"), mean_auc_other=("auc_other_oriented", "mean"), mean_auc_dmso=("auc_dmso_oriented", "mean"))
    .round(3)
)
out["per_moa_link_auc"] = per_moa.to_dict("index")

# ---------- 3. dose-response (secondary, descriptive) ----------
dr_rows = []
for (compound, moa), g in treated.groupby(["compound", "moa"]):
    if g.concentration.nunique() < 3:
        continue
    for c in concepts:
        x = np.log10(g.concentration.astype(float).to_numpy())
        y = g[c].astype(float).to_numpy()
        if len(np.unique(x)) < 3 or len(np.unique(y)) < 2:
            continue
        rho, p = spearmanr(x, y)
        dr_rows.append({"compound": compound, "moa": moa, "concept": c, "n_wells": len(g), "n_doses": g.concentration.nunique(), "rho": round(float(rho), 4) if np.isfinite(rho) else np.nan, "p": p})
dr = pd.DataFrame(dr_rows)
dr.to_csv(f"{ROOT}/experiments/day3/dose_response_spearman.csv", index=False)
out["n_compounds_dose_response"] = int(dr.compound.nunique())
out["dose_response_median_rho"] = round(float(dr.rho.median()), 3)
out["dose_response_median_rho_per_concept"] = dr.groupby("concept")["rho"].median().round(3).to_dict()
# expected-direction sign concordance for primary links among >=3-dose compounds
dir_links = dir_res[["concept", "moa", "direction"]]
mdr = dr.merge(dir_links, on=["concept", "moa"], how="inner").copy()
mdr["expected_sign"] = np.where(mdr.direction == "down", -1.0, 1.0)
mdr["consistent"] = np.sign(mdr.rho) == mdr.expected_sign
dr_link = (
    mdr.groupby(["concept", "moa", "direction"])
    .agg(n_compounds=("compound", "nunique"), n_series=("rho", "size"), median_rho=("rho", "median"), frac_consistent=("consistent", "mean"))
    .reset_index()
)
dr_link.round(3).to_csv(f"{ROOT}/experiments/day3/dose_response_link_summary.csv", index=False)
out["dose_response_link_series"] = int(len(mdr))
out["dose_response_link_frac_consistent_pooled"] = round(float(mdr.consistent.mean()), 3) if len(mdr) else None
out["dose_response_link_median_rho_pooled"] = round(float(mdr.rho.median()), 3) if len(mdr) else None

import json
with open(f"{ROOT}/experiments/day3/day3_summary.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print(json.dumps(out, indent=2, default=str))

# Print compact tables for report writing
print("\nLINK CHECKS (directional):")
print(dir_res[["concept", "moa", "direction", "auc_other_oriented", "q_other", "auc_dmso_oriented", "q_dmso", "mean_z_moa"]].sort_values("moa").to_string(index=False))
print("\nEXPLORATORY:")
print(expl_res[["concept", "moa", "auc_other_oriented", "q_other", "auc_dmso_oriented", "q_dmso"]].to_string(index=False))
print("\nCONCEPT CLASS Z-SCORE MEANS:")
print(class_means.round(2).to_string())
print("\nDOSE RESPONSE per concept median rho:")
print(dr.groupby("concept")["rho"].median().round(3).sort_values().to_string())
print("\nDOSE LINK SUMMARY:")
print(dr_link.round(3).to_string(index=False))
