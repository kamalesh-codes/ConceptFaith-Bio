#!/usr/bin/env python3
"""H3 held-out-MoA analysis (12 folds).

For each held-out MoA, train a concept-only encoder MLP (517 mean features ->
14 concepts) on wells of the other 11 MoA classes only (no held-out class and
no DMSO supervision), then evaluate pre-registered directional concept links
for the held-out class using predicted concepts (and true concepts as oracle)
separating held-out wells from (a) other treated MoA wells and (b) DMSO wells.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model_utils import (
    CONCEPTS,
    DMSO,
    EXPERIMENTS,
    ROOT,
    apply_preprocess,
    fit_preprocess,
    load_table,
    make_inner_compound_folds,
    save_json,
    set_torch_seed,
)
from run_profile_models import CBMEncoder, train_fixed_epochs, train_neural
from compute_faithfulness_metrics import auc_fast, load_links

OUT = ROOT / "experiments/runs/heldout_moa"
MET = ROOT / "experiments/metrics/heldout_moa"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)
    links = load_links()
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    df, feature_cols, _ = load_table()
    feats = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    concepts = np.asarray(df[CONCEPTS].to_numpy(dtype=np.float64))
    folds_df = pd.read_csv(EXPERIMENTS / "splits/heldout_moa_folds.csv")
    all_rows = []
    summary = {"description": "Concept-only encoder (517->128->14, MSE) trained per held-out MoA on other 11 treated classes only; DMSO excluded from training; seed 0.", "folds": {}}
    t0 = pd.Timestamp.now()
    for _, fr in folds_df.iterrows():
        moa_held = fr["moa"]
        fold = int(fr["heldout_fold"])
        train_mask = (~df["is_dmso"]) & (df["moa"] != moa_held)
        test_mask = (~df["is_dmso"]) & (df["moa"] == moa_held)
        dmso_mask = df["is_dmso"]
        train_df = df[train_mask].copy()
        Xo = feats[train_mask.to_numpy()]
        Co = concepts[train_mask.to_numpy()]
        y_dummy = np.zeros(len(Xo), dtype=int)
        inner_fold = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * fold + 7)
        val_inner = inner_fold == 0
        tr_inner = ~val_inner
        pp_x_in = fit_preprocess(Xo[tr_inner])
        pp_c_in = fit_preprocess(Co[tr_inner])
        Xtr_in = apply_preprocess(Xo[tr_inner], pp_x_in)
        Xval_in = apply_preprocess(Xo[val_inner], pp_x_in)
        ctr_in = apply_preprocess(Co[tr_inner], pp_c_in)
        cval_in = apply_preprocess(Co[val_inner], pp_c_in)
        model_inner = CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
        model_inner, best_epoch, trace = train_neural(
            model_inner, Xtr_in, None, ctr_in, Xval_in, None, cval_in, 13,
            seed=0, epochs=200, patience=25, mode="encoder",
        )
        pp_x = fit_preprocess(Xo)
        pp_c = fit_preprocess(Co)
        Xtr = apply_preprocess(Xo, pp_x)
        ctr = apply_preprocess(Co, pp_c)
        model_final = CBMEncoder(Xtr.shape[1], len(CONCEPTS), 13, hidden=128)
        model_final = train_fixed_epochs(
            model_final, Xtr, None, ctr, 13, seed=0, epochs=best_epoch, mode="encoder",
        )
        # predict all wells (treated + DMSO) with this fold's model
        X_all = apply_preprocess(feats, pp_x)
        with torch.no_grad():
            c_hat_all = model_final.concepts(torch.tensor(X_all, dtype=torch.float32)).numpy()
        with torch.no_grad():
            c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
        mu_hat = c_hat_train.mean(axis=0)
        sd_hat = c_hat_train.std(axis=0, ddof=0)
        sd_hat = np.where(sd_hat == 0, 1.0, sd_hat)
        z_hat_all = (c_hat_all - mu_hat) / sd_hat
        z_true_all = apply_preprocess(concepts, pp_c)
        is_treated = (~df["is_dmso"]).to_numpy()
        y_held = (df["moa"].to_numpy() == moa_held)
        y_other_treated = is_treated & (~y_held)
        y_dmso = dmso_mask.to_numpy()
        # evaluate links for this heldout MoA
        sub_links = dir_links[dir_links["moa"] == moa_held]
        for kind, zmat in [("model_activation", z_hat_all), ("true_concept", z_true_all)]:
            for _, l in sub_links.iterrows():
                j = CONCEPTS.index(l["concept"])
                sign = 1.0 if l["direction"] == "up" else -1.0
                # vs other treated wells (heldout + other treated subset)
                mask_other = y_held | y_other_treated
                y_ind = y_held[mask_other].astype(bool)
                x = zmat[mask_other, j]
                raw_other = auc_fast(y_ind, x)
                ori_other = raw_other if sign > 0 else 1 - raw_other
                # vs DMSO
                mask_dmso = y_held | y_dmso
                y_ind_d = y_held[mask_dmso].astype(bool)
                x_d = zmat[mask_dmso, j]
                raw_dmso = auc_fast(y_ind_d, x_d)
                ori_dmso = raw_dmso if sign > 0 else 1 - raw_dmso
                all_rows.append({
                    "heldout_moa": moa_held, "fold": fold, "kind": kind,
                    "concept": l["concept"], "direction": l["direction"],
                    "n_heldout_wells": int(y_held.sum()),
                    "auc_raw_other": raw_other, "auc_oriented_other": ori_other,
                    "auc_raw_dmso": raw_dmso, "auc_oriented_dmso": ori_dmso,
                })
        # permutation null for this heldout class: shuffle which compounds are held out among treated compounds
        lines = []
        treated_comp = df.loc[~df["is_dmso"], ["compound", "moa"]].drop_duplicates()
        comps = treated_comp["compound"].to_numpy()
        held_compounds = set(treated_comp.loc[treated_comp["moa"] == moa_held, "compound"])
        n_held_comp = len(held_compounds)
        comp_to_rows = {c: np.where(df["compound"].to_numpy() == c)[0] for c in comps}
        rng = np.random.default_rng(20261221 + 1000 + fold)
        n_perm = 500
        null_mean = []
        treated_mask = (~df["is_dmso"]).to_numpy()
        for p in range(n_perm):
            perm_comps = set(rng.choice(comps, size=n_held_comp, replace=False))
            y_perm = np.zeros(len(df), dtype=bool)
            for c in perm_comps:
                y_perm[comp_to_rows[c]] = True
            y_perm = y_perm & treated_mask
            vals = []
            for kind, zmat in [("model_activation", z_hat_all)]:
                for _, l in sub_links.iterrows():
                    j = CONCEPTS.index(l["concept"])
                    sign = 1.0 if l["direction"] == "up" else -1.0
                    # compare permuted held-out compound set against all other treated wells
                    mask_other = treated_mask
                    raw = auc_fast(y_perm[mask_other], zmat[mask_other, j])
                    if np.isnan(raw):
                        continue
                    vals.append(raw if sign > 0 else 1 - raw)
            if vals:
                null_mean.append(float(np.mean(vals)))
        # observed per-class mean oriented AUC for model activation vs other treated
        obs_vals = []
        for _, l in sub_links.iterrows():
            j = CONCEPTS.index(l["concept"])
            sign = 1.0 if l["direction"] == "up" else -1.0
            raw = auc_fast(y_held[treated_mask], z_hat_all[treated_mask, j])
            if not np.isnan(raw):
                obs_vals.append(raw if sign > 0 else 1 - raw)
        obs_mean = float(np.mean(obs_vals)) if obs_vals else float("nan")
        p_perm = float((1 + np.sum(np.asarray(null_mean) >= obs_mean)) / (1 + len(null_mean))) if (obs_vals and null_mean) else float("nan")
        summary["folds"][moa_held] = {
            "fold": fold,
            "n_heldout_wells": int(y_held.sum()),
            "n_links": int(len(sub_links)),
            "train_n_wells": int(train_mask.sum()),
            "best_epoch": int(best_epoch),
            "observed_mean_oriented_model_vs_other": obs_mean,
            "p_perm_ge_observed_vs_other": p_perm,
            "null_mean_oriented_model": float(np.mean(null_mean)) if null_mean else float("nan"),
            "null_sd_oriented_model": float(np.std(null_mean)) if null_mean else float("nan"),
        }
        print(f"heldout {moa_held} fold {fold}: links={len(sub_links)} best_epoch={best_epoch}", flush=True)
    adf = pd.DataFrame(all_rows)
    adf.to_csv(MET / "link_concordance_heldout_moa.csv", index=False)
    # aggregate per heldout MoA and kind
    agg = []
    for (moa_h, kind), g in adf.groupby(["heldout_moa", "kind"]):
        for col in ["other", "dmso"]:
            agg.append({
                "heldout_moa": moa_h, "kind": kind,
                "comparison": "vs_other_treated" if col == "other" else "vs_DMSO",
                "n_links": len(g),
                "concordance": float((g[f"auc_oriented_{col}"] > 0.5).mean()),
                "mean_oriented_auc": float(g[f"auc_oriented_{col}"].mean()),
            })
    agg_df = pd.DataFrame(agg)
    agg_df.to_csv(MET / "heldout_moa_summary.csv", index=False)
    # macro-average across classes with primary links (8 classes) for model_activation and true_concept
    macro = {}
    for kind in ["model_activation", "true_concept"]:
        for comp_name, label in [("other", "vs_other_treated"), ("dmso", "vs_DMSO")]:
            sub = agg_df[(agg_df["kind"] == kind) & (agg_df["comparison"] == label)]
            macro[f"{kind}:{label}"] = {
                "n_classes": len(sub),
                "mean_of_class_mean_oriented_auc": float(sub["mean_oriented_auc"].mean()),
                "mean_of_class_concordance": float(sub["concordance"].mean()),
            }
    summary["macro"] = macro
    summary["elapsed_sec"] = (pd.Timestamp.now() - t0).total_seconds()
    save_json(summary, MET / "heldout_moa_summary.json")
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
