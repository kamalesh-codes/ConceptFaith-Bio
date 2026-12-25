#!/usr/bin/env python3
"""H5 profile-level robustness: stain-intensity multiplicative jitter.

For primary split test wells, multiply raw mean-profile intensity columns
containing each channel token (CorrDAPI, CorrTub, CorrActin) by independent
log-uniform factors in [0.85, 1.15] (5 draws), then apply the saved
training-fold preprocessing and model weights. Reports accuracy and macro-F1
for BB-LR, BB-MLP, vCBM, mCBM, and link concordance for vCBM/mCBM.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model_utils import CONCEPTS, DMSO, ROOT, RUNS, apply_preprocess, load_table, save_json
from run_profile_models import CBMEncoder, MLPBB
from compute_faithfulness_metrics import auc_fast, load_links, macro_f1_counts

OUT = ROOT / "experiments/metrics/primary"
PGCBM_RUNS = ROOT / "experiments/pgcbm_runs"
N_DRAWS = 5


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main(models=None, out_dir=None):
    out = Path(out_dir) if out_dir else OUT
    out.mkdir(parents=True, exist_ok=True)
    models = models or ["BB-LR", "BB-MLP", "vCBM", "mCBM"]
    df, feature_cols, _ = load_table()
    feats_raw = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    feats_raw[:, feature_cols.index("cell_density_feature")] = df["cell_density_feature"].to_numpy() if False else feats_raw[:, feature_cols.index("cell_density_feature")]
    classes13 = sorted([c for c in df["label"].unique() if c != DMSO]) + [DMSO]
    y_all = np.array([classes13.index(x) for x in df["label"]])
    fold_col = "primary_fold"
    df[fold_col] = df[fold_col].astype(int)
    links = load_links()
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    # feature preprocessing helper
    def prep_for_model(model_name, X_raw, fold):
        if model_name in ("BB-LR", "CO-TRUE"):
            z = np.load(RUNS / "primary/models" / f"{model_name}_fold{fold}_seed0.npz", allow_pickle=True)
            pp = {"lower": z["lower"], "upper": z["upper"], "mu": z["mu"], "sd": z["sd"]}
            Xp = apply_preprocess(X_raw, pp)
            coef = z["coef"]
            intercept = z["intercept"]
            cl = z["classes"].astype(int)
            logits_full = np.zeros((len(Xp), 13))
            logits_full[:, cl] = Xp @ coef[cl].T + intercept[cl]
            return logits_full, None
        elif model_name == "BB-MLP":
            payload = torch.load(RUNS / "primary/models" / f"BB-MLP_fold{fold}_seed0.pt", map_location="cpu", weights_only=False)
            Xp = apply_preprocess(X_raw, payload["pp"])
            model = MLPBB(payload["in_dim"], payload["n_classes"])
            model.load_state_dict(payload["state_dict"])
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(Xp, dtype=torch.float32)).numpy()
            return logits, None
        else:
            if model_name == "PG-CBM":
                ckpt_path = PGCBM_RUNS / "primary" / "checkpoints" / "PG-CBM" / f"fold{fold}_seed0.pt"
            else:
                ckpt_path = RUNS / "primary/models" / f"{model_name}_fold{fold}_seed0.pt"
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            Xp = apply_preprocess(X_raw, payload["pp_x"])
            model = CBMEncoder(payload["in_dim"], payload["n_concepts"], payload["n_classes"], hidden=128)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            with torch.no_grad():
                c_hat = model.concepts(torch.tensor(Xp, dtype=torch.float32)).numpy()
            logits = c_hat @ np.asarray(payload["head_coef"]).T + np.asarray(payload["head_int"])
            return logits, c_hat

    # verify clean predictions reproduce OOF
    channel_cols = {}
    for tok in ["DAPI", "Tub", "Actin"]:
        token = {"DAPI": "CorrDAPI", "Tub": "CorrTub", "Actin": "CorrActin"}[tok]
        channel_cols[tok] = [i for i, c in enumerate(feature_cols) if token in c]
    # note the feature table's first 516 columns are mean profile features; extra is cell_density_feature at end
    rng = np.random.default_rng(20261221 + 555)
    robust = {"description": "Primary split test wells; multiplicative log-uniform [0.85,1.15] jitter applied independently to all DAPI/CorrDAPI, Tub/CorrTub, Actin/CorrActin raw intensity columns; 5 draws; saved training-fold preprocessing/models; seed 0.", "models": {}}
    for model_name in models:
        # clean predictions
        clean_probs = {fold: None for fold in range(4)}
        test_masks = {}
        for fold in range(4):
            test_mask = (~df["is_dmso"]) & (df[fold_col] == fold)
            test_masks[fold] = test_mask
            idx = np.where(test_mask.to_numpy())[0]
            logits_clean, _ = prep_for_model(model_name, feats_raw[idx], fold)
            clean_probs[fold] = (idx, softmax(logits_clean))
        # clean full treated OOF probs
        oof_probs = np.zeros((302, 13))
        y_oof = []
        for fold in range(4):
            idx, pr = clean_probs[fold]
            y_oof.extend(y_all[idx])
            # map into pooled order by building later
        # build pooled arrays in fold order
        pooled_y = []
        pooled_clean = []
        for fold in range(4):
            idx, pr = clean_probs[fold]
            pooled_y.append(y_all[idx])
            pooled_clean.append(pr)
        pooled_y = np.concatenate(pooled_y)
        pooled_clean = np.vstack(pooled_clean)
        proba12 = pooled_clean.copy(); proba12[:, classes13.index(DMSO)] = -np.inf
        clean_mf1 = macro_f1_counts(pooled_y, np.argmax(proba12, axis=1), 13, list(range(12)))
        clean_acc = float((np.argmax(proba12, axis=1) == pooled_y).mean())
        # compare to OOF stored probs
        oof_path = (PGCBM_RUNS / "primary" if model_name == "PG-CBM" else RUNS / "primary") / f"{model_name}_oof_probs.csv"
        oof_file = pd.read_csv(oof_path)
        oof_file = oof_file[oof_file["seed"] == 0]
        stored = oof_file[[f"p_{c}" for c in classes13]].to_numpy()
        max_diff = float(np.abs(stored - pooled_clean).max()) if stored.shape == pooled_clean.shape else None
        draw_metrics = []
        concept_draws = []
        for draw in range(N_DRAWS):
            probs_draw = []
            c_hat_pool = []
            for fold in range(4):
                idx = np.where(test_masks[fold].to_numpy())[0]
                Xj = feats_raw[idx].copy()
                for tok in ["DAPI", "Tub", "Actin"]:
                    factors = np.exp(rng.uniform(np.log(0.85), np.log(1.15), size=(len(idx), 1)))
                    cols = channel_cols[tok]
                    # only apply to columns that exist in feats_raw (cell_density col not in channel cols)
                    Xj[:, cols] = Xj[:, cols] * factors
                logits_j, c_hat_j = prep_for_model(model_name, Xj, fold)
                probs_draw.append(softmax(logits_j))
                if c_hat_j is not None:
                    c_hat_pool.append(c_hat_j)
            probs_draw = np.vstack(probs_draw)
            proba12_d = probs_draw.copy(); proba12_d[:, classes13.index(DMSO)] = -np.inf
            mf1_d = macro_f1_counts(pooled_y, np.argmax(proba12_d, axis=1), 13, list(range(12)))
            acc_d = float((np.argmax(proba12_d, axis=1) == pooled_y).mean())
            draw_metrics.append({"draw": draw, "macro_f1_12": float(mf1_d), "accuracy_12": float(acc_d)})
            if c_hat_pool:
                # link concordance using raw c_hat; fold-wise standardization for pooling
                # load fold train mean/sd from OOF concepts file
                cdf_path = (PGCBM_RUNS / "primary" if model_name == "PG-CBM" else RUNS / "primary") / f"{model_name}_oof_concepts.csv"
                oof_c = pd.read_csv(cdf_path)
                oof_c = oof_c[oof_c["seed"] == 0].reset_index(drop=True)
                zhat_list = []
                for fi, fold in enumerate(range(4)):
                    sub = oof_c[oof_c["fold"] == fold]
                    mu = np.array([sub[f"train_mean_c_hat_{c}"].iloc[0] for c in CONCEPTS])
                    sd = np.array([sub[f"train_sd_c_hat_{c}"].iloc[0] for c in CONCEPTS])
                    zhat_list.append((c_hat_pool[fi] - mu) / sd)
                zhat = np.vstack(zhat_list)
                moa_vec = []
                for fold in range(4):
                    idx = np.where(test_masks[fold].to_numpy())[0]
                    moa_vec.extend(df.iloc[idx]["moa"].tolist())
                moa_vec = np.array(moa_vec)
                aucs = []
                for _, l in dir_links.iterrows():
                    j = CONCEPTS.index(l["concept"])
                    raw = auc_fast(moa_vec == l["moa"], zhat[:, j])
                    aucs.append(raw if l["direction"] == "up" else 1 - raw)
                aucs = np.array(aucs)
                concept_draws.append({"draw": draw, "concordance": float((aucs > 0.5).mean()), "mean_oriented_auc": float(aucs.mean())})
        mean_mf1 = float(np.mean([d["macro_f1_12"] for d in draw_metrics]))
        sd_mf1 = float(np.std([d["macro_f1_12"] for d in draw_metrics], ddof=1))
        mean_acc = float(np.mean([d["accuracy_12"] for d in draw_metrics]))
        sd_acc = float(np.std([d["accuracy_12"] for d in draw_metrics], ddof=1))
        entry = {
            "clean_macro_f1_12": float(clean_mf1), "clean_accuracy_12": clean_acc,
            "jitter_macro_f1_12_mean": mean_mf1, "jitter_macro_f1_12_sd": sd_mf1,
            "jitter_accuracy_12_mean": mean_acc, "jitter_accuracy_12_sd": sd_acc,
            "macro_f1_drop_mean": float(clean_mf1 - mean_mf1),
            "accuracy_drop_mean": float(clean_acc - mean_acc),
            "n_draws": N_DRAWS,
            "draws": draw_metrics,
            "max_abs_prob_diff_vs_saved_oof": max_diff,
        }
        if concept_draws:
            entry["link_concordance_clean"] = None  # clean values reported in H3 from official OOF z_hat
            entry["link_concordance_jitter_mean"] = float(np.mean([d["concordance"] for d in concept_draws]))
            entry["link_mean_oriented_auc_jitter_mean"] = float(np.mean([d["mean_oriented_auc"] for d in concept_draws]))
            entry["link_draws"] = concept_draws
        robust["models"][model_name] = entry
        print(model_name, "clean mf1/acc=%.3f/%.3f jitter mf1=%.3f±%.3f acc=%.3f±%.3f maxdiff=%s" % (
            clean_mf1, clean_acc, mean_mf1, sd_mf1, mean_acc, sd_acc, str(max_diff)), flush=True)
    save_json(robust, out / "h5_robustness_jitter.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="BB-LR,BB-MLP,vCBM,mCBM,PG-CBM")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    main([m.strip() for m in args.models.split(",") if m.strip()], args.out_dir)
