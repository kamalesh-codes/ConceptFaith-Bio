#!/usr/bin/env python3
"""Train black-box and concept-bottleneck models on frozen image embeddings (protocol v3.0).

Input: ``experiments/embeddings/<backbone>_well_means.npz`` (632 wells x d, produced by
``scripts/prepare_embedding_well_means.py``) + the frozen 14 concepts
(``experiments/concept-features.csv``) + the frozen primary compound-grouped folds.

Models (protocol v3.0, §12 row dated 2026-12-26):
  EB-LR   L2 multinomial LR on standardized embeddings (inner-CV C) — black-box reference
  EB-CBM  training-fold PCA-128 -> CBMEncoder(128) -> 14 concepts -> linear head, joint (mode vCBM)
  EB-mCBM same encoder trained on concepts only, then LR head on predicted concepts (mode encoder)

Preprocessing per outer fold is the profile pipeline's ``fit_preprocess`` (1/99 clip + z-score);
the bottleneck models then apply a PCA to 128 components fitted on the standardized outer-training
rows only. Everything else (13 classes with DMSO last, inner compound-disjoint folds, schedule,
seeds) is the profile pipeline's code, imported from ``scripts/run_profile_models.py``.

Outputs: experiments/runs/image_embedding/<backbone>/{model}_oof_concepts.csv,
{model}_oof_probs.csv, model_training_meta.json  (new, non-frozen).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_profile_models as R  # noqa: E402  (reuse the frozen training code)
import torch  # noqa: E402  (also imported by run_profile_models)
from model_utils import (  # noqa: E402
    CONCEPTS,
    DMSO,
    apply_preprocess,
    encode_labels,
    fit_preprocess,
    make_inner_compound_folds,
    save_json,
)

EMB = ROOT / "experiments/embeddings"
OUTROOT = ROOT / "experiments/runs/image_embedding"
PCA_DIM = 128  # protocol v3.0, fixed a priori


def load_embedding_table(backbone: str):
    """Return (df, X, concepts) with X aligned row-by-row to the frozen 632-well table."""
    z = np.load(EMB / f"{backbone}_well_means.npz", allow_pickle=True)
    X = z["X"].astype(np.float64)
    keys = z["key"].astype(str)
    meta = pd.read_csv(ROOT / "experiments/splits/wells_632_metadata.csv")
    feat = pd.read_csv(ROOT / "experiments/concept-features.csv")
    meta["key"] = meta["Image_Metadata_Plate"].astype(str) + "|" + meta["Image_Metadata_Well"].astype(str)
    feat["key"] = feat["Image_Metadata_Plate"].astype(str) + "|" + feat["Image_Metadata_Well"].astype(str)
    df = meta.merge(feat[["key"] + CONCEPTS], on="key", how="left", validate="1:1")
    assert len(df) == 632 and df[CONCEPTS].notna().all().all()
    # align embeddings to df order
    pos = {k: i for i, k in enumerate(keys)}
    assert set(keys) == set(df["key"]), "embedding keys != frozen 632-well keys"
    order = np.array([pos[k] for k in df["key"]])
    X = X[order]
    df = df.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    assert np.isfinite(X).all()
    concepts = df[CONCEPTS].to_numpy(dtype=np.float64)
    return df, X, concepts


def fit_pca(Xtr_std: np.ndarray, Xte_std: np.ndarray, k: int = PCA_DIM):
    """PCA fitted on the standardized outer-training rows only (protocol v3.0, fixed k)."""
    k = int(min(k, Xtr_std.shape[1], Xtr_std.shape[0] - 1))
    pca = PCA(n_components=k, svd_solver="full")
    return pca.fit_transform(Xtr_std), pca.transform(Xte_std), pca


def pooled_metrics(y, pred, labels12):
    return {
        "macro_f1_12": float(f1_score(y, pred, labels=labels12, average="macro", zero_division=0)),
        "accuracy_12": float((np.asarray(y) == np.asarray(pred)).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_b_perchannel_pct_t256")
    ap.add_argument("--models", default="EB-LR,EB-CBM,EB-mCBM")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--debug-fast", action="store_true")
    args = ap.parse_args()
    models_to_run = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.debug_fast:
        args.max_epochs, args.patience, seeds = 40, 10, seeds[:1]

    t0 = time.time()
    df, X, concepts = load_embedding_table(args.backbone)
    classes13, classes12 = None, None
    classes = sorted(df["label"].unique().tolist())
    classes12 = [c for c in classes if c != DMSO]
    classes13 = classes12 + [DMSO]
    assert len(classes12) == 12 and classes13[-1] == DMSO
    y13_all = encode_labels(df["label"].to_numpy(), classes13)
    dmso_idx = len(classes13) - 1
    df["primary_fold"] = df["primary_fold"].astype(int)
    outer_folds = [int(x) for x in sorted(df.loc[~df["is_dmso"], "primary_fold"].unique().tolist())]
    assert outer_folds == [0, 1, 2, 3], outer_folds

    out_dir = OUTROOT / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[embedding] backbone={args.backbone} d={X.shape[1]} models={models_to_run} seeds={seeds}")
    print(f"[embedding] n={len(df)} treated={int((~df['is_dmso']).sum())} folds={outer_folds}")

    meta_log = {
        "backbone": args.backbone,
        "protocol": "protocol v3.0 (protocol.md §12, 2026-12-26)",
        "feature_input": f"frozen field embeddings, well mean over 4 fields, d={X.shape[1]}",
        "pca_dim": PCA_DIM,
        "models": models_to_run,
        "seeds": seeds,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "classes13": classes13,
        "DMSO_index": dmso_idx,
        "per_fold": {},
        "learnability": {},
    }

    for model_name in models_to_run:
        t_model = time.time()
        oof_rows, concept_rows = [], []
        meta_log["per_fold"][model_name] = {}
        model_seeds = [0] if model_name == "EB-LR" else seeds

        for fold in outer_folds:
            test_mask = (~df["is_dmso"]) & (df["primary_fold"] == fold)
            train_mask = ~test_mask
            train_df = df[train_mask].copy()
            y_train_all = y13_all[train_mask.to_numpy()]
            y_test = y13_all[test_mask.to_numpy()]
            assert len(set(y_train_all.tolist())) == 13
            inner_fold = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * fold + 7)
            meta_log["per_fold"][model_name][f"fold_{fold}"] = {}

            for seed in model_seeds:
                key = f"fold_{fold}_seed_{seed}"
                meta_log["per_fold"][model_name][f"fold_{fold}"][key] = {}

                if model_name == "EB-LR":
                    Xo = X[train_mask.to_numpy()]
                    best_C, best_score, cresults = None, -1.0, {}
                    for C in R.C_GRID:
                        scores = []
                        for f in range(3):
                            val = inner_fold == f
                            tr = ~val
                            pp = fit_preprocess(Xo[tr])
                            Xtr = apply_preprocess(Xo[tr], pp)
                            Xval = apply_preprocess(Xo[val], pp)
                            proba_inner, _ = R.lr_fit_predict(Xtr, y_train_all[tr], Xval, C, 13, seed=seed)
                            scores.append(R.macro_f1_13(y_train_all[val], np.argmax(proba_inner, axis=1), 13))
                        sc = float(np.mean(scores))
                        cresults[str(C)] = sc
                        if sc > best_score:
                            best_score, best_C = sc, C
                    pp = fit_preprocess(Xo)
                    Xtr = apply_preprocess(Xo, pp)
                    Xte = apply_preprocess(X[test_mask.to_numpy()], pp)
                    proba, clf = R.lr_fit_predict(Xtr, y_train_all, Xte, best_C, 13, seed=seed)
                    meta_log["per_fold"][model_name][f"fold_{fold}"][key] = {
                        "best_C": best_C, "inner_macro_f1": best_score, "C_results": cresults,
                        "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
                    }

                elif model_name in ("EB-CBM", "EB-mCBM"):
                    Xo = X[train_mask.to_numpy()]
                    Co = concepts[train_mask.to_numpy()]
                    val_inner, tr_inner = inner_fold == 0, inner_fold != 0
                    # inner preprocessing: clip/z-score -> PCA (both fitted on inner-train only)
                    pp_inner_x = fit_preprocess(Xo[tr_inner])
                    pp_inner_c = fit_preprocess(Co[tr_inner])
                    Xtr_in = apply_preprocess(Xo[tr_inner], pp_inner_x)
                    Xval_in = apply_preprocess(Xo[val_inner], pp_inner_x)
                    Xtr_in, Xval_in, pca_inner = fit_pca(Xtr_in, Xval_in)
                    ctr_in = apply_preprocess(Co[tr_inner], pp_inner_c)
                    cval_in = apply_preprocess(Co[val_inner], pp_inner_c)
                    if model_name == "EB-CBM":
                        model_inner = R.CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
                        model_inner, best_epoch, trace = R.train_neural(
                            model_inner, Xtr_in, y_train_all[tr_inner], ctr_in,
                            Xval_in, y_train_all[val_inner], cval_in, 13,
                            seed=seed, epochs=args.max_epochs, patience=args.patience,
                            mode="vCBM", lam=1.0)
                    else:
                        model_inner = R.CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
                        model_inner, best_epoch, trace = R.train_neural(
                            model_inner, Xtr_in, None, ctr_in, Xval_in, None, cval_in, 13,
                            seed=seed, epochs=args.max_epochs, patience=args.patience, mode="encoder")
                    # final preprocessing on the whole outer training set
                    pp_x = fit_preprocess(Xo)
                    pp_c = fit_preprocess(Co)
                    Xtr_std = apply_preprocess(Xo, pp_x)
                    Xte_std = apply_preprocess(X[test_mask.to_numpy()], pp_x)
                    Xtr, Xte, pca_final = fit_pca(Xtr_std, Xte_std)
                    ctr = apply_preprocess(Co, pp_c)
                    z_true_test = apply_preprocess(concepts[test_mask.to_numpy()], pp_c)
                    model_final = R.CBMEncoder(Xtr.shape[1], len(CONCEPTS), 13, hidden=128)
                    if model_name == "EB-CBM":
                        model_final = R.train_fixed_epochs(
                            model_final, Xtr, y_train_all, ctr, 13, seed=seed,
                            epochs=best_epoch, mode="vCBM", lam=1.0)
                        proba, c_hat = R.predict_probs_torch(model_final, Xte, mode="vCBM")
                        with torch.no_grad():
                            c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                        head_coef = model_final.head.weight.detach().cpu().numpy()
                        head_int = model_final.head.bias.detach().cpu().numpy()
                    else:
                        model_final = R.train_fixed_epochs(
                            model_final, Xtr, None, ctr, 13, seed=seed, epochs=best_epoch, mode="encoder")
                        with torch.no_grad():
                            c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                            c_hat_test = model_final.concepts(torch.tensor(Xte, dtype=torch.float32)).numpy()
                        with torch.no_grad():
                            c_hat_in_tr = model_inner.concepts(torch.tensor(Xtr_in, dtype=torch.float32)).numpy()
                            c_hat_in_val = model_inner.concepts(torch.tensor(Xval_in, dtype=torch.float32)).numpy()
                        best_C, best_head_score, c_results = None, -1.0, {}
                        for C in R.C_GRID:
                            proba_in, _ = R.lr_fit_predict(c_hat_in_tr, y_train_all[tr_inner], c_hat_in_val, C, 13, seed=seed)
                            sc = R.macro_f1_13(y_train_all[val_inner], np.argmax(proba_in, axis=1), 13)
                            c_results[str(C)] = sc
                            if sc > best_head_score:
                                best_head_score, best_C = sc, C
                        proba, clf_head = R.lr_fit_predict(c_hat_train, y_train_all, c_hat_test, best_C, 13, seed=seed)
                        c_hat = c_hat_test
                        classes_clf = clf_head.classes_.astype(int)
                        head_coef = np.zeros((13, len(CONCEPTS)))
                        head_coef[classes_clf, :] = clf_head.coef_
                        head_int = np.zeros(13)
                        head_int[classes_clf] = clf_head.intercept_
                        meta_log["per_fold"][model_name][f"fold_{fold}"][key]["head_C"] = best_C
                        meta_log["per_fold"][model_name][f"fold_{fold}"][key]["head_inner_macro_f1"] = best_head_score

                    cmean_hat = c_hat_train.mean(axis=0)
                    csd_hat = c_hat_train.std(axis=0, ddof=0)
                    csd_hat = np.where(csd_hat == 0, 1.0, csd_hat)
                    z_hat_train = (c_hat_train - cmean_hat) / csd_hat
                    cq10_hat = np.percentile(z_hat_train, 10, axis=0)
                    cq90_hat = np.percentile(z_hat_train, 90, axis=0)
                    meta_log["per_fold"][model_name][f"fold_{fold}"][key].update({
                        "best_epoch": int(best_epoch),
                        "inner_val_metric": float(min(t["val_metric"] for t in trace)),
                        "pca_explained_variance_ratio_sum": float(pca_final.explained_variance_ratio_.sum()),
                        "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
                    })
                    for i_local, idx_global in enumerate(np.where(test_mask.to_numpy())[0]):
                        row = {
                            "plate": df.iloc[idx_global]["plate"], "well": df.iloc[idx_global]["well"],
                            "compound": df.iloc[idx_global]["compound"],
                            "concentration": df.iloc[idx_global]["concentration"],
                            "treatment_id": df.iloc[idx_global]["treatment_id"],
                            "moa": df.iloc[idx_global]["moa"],
                            "fold": fold, "seed": seed, "y_true_idx": int(y_test[i_local]),
                        }
                        for j, c in enumerate(CONCEPTS):
                            row[f"c_hat_{c}"] = float(c_hat[i_local, j])
                            row[f"z_hat_{c}"] = float((c_hat[i_local, j] - cmean_hat[j]) / csd_hat[j])
                            row[f"z_true_{c}"] = float(z_true_test[i_local, j])
                            row[f"train_mean_c_hat_{c}"] = float(cmean_hat[j])
                            row[f"train_sd_c_hat_{c}"] = float(csd_hat[j])
                            row[f"train_q10_z_hat_{c}"] = float(cq10_hat[j])
                            row[f"train_q90_z_hat_{c}"] = float(cq90_hat[j])
                        concept_rows.append(row)

                test_indices = np.where(test_mask.to_numpy())[0]
                pred13 = np.argmax(proba, axis=1)
                proba12 = proba.copy()
                proba12[:, dmso_idx] = -np.inf
                pred12 = np.argmax(proba12, axis=1)
                for i_local, idx_global in enumerate(test_indices):
                    r = df.iloc[idx_global]
                    row = {
                        "plate": r["plate"], "well": r["well"], "compound": r["compound"],
                        "concentration": r["concentration"], "treatment_id": r["treatment_id"],
                        "moa": r["moa"], "fold": fold, "seed": seed,
                        "y_true_idx": int(y_test[i_local]),
                        "y_true_label": classes13[int(y_test[i_local])],
                        "pred_idx_13": int(pred13[i_local]),
                        "pred_label_13": classes13[int(pred13[i_local])],
                        "pred_label_12": classes13[int(pred12[i_local])],
                    }
                    for j, cname in enumerate(classes13):
                        row[f"p_{cname}"] = float(proba[i_local, j])
                    oof_rows.append(row)

        oof_df = pd.DataFrame(oof_rows)
        oof_df.to_csv(out_dir / f"{model_name}_oof_probs.csv", index=False)
        if model_name in ("EB-CBM", "EB-mCBM"):
            pd.DataFrame(concept_rows).to_csv(out_dir / f"{model_name}_oof_concepts.csv", index=False)
        # pooled OOF learnability (12-class, over all folds/seeds)
        per_seed = {}
        for s, sub in oof_df.groupby("seed"):
            per_seed[int(s)] = pooled_metrics(sub["y_true_idx"].to_numpy(),
                                               sub["pred_label_12"].map(classes13.index).to_numpy(),
                                               list(range(12)))
        macro = float(np.mean([v["macro_f1_12"] for v in per_seed.values()]))
        acc = float(np.mean([v["accuracy_12"] for v in per_seed.values()]))
        meta_log["learnability"][model_name] = {
            "macro_f1_12_mean_over_seeds": macro, "accuracy_12_mean_over_seeds": acc,
            "per_seed": per_seed, "n_seeds": len(per_seed),
        }
        print(f"[embedding] {model_name}: macro-F1(12)={macro:.4f} acc(12)={acc:.4f} "
              f"seeds={len(per_seed)} ({time.time() - t_model:.1f}s)")

    meta_log["elapsed_sec"] = time.time() - t0
    save_json(meta_log, out_dir / "model_training_meta.json")
    print(f"[embedding] done {args.backbone} in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
