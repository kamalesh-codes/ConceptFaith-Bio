#!/usr/bin/env python3
"""H1 concept-shuffle control (primary split).

Trains vCBM and mCBM with each concept target column independently permuted
across outer-training wells (fixed per fold/seed), plus CO-TRUE with permuted
concept columns, and a task-label-permutation baseline. Saves OOF probabilities
to experiments/runs/primary/<model>_shuffle_oof_probs.csv and a JSON summary.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from model_utils import (
    CONCEPTS,
    DMSO,
    RUNS,
    accuracy,
    apply_preprocess,
    encode_labels,
    fit_preprocess,
    get_classes,
    load_table,
    make_inner_compound_folds,
    save_json,
    set_torch_seed,
)
from run_profile_models import (
    C_GRID,
    CBMEncoder,
    lr_fit_predict,
    macro_f1_13,
    predict_probs_torch,
    train_fixed_epochs,
    train_neural,
)

C_GRID = [0.01, 0.1, 1.0, 10.0]
MODELS = ["CO-TRUE", "vCBM", "mCBM"]


def permute_columns(arr, rng):
    """Independently permute each column of arr (copy)."""
    out = arr.copy()
    for j in range(out.shape[1]):
        out[:, j] = out[rng.permutation(len(out)), j]
    return out


def core_loop(model_name, mode, shuffle_concepts=True, shuffle_task=False, seeds=(0,), max_epochs=200, patience=25):
    df, feature_cols, _ = load_table()
    classes13, classes12 = get_classes(df)
    classes13 = classes12 + [DMSO]
    y13 = encode_labels(df["label"].to_numpy(), classes13)
    dmso_idx = len(classes13) - 1
    feats = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    concepts = np.asarray(df[CONCEPTS].to_numpy(dtype=np.float64))
    fold_col = "primary_fold"
    df[fold_col] = df[fold_col].astype(int)
    outer_folds = [int(x) for x in sorted(df.loc[~df["is_dmso"], fold_col].unique())]
    out_dir = RUNS / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_rows = []

    for fold in outer_folds:
        test_mask = (~df["is_dmso"]) & (df[fold_col] == fold)
        train_mask = ~test_mask
        train_df = df[train_mask].copy()
        y_train_all = y13[train_mask.to_numpy()].astype(int)
        y_test = y13[test_mask.to_numpy()].astype(int)
        inner_fold = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * fold + 7)
        for seed in seeds:
            if model_name == "CO-TRUE":
                X_all = concepts.copy()
                if shuffle_concepts:
                    rng = np.random.default_rng(20261221 + 100 * fold + seed)
                    shuf = permute_columns(concepts[train_mask.to_numpy()], rng)
                    X_all[train_mask.to_numpy()] = shuf
                if shuffle_task:
                    rng = np.random.default_rng(9000 + 100 * fold + seed)
                    y_train_fit = y_train_all.copy()
                    y_train_fit = y_train_fit[rng.permutation(len(y_train_fit))]
                else:
                    y_train_fit = y_train_all
                Xo = X_all[train_mask.to_numpy()]
                # inner CV
                best_C, best_score, cresults = None, -1.0, {}
                for C in C_GRID:
                    scores = []
                    for f in range(3):
                        val = inner_fold == f
                        tr = ~val
                        pp = fit_preprocess(Xo[tr])
                        Xtr = apply_preprocess(Xo[tr], pp)
                        Xval = apply_preprocess(Xo[val], pp)
                        pf, _ = lr_fit_predict(Xtr, y_train_fit[tr], Xval, C, 13, seed=seed)
                        scores.append(macro_f1_13(y_train_fit[val], np.argmax(pf, axis=1), 13))
                    sc = float(np.mean(scores))
                    cresults[str(C)] = sc
                    if sc > best_score:
                        best_score, best_C = sc, C
                pp = fit_preprocess(Xo)
                Xtr = apply_preprocess(Xo, pp)
                Xte = apply_preprocess(X_all[test_mask.to_numpy()], pp)
                proba, clf = lr_fit_predict(Xtr, y_train_fit, Xte, best_C, 13, seed=seed)
            elif model_name in ("vCBM", "mCBM"):
                Xo = feats[train_mask.to_numpy()]
                Co = concepts[train_mask.to_numpy()].copy()
                if shuffle_concepts:
                    rng = np.random.default_rng(20261221 + 100 * fold + seed)
                    Co = permute_columns(Co, rng)
                y_train_fit = y_train_all
                if shuffle_task:
                    rng = np.random.default_rng(9000 + 100 * fold + seed)
                    y_train_fit = y_train_fit[rng.permutation(len(y_train_fit))]
                val_inner = inner_fold == 0
                tr_inner = ~val_inner
                pp_inner_x = fit_preprocess(Xo[tr_inner])
                pp_inner_c = fit_preprocess(Co[tr_inner])
                Xtr_in = apply_preprocess(Xo[tr_inner], pp_inner_x)
                Xval_in = apply_preprocess(Xo[val_inner], pp_inner_x)
                ctr_in = apply_preprocess(Co[tr_inner], pp_inner_c)
                cval_in = apply_preprocess(Co[val_inner], pp_inner_c)
                if model_name == "vCBM":
                    model_inner = CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
                    model_inner, best_epoch, trace = train_neural(
                        model_inner, Xtr_in, y_train_fit[tr_inner], ctr_in,
                        Xval_in, y_train_fit[val_inner], cval_in, 13, seed=seed,
                        epochs=max_epochs, patience=patience, mode="vCBM", lam=1.0,
                    )
                else:
                    model_inner = CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
                    model_inner, best_epoch, trace = train_neural(
                        model_inner, Xtr_in, None, ctr_in,
                        Xval_in, None, cval_in, 13, seed=seed,
                        epochs=max_epochs, patience=patience, mode="encoder",
                    )
                pp_x = fit_preprocess(Xo)
                pp_c = fit_preprocess(Co)
                Xtr = apply_preprocess(Xo, pp_x)
                ctr = apply_preprocess(Co, pp_c)
                Xte = apply_preprocess(feats[test_mask.to_numpy()], pp_x)
                model_final = CBMEncoder(Xtr.shape[1], len(CONCEPTS), 13, hidden=128)
                if model_name == "vCBM":
                    model_final = train_fixed_epochs(
                        model_final, Xtr, y_train_fit, ctr, 13, seed=seed,
                        epochs=best_epoch, mode="vCBM", lam=1.0,
                    )
                    proba, _ = predict_probs_torch(model_final, Xte, mode="vCBM")
                else:
                    model_final = train_fixed_epochs(
                        model_final, Xtr, None, ctr, 13, seed=seed,
                        epochs=best_epoch, mode="encoder",
                    )
                    with torch.no_grad():
                        c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                        c_hat_test = model_final.concepts(torch.tensor(Xte, dtype=torch.float32)).numpy()
                        c_hat_in_tr = model_inner.concepts(torch.tensor(Xtr_in, dtype=torch.float32)).numpy()
                        c_hat_in_val = model_inner.concepts(torch.tensor(Xval_in, dtype=torch.float32)).numpy()
                    best_C, best_score, c_results = None, -1.0, {}
                    for C in C_GRID:
                        pf, _ = lr_fit_predict(c_hat_in_tr, y_train_fit[tr_inner], c_hat_in_val, C, 13, seed=seed)
                        sc = macro_f1_13(y_train_fit[val_inner], np.argmax(pf, axis=1), 13)
                        c_results[str(C)] = sc
                        if sc > best_score:
                            best_score, best_C = sc, C
                    proba, _ = lr_fit_predict(c_hat_train, y_train_fit, c_hat_test, best_C, 13, seed=seed)
            else:
                raise ValueError(model_name)
            pred13 = np.argmax(proba, axis=1)
            proba12 = proba.copy()
            proba12[:, dmso_idx] = -np.inf
            pred12 = np.argmax(proba12, axis=1)
            test_indices = np.where(test_mask.to_numpy())[0]
            for i_local, idx_global in enumerate(test_indices):
                r = df.iloc[idx_global]
                row = {
                    "plate": r["plate"], "well": r["well"], "compound": r["compound"],
                    "concentration": r["concentration"], "treatment_id": r["treatment_id"],
                    "moa": r["moa"], "fold": fold, "seed": seed,
                    "y_true_idx": int(y_test[i_local]), "y_true_label": classes13[int(y_test[i_local])],
                    "pred_idx_13": int(pred13[i_local]), "pred_label_13": classes13[int(pred13[i_local])],
                    "pred_label_12": classes13[int(pred12[i_local])],
                }
                for j, cname in enumerate(classes13):
                    row[f"p_{cname}"] = float(proba[i_local, j])
                oof_rows.append(row)
    return pd.DataFrame(oof_rows), classes13


def metric_from_oof(df, classes13):
    y = df["y_true_idx"].to_numpy(dtype=int)
    pcols = [f"p_{c}" for c in classes13]
    proba = df[pcols].to_numpy(dtype=float)
    dmso_idx = classes13.index(DMSO)
    proba12 = proba.copy(); proba12[:, dmso_idx] = -np.inf
    pred12 = np.argmax(proba12, axis=1)
    return {
        "macro_f1_12": macro_f1_13(y, pred12, 13),
        "accuracy_12": float((pred12 == y).mean()),
        "n_wells": int(len(df)),
    }


def main():
    t0 = time.time()
    out_dir = RUNS / "primary"
    seeds = [0, 1, 2, 3, 4]
    summary = {"description": "H1 shuffle controls: concept target columns independently permuted across outer-training wells (seed 20261221+100*fold+seed); CO-TRUE concept columns permuted; task-label-permuted baseline also computed.", "models": {}}
    for model_name in MODELS:
        t = time.time()
        ms = [0] if model_name == "CO-TRUE" else seeds
        df, classes13 = core_loop(model_name, "primary", shuffle_concepts=True, shuffle_task=False, seeds=ms)
        df.to_csv(out_dir / f"{model_name}_shuffle_oof_probs.csv", index=False)
        seed_metrics = []
        for s in sorted(df["seed"].unique()):
            seed_metrics.append({"seed": int(s), **metric_from_oof(df[df["seed"] == s], classes13)})
        summary["models"][model_name] = {"shuffle_concepts": True, "seed_metrics": seed_metrics,
                                         "seed0": seed_metrics[0]}
        print(model_name, "shuffle done in", round(time.time() - t, 1), "s:", seed_metrics[0], flush=True)
    # task-label-permutation baseline: CO-TRUE with task labels permuted, and vCBM with task labels permuted (seed 0)
    for model_name in ["CO-TRUE", "vCBM"]:
        t = time.time()
        df, classes13 = core_loop(model_name, "primary", shuffle_concepts=False, shuffle_task=True, seeds=[0])
        df.to_csv(out_dir / f"{model_name}_taskperm_oof_probs.csv", index=False)
        m = metric_from_oof(df, classes13)
        summary["models"][f"{model_name}_task_permuted"] = {"task_labels_permuted": True, "seed0": m}
        print(model_name, "task-perm baseline done:", m, flush=True)
    summary["elapsed_sec"] = time.time() - t0
    save_json(summary, out_dir / "shuffle_control_summary.json")


if __name__ == "__main__":
    main()
