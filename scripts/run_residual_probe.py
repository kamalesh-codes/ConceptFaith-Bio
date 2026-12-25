#!/usr/bin/env python3
"""H1 residual probe: do concept-prediction residuals encode MoA labels beyond concepts?

Nested design per protocol §6.2(4):
- For each outer fold, form 3 compound-disjoint inner folds of the outer-training
  treated wells (all DMSO wells stay in inner training).
- For each inner fold, train an inner concept model (same architecture/mode as
  vCBM or mCBM, fixed 100 epochs, seed 0), compute residuals r = z_hat - z_true
  on the inner-validation wells (outer-training wells only; probe never sees
  held-out labels).
- Fit a multinomial logistic-regression probe from r to MoA label on these
  outer-training residuals; apply to held-out outer-test residuals from the
  primary OOF model.
- Compare pooled OOF probe macro-F1 / macro-AUROC to a 1,000-permutation
  label-permutation null (training labels permuted per outer fold).

Corrected 2026-12-25 (units defect, see notes/2026-12-24-h1-measurement-hardening.md
§1.4): the held-out test residuals used to re-standardise the saved c_hat with
the raw-concept pp_c mean/SD, although c_hat is already in concept z-units; the
reported null was an artefact of that rescaling. Test residuals now use the
saved `z_hat_*` columns directly: z_hat - z_true.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from model_utils import (
    CONCEPTS,
    DMSO,
    RUNS,
    apply_preprocess,
    encode_labels,
    fit_preprocess,
    get_classes,
    load_table,
    make_inner_compound_folds,
    save_json,
)
from run_profile_models import CBMEncoder, train_fixed_epochs

OUT = Path("/home/iris/paper/experiments/metrics/primary")
N_PERM = 1000


def fit_probe(X, y, n_classes):
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(X, y)
    return clf


def probe_metrics(y_true, proba, classes12):
    # proba columns align to classes12 subset
    y_idx = np.array([classes12.index(x) for x in y_true])
    pred = np.argmax(proba, axis=1)
    mf1 = float(f1_score(y_idx, pred, labels=list(range(len(classes12))), average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y_idx, proba, labels=list(range(len(classes12))), multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return mf1, auc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feature_cols, _ = load_table()
    feats = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    concepts = np.asarray(df[CONCEPTS].to_numpy(dtype=np.float64))
    classes13, classes12 = get_classes(df)
    classes13 = classes12 + [DMSO]
    y13 = encode_labels(df["label"].to_numpy(), classes13)
    fold_col = "primary_fold"
    df[fold_col] = df[fold_col].astype(int)

    results = {}
    for model_name in ["vCBM", "mCBM"]:
        # load outer OOF concepts for held-out test residuals
        oof = pd.read_csv(RUNS / "primary" / f"{model_name}_oof_concepts.csv")
        oof = oof[oof["seed"] == 0].reset_index(drop=True)
        oof_key = oof["plate"].astype(str) + "|" + oof["well"].astype(str)
        # outer fold residual arrays: train residual pool + test residual pool
        train_res = []
        train_y = []
        train_comp = []
        test_res = []
        test_y = []
        test_comp = []
        test_key = []
        seen_outer_test_keys = []
        for fold in [0, 1, 2, 3]:
            test_mask = (~df["is_dmso"]) & (df[fold_col] == fold)
            train_mask = ~test_mask
            train_df = df[train_mask].copy()
            inner_fold = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * fold + 7)
            # inner_fold aligned to train_df rows; map to global indices
            train_idx_global = np.where(train_mask.to_numpy())[0]
            # build residual per outer-train treated well
            res_by_global = {}
            for k in range(3):
                val_global_mask = np.zeros(len(df), dtype=bool)
                # rows in train_df where inner_fold == k (these are all treated)
                val_positions = np.where(inner_fold == k)[0]
                val_global = train_idx_global[val_positions]
                val_global_mask[val_global] = True
                inner_val_mask = val_global_mask
                inner_train_mask = train_mask.to_numpy() & (~inner_val_mask)
                Xtr_raw = feats[inner_train_mask]
                Ctr_raw = concepts[inner_train_mask]
                Xval_raw = feats[inner_val_mask]
                Cval_raw = concepts[inner_val_mask]
                pp_x = fit_preprocess(Xtr_raw)
                pp_c = fit_preprocess(Ctr_raw)
                Xtr = apply_preprocess(Xtr_raw, pp_x)
                Xval = apply_preprocess(Xval_raw, pp_x)
                ctr = apply_preprocess(Ctr_raw, pp_c)
                cval_true_z = apply_preprocess(Cval_raw, pp_c)
                y_tr = y13[inner_train_mask]
                model = CBMEncoder(Xtr.shape[1], len(CONCEPTS), 13, hidden=128)
                if model_name == "vCBM":
                    model = train_fixed_epochs(
                        model, Xtr, y_tr, ctr, 13, seed=0, epochs=100, mode="vCBM", lam=1.0,
                    )
                else:
                    model = train_fixed_epochs(
                        model, Xtr, None, ctr, 13, seed=0, epochs=100, mode="encoder",
                    )
                model.eval()
                with torch.no_grad():
                    c_hat_val = model.concepts(torch.tensor(Xval, dtype=torch.float32)).numpy()
                # c_hat_val and cval_true_z are both in the inner-train true-concept
                # standardization (pp_c) units; residual = predicted minus true z.
                res_val = c_hat_val - cval_true_z  # (n_val,14)
                for li, gi in enumerate(val_global):
                    res_by_global[gi] = res_val[li]
            # collect training residuals: all outer-train treated wells
            train_treated_global = np.where((~df["is_dmso"].to_numpy()) & train_mask.to_numpy())[0]
            for gi in train_treated_global:
                train_res.append(res_by_global[gi])
                train_y.append(y13[gi])
                train_comp.append(df.iloc[gi]["compound"])
            # test residuals from saved OOF concepts: `z_hat_*` is already the
            # concept prediction in z-units (the network was trained against
            # standardised concept targets); `z_true_*` is in the same units.
            # (Do not re-standardise c_hat with the raw-concept pp_c stats.)
            test_global = np.where(test_mask.to_numpy())[0]
            for gi in test_global:
                key = f"{df.iloc[gi]['plate']}|{df.iloc[gi]['well']}"
                row = oof.loc[oof_key == key]
                assert len(row) == 1, f"oof key missing {key}"
                row = row.iloc[0]
                z_hat = np.array([float(row[f"z_hat_{c}"]) for c in CONCEPTS])
                z_true = np.array([float(row[f"z_true_{c}"]) for c in CONCEPTS])
                test_res.append(z_hat - z_true)
                test_y.append(y13[gi])
                test_comp.append(df.iloc[gi]["compound"])
                test_key.append((df.iloc[gi]["plate"], df.iloc[gi]["well"], fold))
        train_res = np.asarray(train_res)
        train_y = np.asarray(train_y, dtype=int)
        test_res = np.asarray(test_res)
        test_y = np.asarray(test_y, dtype=int)
        test_comp = np.asarray(test_comp)
        # outer-fold assignment for test wells stored by key
        # Fit probe per outer fold using that fold's training residuals, apply to its test residuals.
        # Recover per-outer-fold assignments: recompute which wells are in which fold from test_key list order.
        # Build per-fold index maps using df order: test_key list was appended fold 0..3, so identify fold from stored
        # by re-deriving from test wells list: easier store fold in test_key and map.
        # We need train rows per outer fold: they were appended in fold order; reconstruct boundaries by recomputing.
        train_sizes = []
        test_sizes = []
        test_fold_labels = []
        for fold in [0, 1, 2, 3]:
            test_mask = (~df["is_dmso"]) & (df[fold_col] == fold)
            train_mask = ~test_mask
            train_sizes.append(int(((~df["is_dmso"]) & train_mask).sum()))
            test_sizes.append(int(test_mask.sum()))
            test_fold_labels.extend([fold] * int(test_mask.sum()))
        test_fold_labels = np.asarray(test_fold_labels)
        assert len(test_fold_labels) == len(test_y)
        # Fit observed probe per fold and pool predictions
        oof_proba = np.zeros((len(test_y), len(classes12)))
        tr_start = 0
        te_start = 0
        train_label_cols = [classes13.index(c) for c in classes12]
        # training labels are 13-class indices (0..11 treated); map to 0..11 naturally equals classes12 order (DMSO idx 12)
        # but ensure ordering matches classes12: y13 treated classes are 0..11 == classes12 order; yes classes13=classes12+[DMSO]
        for fold in [0, 1, 2, 3]:
            ntr = train_sizes[fold]
            nte = test_sizes[fold]
            Xtr = train_res[tr_start : tr_start + ntr]
            ytr = train_y[tr_start : tr_start + ntr]
            Xte = test_res[te_start : te_start + nte]
            clf = fit_probe(Xtr, ytr, len(classes12))
            proba_full = clf.predict_proba(Xte)
            # map clf.classes_ (0..11) to classes12 positions
            proba = np.zeros((nte, len(classes12)))
            for j, cls in enumerate(clf.classes_):
                proba[:, int(cls)] = proba_full[:, j]
            oof_proba[te_start : te_start + nte] = proba
            tr_start += ntr
            te_start += nte
        y_true_str = [classes12[i] for i in test_y]
        mf1, auc = probe_metrics(y_true_str, oof_proba, classes12)
        print(f"{model_name}: observed residual probe macro-F1={mf1:.3f}, macro-AUROC={auc:.3f}", flush=True)
        # permutation null: permute training labels within each outer fold, refit probes
        null_mf1 = np.empty(N_PERM)
        null_auc = np.empty(N_PERM)
        rng = np.random.default_rng(20261221 + 77)
        # precompute fold slices
        tr_slices = []
        te_slices = []
        tr_pos = 0
        te_pos = 0
        for fold in [0, 1, 2, 3]:
            tr_slices.append((tr_pos, tr_pos + train_sizes[fold]))
            te_slices.append((te_pos, te_pos + test_sizes[fold]))
            tr_pos += train_sizes[fold]
            te_pos += test_sizes[fold]
        for p in range(N_PERM):
            proba_perm_pools = []
            for fold in [0, 1, 2, 3]:
                a, b = tr_slices[fold]
                c, d = te_slices[fold]
                Xtr = train_res[a:b]
                ytr = train_y[a:b]
                ytr_perm = ytr[rng.permutation(len(ytr))]
                Xte = test_res[c:d]
                clf = fit_probe(Xtr, ytr_perm, len(classes12))
                pf = clf.predict_proba(Xte)
                proba = np.zeros((d - c, len(classes12)))
                for j, cls in enumerate(clf.classes_):
                    proba[:, int(cls)] = pf[:, j]
                proba_perm_pools.append(proba)
            oof_perm = np.vstack(proba_perm_pools)
            mf1_p, auc_p = probe_metrics(y_true_str, oof_perm, classes12)
            null_mf1[p] = mf1_p
            null_auc[p] = auc_p
            if (p + 1) % 100 == 0:
                print(f"  perm {p+1}/{N_PERM}", flush=True)
        results[model_name] = {
            "observed_macro_f1": mf1,
            "observed_macro_auroc": auc,
            "null_macro_f1_mean": float(np.nanmean(null_mf1)),
            "null_macro_f1_sd": float(np.nanstd(null_mf1)),
            "null_macro_auroc_mean": float(np.nanmean(null_auc)),
            "null_macro_auroc_sd": float(np.nanstd(null_auc)),
            "p_perm_macro_f1": float((1 + np.sum(null_mf1 >= mf1)) / (1 + N_PERM)),
            "p_perm_macro_auroc": float((1 + np.sum(null_auc >= auc)) / (1 + N_PERM)),
            "n_wells": int(len(test_y)),
            "n_train_residual_wells": int(len(train_y)),
            "n_perm": N_PERM,
        }
        save_json(results, OUT / "h1_residual_probe.json")
        # save pooled proba and residuals for audit
        np.save(OUT / f"h1_residual_probe_{model_name}_proba.npy", oof_proba)
        pd.DataFrame(test_res, columns=[f"resid_{c}" for c in CONCEPTS]).assign(
            moa=y_true_str, compound=test_comp, fold=test_fold_labels
        ).to_csv(OUT / f"h1_residual_probe_{model_name}_residuals.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
