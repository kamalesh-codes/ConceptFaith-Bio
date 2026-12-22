#!/usr/bin/env python3
"""Train profile-level black-box and concept-bottleneck models (Days 4-6).

Models: BB-LR, BB-MLP, CO-TRUE, vCBM, mCBM.
Splits: primary compound-grouped 4-fold CV, random well-level control,
plate-grouped robustness. DMSO wells are train-only in primary/random;
plate mode trains/evaluates 13 classes (all wells) per protocol §2.6.

Run with /home/iris/.pyenv/shims/python3.
Outputs: experiments/runs/<mode>/*.csv, *.json
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import torch
import torch.nn as nn

from model_utils import (
    CONCEPTS,
    DMSO,
    ROOT,
    RUNS,
    accuracy,
    apply_preprocess,
    class_weights,
    encode_labels,
    fit_preprocess,
    get_classes,
    load_table,
    macro_f1_13,
    make_inner_compound_folds,
    save_json,
    set_torch_seed,
)

C_GRID = [0.01, 0.1, 1.0, 10.0]


class MLPBB(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(256, 128), dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x):
        return self.net(x)


class CBMEncoder(nn.Module):
    def __init__(self, in_dim, n_concepts, n_classes, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_concepts))
        self.head = nn.Linear(n_concepts, n_classes)

    def concepts(self, x):
        return self.encoder(x)

    def forward(self, x):
        c = self.encoder(x)
        return self.head(c), c


def torch_class_weight(y_int, n_classes):
    w = class_weights(y_int, n_classes)
    return torch.tensor(w, dtype=torch.float32)


def iterate_batches(n, batch_size, rng):
    perm = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield perm[start : start + batch_size]


def train_neural(
    model,
    X_train,
    y_train,
    c_train,
    X_val,
    y_val,
    c_val,
    n_classes,
    seed,
    epochs=200,
    batch_size=64,
    lr=1e-3,
    wd=1e-4,
    patience=25,
    mode="bb",
    lam=1.0,
    eval_concepts_only=False,
):
    """Train a torch model with mini-batch AdamW and early stopping on inner val.

    mode: 'bb' (task CE), 'vCBM' (task CE + lam*MSE concepts), 'encoder' (MSE concepts)
    Returns best_state_dict, best_epoch, trace.
    """
    torch.set_num_threads(4)
    set_torch_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    if y_train is not None:
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_val_t = torch.tensor(y_val, dtype=torch.long)
        w = torch_class_weight(y_train, n_classes)
        ce = nn.CrossEntropyLoss(weight=w)
    if c_train is not None:
        c_train_t = torch.tensor(c_train, dtype=torch.float32)
    if c_val is not None:
        c_val_t = torch.tensor(c_val, dtype=torch.float32)
    mse = nn.MSELoss()

    best_val = np.inf
    best_state = None
    best_epoch = 0
    bad = 0
    trace = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in iterate_batches(len(X_train), batch_size, rng):
            xb = X_train_t[idx]
            opt.zero_grad()
            if mode == "bb":
                yb = y_train_t[idx]
                logits = model(xb)
                loss = ce(logits, yb)
            elif mode == "vCBM":
                yb = y_train_t[idx]
                cb = c_train_t[idx]
                logits, chat = model(xb)
                loss = ce(logits, yb) + lam * mse(chat, cb)
            elif mode == "encoder":
                cb = c_train_t[idx]
                chat = model.concepts(xb)
                loss = mse(chat, cb)
            else:
                raise ValueError(mode)
            loss.backward()
            opt.step()
        # validation
        model.eval()
        with torch.no_grad():
            if mode == "bb":
                logits = model(X_val_t)
                val_loss = float(ce(logits, y_val_t).item())
                val_metric = val_loss
            elif mode == "vCBM":
                logits, chat = model(X_val_t)
                val_loss = float(ce(logits, y_val_t).item() + lam * mse(chat, c_val_t).item())
                val_metric = val_loss
            elif mode == "encoder":
                chat = model.concepts(X_val_t)
                val_metric = float(mse(chat, c_val_t).item())
                val_loss = val_metric
        trace.append({"epoch": epoch, "val_loss": float(val_loss), "val_metric": float(val_metric)})
        if val_metric < best_val - 1e-8:
            best_val = val_metric
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, trace


def train_fixed_epochs(model, X_train, y_train, c_train, n_classes, seed, epochs, batch_size=64, lr=1e-3, wd=1e-4, mode="bb", lam=1.0):
    torch.set_num_threads(4)
    set_torch_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    if y_train is not None:
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        w = torch_class_weight(y_train, n_classes)
        ce = nn.CrossEntropyLoss(weight=w)
    if c_train is not None:
        c_train_t = torch.tensor(c_train, dtype=torch.float32)
    mse = nn.MSELoss()
    model.train()
    for epoch in range(max(1, int(epochs))):
        for idx in iterate_batches(len(X_train), batch_size, rng):
            xb = X_train_t[idx]
            opt.zero_grad()
            if mode == "bb":
                yb = y_train_t[idx]
                loss = ce(model(xb), yb)
            elif mode == "vCBM":
                yb = y_train_t[idx]
                cb = c_train_t[idx]
                logits, chat = model(xb)
                loss = ce(logits, yb) + lam * mse(chat, cb)
            elif mode == "encoder":
                cb = c_train_t[idx]
                loss = mse(model.concepts(xb), cb)
            else:
                raise ValueError(mode)
            loss.backward()
            opt.step()
    return model


def lr_fit_predict(X_tr, y_tr, X_te, C, n_classes, seed=0):
    w = class_weights(y_tr, n_classes)
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
        class_weight={i: float(w[i]) for i in range(n_classes)},
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)
    # align columns to 0..n_classes-1 (all present in training)
    classes = clf.classes_.astype(int)
    full = np.zeros((len(X_te), n_classes))
    full[:, classes] = proba
    return full, clf


def macro_f1_13(y_true, y_pred, labels12_global=13):
    """Macro-F1 over the 12 non-DMSO class indices."""
    from sklearn.metrics import f1_score

    labels12 = [i for i in range(labels12_global) if i != labels12_global - 1]
    return float(f1_score(y_true, y_pred, labels=labels12, average="macro", zero_division=0))


def predict_probs_torch(model, X, mode="bb"):
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
        if mode == "bb":
            logits = out
            chat = None
        else:
            logits, chat = out
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        chat_np = chat.cpu().numpy() if chat is not None else None
    return probs, chat_np


def get_split_columns(df, mode):
    if mode == "primary":
        fold_col = "primary_fold"
        # test wells: treated wells with fold 0..3; DMSO always train
        return fold_col
    if mode == "random":
        return "random_fold"
    if mode == "plate":
        return "plate_fold"
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="primary", choices=["primary", "random", "plate"])
    ap.add_argument("--models", default="BB-LR,BB-MLP,CO-TRUE,vCBM,mCBM")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--debug-fast", action="store_true")
    args = ap.parse_args()
    models_to_run = args.models.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.debug_fast:
        args.max_epochs = 40
        seeds = seeds[:1]

    t0 = time.time()
    df, feature_cols, feature_cols_516 = load_table()
    classes13, classes12 = get_classes(df)
    # We need encoded order such that DMSO is last for macro_f1 helper assumption.
    # Rebuild class order with DMSO last:
    classes13 = classes12 + [DMSO]
    y13_all = encode_labels(df["label"].to_numpy(), classes13)
    dmso_idx = len(classes13) - 1
    assert classes13[dmso_idx] == DMSO
    out_dir = RUNS / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    feats = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    concepts = np.asarray(df[CONCEPTS].to_numpy(dtype=np.float64))
    fold_col = get_split_columns(df, args.mode)
    df[fold_col] = df[fold_col].astype(int)

    if args.mode in ("primary", "random"):
        # outer folds are treated-only test; DMSO always train
        outer_folds = [int(x) for x in sorted(df.loc[~df["is_dmso"], fold_col].unique().tolist())]
        assert outer_folds == [0, 1, 2, 3], outer_folds
    else:
        outer_folds = [int(x) for x in sorted(df[fold_col].unique().tolist())]
        assert outer_folds == [0, 1, 2, 3], outer_folds

    print(f"mode={args.mode} models={models_to_run} seeds={seeds}; classes={classes13}")
    print(f"n={len(df)}; outer folds={outer_folds}")

    meta_log = {
        "mode": args.mode,
        "models": models_to_run,
        "seeds": seeds,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "classes13": classes13,
        "DMSO_index": dmso_idx,
        "feature_input": "516 mean-profile features + cell_density (517)",
        "per_fold": {},
    }

    for model_name in models_to_run:
        t_model = time.time()
        oof_rows = []
        concept_rows = []
        head_weights = {}
        meta_log["per_fold"][model_name] = {}
        model_seeds = [0] if model_name in ("BB-LR", "CO-TRUE") else seeds
        for fold in outer_folds:
            if args.mode in ("primary", "random"):
                test_mask = (~df["is_dmso"]) & (df[fold_col] == fold)
                train_mask = ~test_mask
            else:
                test_mask = df[fold_col] == fold
                train_mask = ~test_mask
            train_df = df[train_mask].copy()
            test_df = df[test_mask].copy()
            y_train_all = y13_all[train_mask.to_numpy()]
            y_test = y13_all[test_mask.to_numpy()]
            assert len(set(y_train_all.tolist())) == 13, "training fold missing a class"
            # inner folds for hyperparam/early stopping on outer training set
            inner_fold = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * fold + 7)
            meta_log["per_fold"][model_name][f"fold_{fold}"] = {}

            for seed in model_seeds:
                key = f"fold_{fold}_seed_{seed}"
                meta_log["per_fold"][model_name].setdefault(key, {})
                if model_name in ("BB-LR", "CO-TRUE"):
                    if model_name == "BB-LR":
                        X_all = feats
                    else:
                        X_all = concepts
                    # inner CV preprocessing: fits inside each inner fold loop below;
                    # simple approach: fit preprocessing on inner-train per inner fold via a wrapper
                    # select C on outer-train preprocessed values? To avoid leakage, do proper inner loop:
                    best_C, best_score, cresults = None, -1.0, {}
                    for C in C_GRID:
                        scores = []
                        for f in range(3):
                            val = inner_fold == f
                            tr = ~val
                            # fit preprocessing on inner-train (tr) using encoded data
                            pp = fit_preprocess(X_all[train_mask.to_numpy()][tr])
                            Xtr = apply_preprocess(X_all[train_mask.to_numpy()][tr], pp)
                            Xval = apply_preprocess(X_all[train_mask.to_numpy()][val], pp)
                            # need y for tr/val in outer-train order
                            y_outer = y_train_all
                            proba_inner, _ = lr_fit_predict(Xtr, y_outer[tr], Xval, C, 13, seed=seed)
                            pred_inner = np.argmax(proba_inner, axis=1)
                            scores.append(macro_f1_13(y_outer[val], pred_inner, 13))
                        sc = float(np.mean(scores)) if scores else -1.0
                        cresults[str(C)] = sc
                        if sc > best_score:
                            best_score = sc
                            best_C = C
                    pp = fit_preprocess(X_all[train_mask.to_numpy()])
                    Xtr = apply_preprocess(X_all[train_mask.to_numpy()], pp)
                    Xte = apply_preprocess(X_all[test_mask.to_numpy()], pp)
                    proba, clf = lr_fit_predict(Xtr, y_train_all, Xte, best_C, 13, seed=seed)
                    classes_clf_save = clf.classes_.astype(int)
                    coef_save = np.zeros((13, Xtr.shape[1]))
                    coef_save[classes_clf_save, :] = clf.coef_
                    int_save = np.zeros(13)
                    int_save[classes_clf_save] = clf.intercept_
                    np.savez(
                        models_dir / f"{model_name}_fold{fold}_seed{seed}.npz",
                        coef=coef_save, intercept=int_save, classes=classes_clf_save,
                        lower=pp["lower"], upper=pp["upper"], mu=pp["mu"], sd=pp["sd"],
                        concepts=np.array(CONCEPTS) if model_name == "CO-TRUE" else np.array([]),
                    )
                    meta_log["per_fold"][model_name][key] = {
                        "best_C": best_C,
                        "inner_macro_f1": best_score,
                        "C_results": cresults,
                        "n_train": int(train_mask.sum()),
                        "n_test": int(test_mask.sum()),
                    }
                    if model_name == "CO-TRUE":
                        coef = np.zeros((13, len(CONCEPTS)))
                        classes_clf = clf.classes_.astype(int)
                        coef[classes_clf, :] = clf.coef_
                        intercept = np.zeros(13)
                        intercept[classes_clf] = clf.intercept_
                        head_weights[key] = {
                            "classes13": classes13,
                            "concepts": CONCEPTS,
                            "coef": coef.tolist(),
                            "intercept": intercept.tolist(),
                            "seed": seed,
                            "fold": fold,
                        }
                        # training-fold concept distribution for ablation/intervention
                        ztr_train = apply_preprocess(X_all[train_mask.to_numpy()], pp)
                        cmean_true = ztr_train.mean(axis=0)
                        csd_true = ztr_train.std(axis=0, ddof=0)
                        csd_true = np.where(csd_true == 0, 1.0, csd_true)
                        cq10_true = np.percentile(ztr_train, 10, axis=0)
                        cq90_true = np.percentile(ztr_train, 90, axis=0)
                        # save z-scored true concept values for attribution
                        for i_local, idx_global in enumerate(np.where(test_mask.to_numpy())[0]):
                            row = {
                                "plate": df.iloc[idx_global]["plate"],
                                "well": df.iloc[idx_global]["well"],
                                "compound": df.iloc[idx_global]["compound"],
                                "concentration": df.iloc[idx_global]["concentration"],
                                "treatment_id": df.iloc[idx_global]["treatment_id"],
                                "moa": df.iloc[idx_global]["moa"],
                                "fold": fold,
                                "seed": seed,
                                "y_true_idx": int(y_test[i_local]),
                            }
                            for j, c in enumerate(CONCEPTS):
                                row[f"z_true_{c}"] = float(Xte[i_local, j])
                                row[f"train_mean_z_true_{c}"] = float(cmean_true[j])
                                row[f"train_sd_z_true_{c}"] = float(csd_true[j])
                                row[f"train_q10_z_true_{c}"] = float(cq10_true[j])
                                row[f"train_q90_z_true_{c}"] = float(cq90_true[j])
                            concept_rows.append(row)

                elif model_name == "BB-MLP":
                    # inner selection on fold 0
                    val_inner = inner_fold == 0
                    tr_inner = ~val_inner
                    Xo = feats[train_mask.to_numpy()]
                    pp_inner = fit_preprocess(Xo[tr_inner])
                    Xtr_in = apply_preprocess(Xo[tr_inner], pp_inner)
                    Xval_in = apply_preprocess(Xo[val_inner], pp_inner)
                    model_inner = MLPBB(Xtr_in.shape[1], 13)
                    model_inner, best_epoch, trace = train_neural(
                        model_inner,
                        Xtr_in,
                        y_train_all[tr_inner],
                        None,
                        Xval_in,
                        y_train_all[val_inner],
                        None,
                        13,
                        seed=seed,
                        epochs=args.max_epochs,
                        patience=args.patience,
                        mode="bb",
                    )
                    pp = fit_preprocess(Xo)
                    Xtr = apply_preprocess(Xo, pp)
                    Xte = apply_preprocess(feats[test_mask.to_numpy()], pp)
                    model_final = MLPBB(Xtr.shape[1], 13)
                    model_final = train_fixed_epochs(
                        model_final, Xtr, y_train_all, None, 13, seed=seed, epochs=best_epoch, mode="bb"
                    )
                    proba, _ = predict_probs_torch(model_final, Xte, mode="bb")
                    torch.save(
                        {
                            "model": "BB-MLP",
                            "state_dict": model_final.state_dict(),
                            "in_dim": int(Xtr.shape[1]),
                            "n_classes": 13,
                            "pp": pp,
                        },
                        models_dir / f"BB-MLP_fold{fold}_seed{seed}.pt",
                    )
                    meta_log["per_fold"][model_name][key] = {
                        "best_epoch": int(best_epoch),
                        "inner_val_ce": float(min(t["val_metric"] for t in trace)),
                        "n_train": int(train_mask.sum()),
                        "n_test": int(test_mask.sum()),
                    }
                elif model_name in ("vCBM", "mCBM"):
                    # concept preprocessing fitted on outer train
                    Xo = feats[train_mask.to_numpy()]
                    Co = concepts[train_mask.to_numpy()]
                    # inner split: fold 0 validation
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
                            model_inner,
                            Xtr_in,
                            y_train_all[tr_inner],
                            ctr_in,
                            Xval_in,
                            y_train_all[val_inner],
                            cval_in,
                            13,
                            seed=seed,
                            epochs=args.max_epochs,
                            patience=args.patience,
                            mode="vCBM",
                            lam=1.0,
                        )
                    else:
                        model_inner = CBMEncoder(Xtr_in.shape[1], len(CONCEPTS), 13, hidden=128)
                        model_inner, best_epoch, trace = train_neural(
                            model_inner,
                            Xtr_in,
                            None,
                            ctr_in,
                            Xval_in,
                            None,
                            cval_in,
                            13,
                            seed=seed,
                            epochs=args.max_epochs,
                            patience=args.patience,
                            mode="encoder",
                        )
                    # final preprocessing on outer train
                    pp_x = fit_preprocess(Xo)
                    pp_c = fit_preprocess(Co)
                    Xtr = apply_preprocess(Xo, pp_x)
                    ctr = apply_preprocess(Co, pp_c)
                    Xte = apply_preprocess(feats[test_mask.to_numpy()], pp_x)
                    z_true_test = apply_preprocess(concepts[test_mask.to_numpy()], pp_c)
                    model_final = CBMEncoder(Xtr.shape[1], len(CONCEPTS), 13, hidden=128)
                    if model_name == "vCBM":
                        model_final = train_fixed_epochs(
                            model_final,
                            Xtr,
                            y_train_all,
                            ctr,
                            13,
                            seed=seed,
                            epochs=best_epoch,
                            mode="vCBM",
                            lam=1.0,
                        )
                        proba, c_hat = predict_probs_torch(model_final, Xte, mode="vCBM")
                        with torch.no_grad():
                            c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                        head_coef = model_final.head.weight.detach().cpu().numpy()
                        head_int = model_final.head.bias.detach().cpu().numpy()
                    else:
                        # stage 1: final encoder trained only on concept targets
                        model_final = train_fixed_epochs(
                            model_final,
                            Xtr,
                            None,
                            ctr,
                            13,
                            seed=seed,
                            epochs=best_epoch,
                            mode="encoder",
                        )
                        # stage 2 head on predicted concepts (frozen encoder)
                        with torch.no_grad():
                            c_hat_train = model_final.concepts(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                            c_hat_test = model_final.concepts(torch.tensor(Xte, dtype=torch.float32)).numpy()
                        # select C for head by inner CV using inner-train encoder predictions
                        # Build inner train/val predicted concepts from inner-selected encoder (already trained on inner train)
                        with torch.no_grad():
                            c_hat_in_tr = model_inner.concepts(torch.tensor(Xtr_in, dtype=torch.float32)).numpy()
                            c_hat_in_val = model_inner.concepts(torch.tensor(Xval_in, dtype=torch.float32)).numpy()
                        # choose C by comparing fits on inner-train predictions evaluated on inner-val
                        best_C, best_head_score = None, -1.0
                        c_results = {}
                        for C in C_GRID:
                            proba_in, _ = lr_fit_predict(c_hat_in_tr, y_train_all[tr_inner], c_hat_in_val, C, 13, seed=seed)
                            pred_in = np.argmax(proba_in, axis=1)
                            sc = macro_f1_13(y_train_all[val_inner], pred_in, 13)
                            c_results[str(C)] = sc
                            if sc > best_head_score:
                                best_head_score = sc
                                best_C = C
                        proba, clf_head = lr_fit_predict(c_hat_train, y_train_all, c_hat_test, best_C, 13, seed=seed)
                        c_hat = c_hat_test
                        classes_clf = clf_head.classes_.astype(int)
                        head_coef = np.zeros((13, len(CONCEPTS)))
                        head_coef[classes_clf, :] = clf_head.coef_
                        head_int = np.zeros(13)
                        head_int[classes_clf] = clf_head.intercept_
                        meta_log["per_fold"][model_name][key]["head_C"] = best_C
                        meta_log["per_fold"][model_name][key]["head_inner_macro_f1"] = best_head_score
                        meta_log["per_fold"][model_name][key]["head_C_results"] = c_results
                    # training-fold predicted-concept distribution (for ablations/interventions)
                    cmean_hat = c_hat_train.mean(axis=0)
                    csd_hat = c_hat_train.std(axis=0, ddof=0)
                    csd_hat = np.where(csd_hat == 0, 1.0, csd_hat)
                    z_hat_train = (c_hat_train - cmean_hat) / csd_hat
                    cq10_hat = np.percentile(z_hat_train, 10, axis=0)
                    cq90_hat = np.percentile(z_hat_train, 90, axis=0)
                    save_payload = {
                        "model": model_name,
                        "state_dict": model_final.state_dict(),
                        "in_dim": int(Xtr.shape[1]),
                        "n_concepts": len(CONCEPTS),
                        "n_classes": 13,
                        "pp_x": pp_x,
                        "pp_c": pp_c,
                        "head_coef": np.asarray(head_coef),
                        "head_int": np.asarray(head_int),
                        "classes13": classes13,
                        "concepts": CONCEPTS,
                    }
                    if model_name == "mCBM":
                        save_payload["head_classes"] = clf_head.classes_.astype(int)
                        save_payload["head_coef_lr"] = clf_head.coef_
                        save_payload["head_int_lr"] = clf_head.intercept_
                    torch.save(save_payload, models_dir / f"{model_name}_fold{fold}_seed{seed}.pt")
                    meta_log["per_fold"][model_name].setdefault(key, {})
                    meta_log["per_fold"][model_name][key].update(
                        {
                            "best_epoch": int(best_epoch),
                            "inner_val_metric": float(min(t["val_metric"] for t in trace)),
                            "n_train": int(train_mask.sum()),
                            "n_test": int(test_mask.sum()),
                        }
                    )
                    head_weights[key] = {
                        "classes13": classes13,
                        "concepts": CONCEPTS,
                        "coef": np.asarray(head_coef).tolist(),
                        "intercept": np.asarray(head_int).tolist(),
                        "seed": seed,
                        "fold": fold,
                    }
                    for i_local, idx_global in enumerate(np.where(test_mask.to_numpy())[0]):
                        row = {
                            "plate": df.iloc[idx_global]["plate"],
                            "well": df.iloc[idx_global]["well"],
                            "compound": df.iloc[idx_global]["compound"],
                            "concentration": df.iloc[idx_global]["concentration"],
                            "treatment_id": df.iloc[idx_global]["treatment_id"],
                            "moa": df.iloc[idx_global]["moa"],
                            "fold": fold,
                            "seed": seed,
                            "y_true_idx": int(y_test[i_local]),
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
                else:
                    raise ValueError(model_name)

                # Common OOF rows (probabilities)
                test_indices = np.where(test_mask.to_numpy())[0]
                pred13 = np.argmax(proba, axis=1)
                proba12 = proba.copy()
                proba12[:, dmso_idx] = -np.inf
                pred12 = np.argmax(proba12, axis=1)
                for i_local, idx_global in enumerate(test_indices):
                    r = df.iloc[idx_global]
                    row = {
                        "plate": r["plate"],
                        "well": r["well"],
                        "compound": r["compound"],
                        "concentration": r["concentration"],
                        "treatment_id": r["treatment_id"],
                        "moa": r["moa"],
                        "fold": fold,
                        "seed": seed,
                        "y_true_idx": int(y_test[i_local]),
                        "y_true_label": classes13[int(y_test[i_local])],
                        "pred_idx_13": int(pred13[i_local]),
                        "pred_label_13": classes13[int(pred13[i_local])],
                        "pred_label_12": classes13[int(pred12[i_local])],
                    }
                    for j, cname in enumerate(classes13):
                        row[f"p_{cname}"] = float(proba[i_local, j])
                    oof_rows.append(row)
        # save model outputs
        oof_df = pd.DataFrame(oof_rows)
        oof_path = out_dir / f"{model_name}_oof_probs.csv"
        oof_df.to_csv(oof_path, index=False)
        if model_name in ("CO-TRUE", "vCBM", "mCBM"):
            pd.DataFrame(concept_rows).to_csv(out_dir / f"{model_name}_oof_concepts.csv", index=False)
        if head_weights:
            save_json(head_weights, out_dir / f"{model_name}_head_weights.json")
        # quick metrics seed 0 / mean across seeds
        def quick_metrics(sub):
            y = sub["y_true_idx"].to_numpy()
            pred13 = np.array([classes13.index(x) for x in sub["pred_label_13"]]) if False else None
            # derive from probs directly
            return None
        print(f"done {model_name} in {time.time() - t_model:.1f}s; rows={len(oof_df)} -> {oof_path}")

    meta_log["elapsed_sec"] = time.time() - t0
    save_json(meta_log, out_dir / "model_training_meta.json")
    print(f"ALL DONE mode={args.mode} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
