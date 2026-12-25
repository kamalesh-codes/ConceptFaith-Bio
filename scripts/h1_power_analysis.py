#!/usr/bin/env python3
"""H1 measurement-hardening analysis for ConceptFaith-Bio (2026-12-24).

Reads existing artifacts only (nothing is overwritten). Writes one new JSON:
    experiments/metrics/primary/h1_hardening_power.json

Parts (select with --parts A,B,C,D,E; default all):
  A  residual-units audit: what the saved h1_residual_probe_*_residuals.csv actually contains
     versus the correct z_hat - z_true from the saved OOF concept file.
  B  corrected-residual probe screen: compound-grouped CV within the 302 treated wells
     + permutation null + quadratic label-structure test (tr(B)/tr(W)).
  C  matched random-projection null for the concept-shuffle control: CO-TRUE-protocol LR on
     14 random projections (isotropic / covariance-matched), PCA-14 reference, and a two-stage
     encoder trained on random projections (matched null for mCBM shuffle).
  D  candidate leakage-metric power from saved OOF probabilities (compound-cluster bootstrap,
     macro-F1 / macro-AUROC / paired log-prob; SE and implied 80%-power MDE).
  E  power simulation for the corrected residual probe (probe macro-F1/AUROC and the quadratic
     label-structure test): simulation null validation + power curve + MDE.

Run: /home/iris/.pyenv/shims/python scripts/h1_power_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, "/home/iris/paper/scripts")

from model_utils import (  # noqa: E402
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
from run_profile_models import lr_fit_predict  # noqa: E402

OUT = __import__("pathlib").Path("/home/iris/paper/experiments/metrics/primary")
N_BOOT = 10000
N_PERM = 40  # reduced from 200 for compute (see note 2026-12-24)


# ---------------------------------------------------------------- helpers
def fast_macro_auroc(y, P, n_classes=12):
    """Rank-based macro one-vs-rest AUROC (fast)."""
    aucs = []
    for c in range(n_classes):
        pos = y == c
        npos = int(pos.sum())
        nneg = int(len(y) - npos)
        if npos == 0 or nneg == 0:
            aucs.append(np.nan)
            continue
        r = rankdata(P[:, c])
        aucs.append((r[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return float(np.nanmean(aucs))


def macro_f1_from_preds(y, pred, n_classes=12):
    from sklearn.metrics import f1_score

    return float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def macro_f1_from_proba(y, P):
    pred = np.argmax(P, axis=1)
    return macro_f1_from_preds(y, pred)


def fit_multinom_lr(X, y, n_classes=12, C=1.0, seed=0):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=2000, random_state=seed, n_jobs=1
    )
    clf.fit(X, y)
    return clf


def predict_proba_padded(clf, X, n_classes=12):
    full = np.zeros((len(X), n_classes))
    pf = clf.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = pf[:, j]
    return full


def onehot_labels(y, n_classes=12):
    return np.eye(n_classes)[np.asarray(y, dtype=int)]


def label_structure_stats(R, y, n_classes=12):
    """tr(B)/tr(W) and between/all variance ratio of residuals by class."""
    R = np.asarray(R, dtype=float)
    y = np.asarray(y, dtype=int)
    gm = R.mean(axis=0)
    B = np.zeros((R.shape[1], R.shape[1]))
    W = np.zeros((R.shape[1], R.shape[1]))
    for c in range(n_classes):
        m = y == c
        if not m.any():
            continue
        mc = R[m].mean(axis=0)
        d = (mc - gm).reshape(-1, 1)
        B += m.sum() * (d @ d.T)
        D = R[m] - mc
        W += D.T @ D
    tb, tw = float(np.trace(B)), float(np.trace(W))
    return {"trB": tb, "trW": tw, "ratio_trB_trW": tb / max(tw, 1e-12), "frac_between": tb / max(tb + tw, 1e-12)}


# ---------------------------------------------------------------- Part A
def part_A(df, res):
    rng_out = {}
    treats = (~df["is_dmso"]).to_numpy()
    order = np.concatenate(
        [np.where(treats & (df["primary_fold"].astype(int).to_numpy() == f))[0] for f in [0, 1, 2, 3]]
    )
    for model in ["vCBM", "mCBM"]:
        o = pd.read_csv(RUNS / "primary" / f"{model}_oof_concepts.csv")
        o0 = o[o["seed"] == 0].reset_index(drop=True)
        assert len(o0) == len(order), (len(o0), len(order))
        # check order alignment by fold / compound
        fold_ok = np.array_equal(o0["fold"].to_numpy(), df["primary_fold"].astype(int).to_numpy()[order])
        comp_ok = np.array_equal(
            o0["compound"].astype(str).to_numpy(), df["compound"].astype(str).to_numpy()[order]
        )
        rc = np.column_stack([o0[f"z_hat_{c}"].to_numpy() - o0[f"z_true_{c}"].to_numpy() for c in CONCEPTS])
        rcsv = pd.read_csv(OUT / f"h1_residual_probe_{model}_residuals.csv")
        rbad = rcsv[[f"resid_{c}" for c in CONCEPTS]].to_numpy()
        # reconstruct the formula (c_hat - mu_raw)/sd_raw - z_true per fold from saved payloads
        import torch

        recon = np.zeros_like(rbad)
        sd_raw = {}
        for f in [0, 1, 2, 3]:
            payload = torch.load(RUNS / "primary" / "models" / f"{model}_fold{f}_seed0.pt", map_location="cpu", weights_only=False)
            mu = np.asarray(payload["pp_c"]["mu"])
            sd = np.asarray(payload["pp_c"]["sd"])
            sd_raw[f] = sd
            idx = np.where(df["primary_fold"].astype(int).to_numpy()[order] == f)[0]
            chat = np.column_stack([o0.loc[idx, f"c_hat_{c}"].to_numpy() for c in CONCEPTS])
            ztrue = np.column_stack([o0.loc[idx, f"z_true_{c}"].to_numpy() for c in CONCEPTS])
            recon[idx] = (chat - mu) / sd - ztrue
        rows = []
        for j, c in enumerate(CONCEPTS):
            sd_z = float(np.std(rc[:, j]))
            sd_b = float(np.std(rbad[:, j]))
            sd_raw_mean = float(np.mean([sd_raw[f][j] for f in [0, 1, 2, 3]]))
            rows.append(
                {
                    "concept": c,
                    "sd_correct_zresid": sd_z,
                    "sd_stored_resid": sd_b,
                    "scale_distortion": sd_b / max(sd_z, 1e-12),
                    "raw_concept_sd": sd_raw_mean,
                    "expected_distortion_1_over_raw_sd": 1.0 / sd_raw_mean,
                }
            )
        rng_out[model] = {
            "order_check_fold": bool(fold_ok),
            "order_check_compound": bool(comp_ok),
            "max_abs_diff_reconstruction_vs_stored": float(np.nanmax(np.abs(recon - rbad))),
            "median_abs_diff_reconstruction_vs_stored": float(np.nanmedian(np.abs(recon - rbad))),
            "corr_reconstruction_vs_stored": float(np.corrcoef(recon.ravel(), rbad.ravel())[0, 1]),
            "per_concept": rows,
            "n_concepts_scale_distortion_gt_2x": int(sum(r["scale_distortion"] > 2 or r["scale_distortion"] < 0.5 for r in rows)),
            "corr_stored_vs_correct": float(np.corrcoef(rbad.ravel(), rc.ravel())[0, 1]),
        }
        print(f"[A] {model}: max|recon-stored|={rng_out[model]['max_abs_diff_reconstruction_vs_stored']:.3e}, "
              f"corr={rng_out[model]['corr_reconstruction_vs_stored']:.4f}; distorted cols={rng_out[model]['n_concepts_scale_distortion_gt_2x']}/14")
    res["A_residual_units_audit"] = rng_out
    return order


# ---------------------------------------------------------------- Part B
def part_B(df, order, res):
    treats = (~df["is_dmso"]).to_numpy()
    y = encode_labels(df["label"].to_numpy()[order], get_classes(df)[1])  # 12 classes, 0..11
    fold = df["primary_fold"].astype(int).to_numpy()[order]
    rng = np.random.default_rng(20261224)
    out = {}
    for model in ["vCBM", "mCBM"]:
        o = pd.read_csv(RUNS / "primary" / f"{model}_oof_concepts.csv")
        o0 = o[o["seed"] == 0].reset_index(drop=True)
        rc = np.column_stack([o0[f"z_hat_{c}"].to_numpy() - o0[f"z_true_{c}"].to_numpy() for c in CONCEPTS])
        zhat = np.column_stack([o0[f"z_hat_{c}"].to_numpy() for c in CONCEPTS])
        ztrue = np.column_stack([o0[f"z_true_{c}"].to_numpy() for c in CONCEPTS])
        rbad = pd.read_csv(OUT / f"h1_residual_probe_{model}_residuals.csv")[
            [f"resid_{c}" for c in CONCEPTS]
        ].to_numpy()

        def cv_probe(X):
            P = np.zeros((len(y), 12))
            for k in [0, 1, 2, 3]:
                te = fold == k
                tr = ~te
                clf = fit_multinom_lr(X[tr], y[tr], n_classes=12, C=1.0)
                P[te] = predict_proba_padded(clf, X[te], 12)
            return P

        def metrics_from_probe(P):
            return macro_f1_from_proba(y, P), fast_macro_auroc(y, P, 12)

        vals = {}
        for name, X in [
            ("corrected_residual", rc),
            ("stored_residual_buggy", rbad),
            ("z_hat_concept_layer", zhat),
            ("z_true_concepts", ztrue),
        ]:
            P = cv_probe(X)
            mf1, auc = metrics_from_probe(P)
            # permutation null (permute labels once per perm, rerun the same CV probe)
            null_f1 = np.empty(N_PERM)
            null_auc = np.empty(N_PERM)
            for p in range(N_PERM):
                yp = rng.permutation(y)
                Pp = np.zeros((len(y), 12))
                for k in [0, 1, 2, 3]:
                    te = fold == k
                    tr = ~te
                    clf = fit_multinom_lr(X[tr], yp[tr], n_classes=12, C=1.0)
                    Pp[te] = predict_proba_padded(clf, X[te], 12)
                null_f1[p] = macro_f1_from_proba(yp, Pp)
                null_auc[p] = fast_macro_auroc(yp, Pp, 12)
            vals[name] = {
                "macro_f1": mf1,
                "macro_auroc": auc,
                "perm_null_f1_mean": float(null_f1.mean()),
                "perm_null_f1_sd": float(null_f1.std()),
                "perm_null_auc_mean": float(null_auc.mean()),
                "perm_null_auc_sd": float(null_auc.std()),
                "p_perm_f1": float((1 + (null_f1 >= mf1).sum()) / (1 + N_PERM)),
                "p_perm_auc": float((1 + (null_auc >= auc).sum()) / (1 + N_PERM)),
                "n_perm": N_PERM,
                "note": "CV probe within the 302 treated wells (probe training uses these wells' labels) -> screening estimate only",
            }
            print(f"[B] {model} {name}: macroF1={mf1:.3f} (null {null_f1.mean():.3f}±{null_f1.std():.3f}), "
                  f"AUROC={auc:.3f} (null {null_auc.mean():.3f}±{null_auc.std():.3f})")
        # quadratic label-structure test on corrected residuals
        def quad_test(X, n_perm=400):
            s0 = label_structure_stats(X, y, 12)
            null = np.empty(n_perm)
            rr = np.random.default_rng(7)
            for p in range(n_perm):
                null[p] = label_structure_stats(X, rr.permutation(y), 12)["ratio_trB_trW"]
            return {
                **s0,
                "perm_null_mean": float(null.mean()),
                "perm_null_sd": float(null.std()),
                "perm_null_q95": float(np.quantile(null, 0.95)),
                "p_perm": float((1 + (null >= s0["ratio_trB_trW"]).sum()) / (1 + n_perm)),
                "n_perm": n_perm,
            }

        vals["quadratic_residual_label_structure"] = quad_test(rc)
        vals["quadratic_quad_z_true"] = quad_test(ztrue)
        out[model] = vals
    res["B_corrected_residual_probe_screen"] = out


# ---------------------------------------------------------------- Part C
def part_C(df, res, n_draws=30, n_draws_enc=5):
    """CO-TRUE-protocol LR on 14 random projections of the 517 features; PCA-14; true concepts; encoder null."""
    _, feature_cols, _ = load_table()
    classes13, classes12 = get_classes(df)
    classes13 = classes12 + [DMSO]
    y13 = encode_labels(df["label"].to_numpy(), classes13)
    feats = np.asarray(df[feature_cols].to_numpy(dtype=np.float64))
    concepts = np.asarray(df[CONCEPTS].to_numpy(dtype=np.float64))
    fold = df["primary_fold"].astype(int).to_numpy()
    dmso_idx = len(classes13) - 1
    out = {}

    is_dmso = df["is_dmso"].to_numpy()

    def _metrics_from_proba13(P, yte):
        """macro-F1 / macro-AUROC over the 12 treated classes, DMSO masked in argmax."""
        P12 = P[:, :12]
        pred = np.argmax(P12, axis=1)
        y12 = yte.astype(int)
        sel = y12 < 12
        P12n = P12 / np.where(P12.sum(axis=1, keepdims=True) > 0, P12.sum(axis=1, keepdims=True), 1.0)
        return {
            "macro_f1_12": macro_f1_from_preds(y12[sel], pred[sel], 12),
            "macro_auroc": fast_macro_auroc(y12[sel], P12n[sel], 12),
            "accuracy_12": float((pred[sel] == y12[sel]).mean()),
        }

    def proto_lr_oof(target_fn, n_draws):
        metrics = []
        for d in range(n_draws):
            logits = {0: None, 1: None, 2: None, 3: None}
            for f in [0, 1, 2, 3]:
                te = (~is_dmso) & (fold == f)
                tr = ~te
                Ttr_raw, Tte_raw = target_fn(d, f, tr, te)
                ytr = y13[tr]
                train_df = df[tr].copy()
                inner = make_inner_compound_folds(train_df, n_folds=3, seed=20261221 + 100 * f + 7)
                best_C, best_sc = 1.0, -1.0
                for C in [0.01, 0.1, 1.0, 10.0]:
                    scs = []
                    for k in range(3):
                        val = inner == k
                        trn = ~val
                        pp = fit_preprocess(Ttr_raw[trn])
                        pf, _ = lr_fit_predict(
                            apply_preprocess(Ttr_raw[trn], pp), ytr[trn],
                            apply_preprocess(Ttr_raw[val], pp), C, 13, seed=0)
                        scs.append(macro_f1_from_preds(ytr[val], np.argmax(pf[:, :12], axis=1), 12))
                    if float(np.mean(scs)) > best_sc:
                        best_sc, best_C = float(np.mean(scs)), C
                pp = fit_preprocess(Ttr_raw)
                proba, _ = lr_fit_predict(
                    apply_preprocess(Ttr_raw, pp), ytr,
                    apply_preprocess(Tte_raw, pp), best_C, 13, seed=0)
                logits[f] = proba
            P = np.vstack([logits[f] for f in [0, 1, 2, 3]])
            yte = np.concatenate([y13[(~is_dmso) & (fold == f)] for f in [0, 1, 2, 3]])
            assert P.shape[0] == int((~is_dmso).sum())
            metrics.append(_metrics_from_proba13(P, yte))
        return metrics

    # sanity: true concepts through the same protocol must reproduce CO-TRUE (0.7612)
    def t_true(d, f, tr, te):
        return concepts[tr], concepts[te]

    m = proto_lr_oof(t_true, 1)
    out["true_concepts_sanity_CO_TRUE"] = m[0]
    print("[C] sanity true-concept LR (should be ~0.7612):", m[0], flush=True)

    # random projections (isotropic, orthonormal rows) -- fresh draw per fold & draw
    def t_rand(d, f, tr, te):
        rng = np.random.default_rng(77000 + 1000 * d + f)
        G = rng.standard_normal((feats.shape[1], len(CONCEPTS)))
        Q, _ = np.linalg.qr(G)
        return feats[tr] @ Q, feats[te] @ Q

    t0 = time.time()
    m = proto_lr_oof(t_rand, n_draws)
    out["random_projection_isotropic"] = {
        "n_draws": n_draws,
        "macro_f1_mean": float(np.mean([x["macro_f1_12"] for x in m])),
        "macro_f1_sd": float(np.std([x["macro_f1_12"] for x in m])),
        "macro_auroc_mean": float(np.mean([x["macro_auroc"] for x in m])),
        "macro_auroc_sd": float(np.std([x["macro_auroc"] for x in m])),
        "accuracy_mean": float(np.mean([x["accuracy_12"] for x in m])),
        "per_draw": m,
    }
    print(f"[C] random projections ({n_draws} draws, {time.time()-t0:.0f}s): macroF1 "
          f"{out['random_projection_isotropic']['macro_f1_mean']:.3f}±{out['random_projection_isotropic']['macro_f1_sd']:.3f} "
          f"AUROC {out['random_projection_isotropic']['macro_auroc_mean']:.3f}", flush=True)

    # covariance-matched random projections: project, whiten (train), recolour to training concept covariance
    def t_match(d, f, tr, te):
        rng = np.random.default_rng(88000 + 1000 * d + f)
        G = rng.standard_normal((feats.shape[1], len(CONCEPTS)))
        Q, _ = np.linalg.qr(G)
        Ztr = feats[tr] @ Q
        Zte = feats[te] @ Q
        mu = Ztr.mean(axis=0)
        Cz = np.cov(Ztr, rowvar=False) + 1e-8 * np.eye(len(CONCEPTS))
        Lz = np.linalg.cholesky(np.linalg.inv(Cz))
        Wtr = (Ztr - mu) @ Lz
        Wte = (Zte - mu) @ Lz
        Cc = np.cov(concepts[tr], rowvar=False) + 1e-8 * np.eye(len(CONCEPTS))
        Lc = np.linalg.cholesky(Cc)
        mc = concepts[tr].mean(axis=0)
        return Wtr @ Lc.T + mc, Wte @ Lc.T + mc

    t0 = time.time()
    m = proto_lr_oof(t_match, n_draws)
    out["random_projection_cov_matched"] = {
        "n_draws": n_draws,
        "macro_f1_mean": float(np.mean([x["macro_f1_12"] for x in m])),
        "macro_f1_sd": float(np.std([x["macro_f1_12"] for x in m])),
        "macro_auroc_mean": float(np.mean([x["macro_auroc"] for x in m])),
        "macro_auroc_sd": float(np.std([x["macro_auroc"] for x in m])),
        "accuracy_mean": float(np.mean([x["accuracy_12"] for x in m])),
    }
    print(f"[C] cov-matched random projections ({time.time()-t0:.0f}s): macroF1 "
          f"{out['random_projection_cov_matched']['macro_f1_mean']:.3f}±{out['random_projection_cov_matched']['macro_f1_sd']:.3f}", flush=True)

    # PCA-14 reference (unsupervised 14-dim compression of the same features)
    from sklearn.decomposition import PCA

    def t_pca(d, f, tr, te):
        pp = fit_preprocess(feats[tr])
        Xtr = apply_preprocess(feats[tr], pp)
        Xte = apply_preprocess(feats[te], pp)
        pca = PCA(n_components=len(CONCEPTS), random_state=0)
        return pca.fit_transform(Xtr), pca.transform(Xte)

    m = proto_lr_oof(t_pca, 1)
    out["pca14_reference"] = m[0]
    print("[C] PCA-14 reference:", m[0], flush=True)

    # variance retention by 14 random orthonormal projections of the 517 standardized features
    pp = fit_preprocess(feats[~df["is_dmso"].to_numpy()])
    Xs = apply_preprocess(feats[~df["is_dmso"].to_numpy()], pp)
    tot = float(np.var(Xs, axis=0).sum())
    ytr = y13[~df["is_dmso"].to_numpy()]
    gm = Xs.mean(axis=0)
    tb = 0.0
    for c in range(12):
        mc = Xs[ytr == c].mean(axis=0)
        tb += (ytr == c).sum() * float(((mc - gm) ** 2).sum())
    ret_tot, ret_between = [], []
    for d in range(200):
        rng = np.random.default_rng(500 + d)
        Q, _ = np.linalg.qr(rng.standard_normal((Xs.shape[1], len(CONCEPTS))))
        Z = Xs @ Q
        ret_tot.append(float(np.var(Z, axis=0).sum()) / tot)
        gz = Z.mean(axis=0)
        tbz = 0.0
        for c in range(12):
            mc = Z[ytr == c].mean(axis=0)
            tbz += (ytr == c).sum() * float(((mc - gz) ** 2).sum())
        ret_between.append(tbz / tb)
    out["variance_retention_14_random_projections"] = {
        "dim": int(Xs.shape[1]),
        "expected_fraction_total_variance": 14.0 / Xs.shape[1],
        "mean_fraction_total_variance": float(np.mean(ret_tot)),
        "mean_fraction_between_class_variance": float(np.mean(ret_between)),
        "sd_fraction_between_class_variance": float(np.std(ret_between)),
    }
    print("[C] variance retention:", out["variance_retention_14_random_projections"], flush=True)

    # two-stage encoder null: encoder 517->128->14 trained (MSE, 100 epochs) on random projections,
    # then logistic head on predicted concepts (mirrors mCBM shuffle protocol; fixed epochs).
    import torch
    import torch.nn as nn

    def train_encoder(Xtr, Ttr, seed=0, epochs=100, hidden=128, lr=1e-3, wd=1e-4, batch=64):
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        enc = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, len(CONCEPTS)))
        opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=wd)
        Xt = torch.tensor(Xtr, dtype=torch.float32)
        Tt = torch.tensor(Ttr, dtype=torch.float32)
        rng = np.random.default_rng(seed)
        enc.train()
        for ep in range(epochs):
            perm = rng.permutation(len(Xt))
            for s in range(0, len(Xt), batch):
                idx = perm[s : s + batch]
                opt.zero_grad()
                loss = nn.functional.mse_loss(enc(Xt[idx]), Tt[idx])
                loss.backward()
                opt.step()
        return enc

    enc_res = []
    t0 = time.time()
    for d in range(n_draws_enc):
        preds = {}
        for f in [0, 1, 2, 3]:
            te = (~is_dmso) & (fold == f)
            tr = ~te
            rng = np.random.default_rng(91000 + 1000 * d + f)
            G = rng.standard_normal((feats.shape[1], len(CONCEPTS)))
            Q, _ = np.linalg.qr(G)
            pp = fit_preprocess(feats[tr])
            Xtr = apply_preprocess(feats[tr], pp)
            Xte = apply_preprocess(feats[te], pp)
            Ttr = Xtr @ Q
            Tte = Xte @ Q
            ppc = fit_preprocess(Ttr)
            Ttr_z = apply_preprocess(Ttr, ppc)
            Tte_z = apply_preprocess(Tte, ppc)
            enc = train_encoder(Xtr, Ttr_z, seed=0)
            with torch.no_grad():
                chat_tr = enc(torch.tensor(Xtr, dtype=torch.float32)).numpy()
                chat_te = enc(torch.tensor(Xte, dtype=torch.float32)).numpy()
            proba, _ = lr_fit_predict(chat_tr, y13[tr], chat_te, 1.0, 13, seed=0)
            preds[f] = proba
        P = np.vstack([preds[f] for f in [0, 1, 2, 3]])
        yte = np.concatenate([y13[(~is_dmso) & (fold == f)] for f in [0, 1, 2, 3]])
        assert P.shape[0] == len(yte) == int((~is_dmso).sum())
        enc_res.append(_metrics_from_proba13(P, yte))
    out["encoder_on_random_projection_targets"] = {
        "n_draws": n_draws_enc,
        "macro_f1_mean": float(np.mean([x["macro_f1_12"] for x in enc_res])),
        "macro_f1_sd": float(np.std([x["macro_f1_12"] for x in enc_res])),
        "macro_auroc_mean": float(np.mean([x["macro_auroc"] for x in enc_res])),
        "macro_auroc_sd": float(np.std([x["macro_auroc"] for x in enc_res])),
        "per_draw": enc_res,
        "note": "617->128->14 encoder trained with MSE on 14 orthonormal random projections (100 epochs), logistic head C=1.0 on predicted concepts; matched null for mCBM shuffle (0.6277)",
    }
    print(f"[C] encoder on random-projection targets ({time.time()-t0:.0f}s): macroF1 "
          f"{out['encoder_on_random_projection_targets']['macro_f1_mean']:.3f}±{out['encoder_on_random_projection_targets']['macro_f1_sd']:.3f}", flush=True)
    res["C_random_projection_null"] = out


# ---------------------------------------------------------------- Part D
def part_D(df, res):
    classes13, classes12 = get_classes(df)
    classes13 = classes12 + [DMSO]
    y_map = {c: i for i, c in enumerate(classes13)}
    models = ["BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM"]
    P, y, comp, fold = {}, {}, {}, {}
    key = df["plate"].astype(str) + "|" + df["well"].astype(str)
    for m in models:
        d = pd.read_csv(RUNS / "primary" / f"{m}_oof_probs.csv")
        d = d[d["seed"] == 0].reset_index(drop=True)
        d["key"] = d["plate"].astype(str) + "|" + d["well"].astype(str)
        d = d.set_index("key")
        # align to df treated order
        treated_keys = key[(~df["is_dmso"]).to_numpy()].to_numpy()
        d = d.loc[treated_keys]
        y[m] = np.array([y_map[x] for x in d["y_true_label"]], dtype=int)
        pcols = [f"p_{c}" for c in classes13]
        P[m] = d[pcols].to_numpy(dtype=float)
        comp[m] = d["compound"].astype(str).to_numpy()
        fold[m] = d["fold"].to_numpy()
    for m in models[1:]:
        assert np.array_equal(y[m], y[models[0]]), m
        assert np.array_equal(comp[m], comp[models[0]]), m
    yv = y[models[0]]
    comps = comp[models[0]]
    uniq_comp = np.unique(comps)
    comp_idx = [np.where(comps == c)[0] for c in uniq_comp]

    def metrics_from_proba(m, idx=None):
        Pm = P[m] if idx is None else P[m][idx]
        ym = yv if idx is None else yv[idx]
        P12 = Pm[:, :12]
        P12n = P12 / np.where(P12.sum(axis=1, keepdims=True) > 0, P12.sum(axis=1, keepdims=True), 1.0)
        pred = np.argmax(P12, axis=1)  # DMSO masked in argmax
        logp = np.log(np.clip(P12n[np.arange(len(ym)), ym], 1e-12, None))
        return {
            "macro_f1_12": macro_f1_from_preds(ym, pred, 12),
            "macro_auroc": fast_macro_auroc(ym, P12n, 12),
            "accuracy_12": float((pred == ym).mean()),
            "mean_logp_true": float(logp.mean()),
            "perwell_logp": logp,
        }

    point = {m: metrics_from_proba(m) for m in models}
    rng = np.random.default_rng(20261224)
    boot_idx = []
    for b in range(N_BOOT):
        samp = rng.integers(0, len(uniq_comp), len(uniq_comp))
        idx = np.concatenate([comp_idx[s] for s in samp])
        boot_idx.append(idx)
    boot = {m: {"f1": np.empty(N_BOOT), "auc": np.empty(N_BOOT), "logp": np.empty(N_BOOT)} for m in models}
    for b, idx in enumerate(boot_idx):
        for m in models:
            r = metrics_from_proba(m, idx)
            boot[m]["f1"][b] = r["macro_f1_12"]
            boot[m]["auc"][b] = r["macro_auroc"]
            boot[m]["logp"][b] = r["mean_logp_true"]
    out = {"n_wells": 302, "n_compounds": len(uniq_comp), "n_boot": N_BOOT, "models": {}, "pairs": {}}
    for m in models:
        out["models"][m] = {
            "macro_f1_12": point[m]["macro_f1_12"],
            "macro_f1_ci": [float(np.quantile(boot[m]["f1"], 0.025)), float(np.quantile(boot[m]["f1"], 0.975))],
            "macro_auroc": point[m]["macro_auroc"],
            "macro_auroc_ci": [float(np.quantile(boot[m]["auc"], 0.025)), float(np.quantile(boot[m]["auc"], 0.975))],
            "mean_logp_true": point[m]["mean_logp_true"],
            "mean_logp_true_ci": [float(np.quantile(boot[m]["logp"], 0.025)), float(np.quantile(boot[m]["logp"], 0.975))],
            "se_f1": float(boot[m]["f1"].std()),
            "se_auc": float(boot[m]["auc"].std()),
            "se_logp": float(boot[m]["logp"].std()),
        }
    for a, b in [("vCBM", "CO-TRUE"), ("mCBM", "CO-TRUE"), ("BB-LR", "CO-TRUE"), ("BB-MLP", "CO-TRUE"), ("vCBM", "mCBM")]:
        df1 = boot[a]["f1"] - boot[b]["f1"]
        dauc = boot[a]["auc"] - boot[b]["auc"]
        dlogp = boot[a]["logp"] - boot[b]["logp"]
        out["pairs"][f"{a}-{b}"] = {
            "d_macro_f1": point[a]["macro_f1_12"] - point[b]["macro_f1_12"],
            "d_macro_f1_ci": [float(np.quantile(df1, 0.025)), float(np.quantile(df1, 0.975))],
            "d_macro_f1_se": float(df1.std()),
            "d_macro_f1_mde80": float(2.80 * df1.std()),
            "d_auroc": point[a]["macro_auroc"] - point[b]["macro_auroc"],
            "d_auroc_ci": [float(np.quantile(dauc, 0.025)), float(np.quantile(dauc, 0.975))],
            "d_auroc_se": float(dauc.std()),
            "d_auroc_mde80": float(2.80 * dauc.std()),
            "d_mean_logp": point[a]["mean_logp_true"] - point[b]["mean_logp_true"],
            "d_mean_logp_ci": [float(np.quantile(dlogp, 0.025)), float(np.quantile(dlogp, 0.975))],
            "d_mean_logp_se": float(dlogp.std()),
            "d_mean_logp_mde80": float(2.80 * dlogp.std()),
        }
        print(f"[D] {a}-{b}: dF1={out['pairs'][f'{a}-{b}']['d_macro_f1']:.3f} "
              f"[{out['pairs'][f'{a}-{b}']['d_macro_f1_ci'][0]:.3f},{out['pairs'][f'{a}-{b}']['d_macro_f1_ci'][1]:.3f}] "
              f"SE={out['pairs'][f'{a}-{b}']['d_macro_f1_se']:.3f} | dAUC={out['pairs'][f'{a}-{b}']['d_auroc']:.3f} "
              f"SE={out['pairs'][f'{a}-{b}']['d_auroc_se']:.3f} | dlogp={out['pairs'][f'{a}-{b}']['d_mean_logp']:.3f} "
              f"SE={out['pairs'][f'{a}-{b}']['d_mean_logp_se']:.3f}", flush=True)
    # leakage fraction of the accuracy-type gaps relative to the black-box reference
    g_f1 = out["pairs"]["BB-LR-CO-TRUE"]["d_macro_f1"]
    g_auc = out["pairs"]["BB-LR-CO-TRUE"]["d_auroc"]
    out["leakage_fraction_vs_BB-LR"] = {
        "vCBM": {"macro_f1": out["pairs"]["vCBM-CO-TRUE"]["d_macro_f1"] / g_f1,
                 "macro_auroc": out["pairs"]["vCBM-CO-TRUE"]["d_auroc"] / g_auc},
        "mCBM": {"macro_f1": out["pairs"]["mCBM-CO-TRUE"]["d_macro_f1"] / g_f1,
                 "macro_auroc": out["pairs"]["mCBM-CO-TRUE"]["d_auroc"] / g_auc},
        "note": "gap over CO-TRUE divided by BB-LR over CO-TRUE gap; >1 means the bottleneck exceeds the black-box reference",
    }
    res["D_candidate_metric_power"] = out


# ---------------------------------------------------------------- Part E
def part_E(df, order, res, n_sim_null=400, n_sim=200):
    rng = np.random.default_rng(424242)
    y = encode_labels(df["label"].to_numpy()[order], get_classes(df)[1])
    fold = df["primary_fold"].astype(int).to_numpy()[order]
    fold_idx = [np.where(fold == k)[0] for k in range(4)]
    o = pd.read_csv(RUNS / "primary" / "vCBM_oof_concepts.csv")
    o0 = o[o["seed"] == 0].reset_index(drop=True)
    rc = np.column_stack([o0[f"z_hat_{c}"].to_numpy() - o0[f"z_true_{c}"].to_numpy() for c in CONCEPTS])
    # within-class covariance (empirical) of the corrected residuals
    Sw = np.zeros((14, 14))
    for c in range(12):
        m = y == c
        if m.sum() > 1:
            D = rc[m] - rc[m].mean(axis=0)
            Sw += D.T @ D
    Sw /= max(len(rc) - 12, 1)
    sw = Sw + 1e-8 * np.eye(14)
    # fixed class signal directions (unit vectors)
    U = rng.standard_normal((12, 14))
    U /= np.linalg.norm(U, axis=1, keepdims=True)

    def one_sim(args):
        s, seed = args
        r = np.random.default_rng(seed)
        muf = s * U  # 12 x 14
        P = np.zeros((len(y), 12))
        Rall = np.zeros((len(y), 14))
        for k in range(4):
            te = fold_idx[k]
            tr = np.setdiff1d(np.arange(len(y)), te)
            R = np.empty((len(y), 14))
            for sub in (tr, te):
                R[sub] = r.multivariate_normal(np.zeros(14), Sw, size=len(sub)) + muf[y[sub]]
            Rall[te] = R[te]
            clf = fit_multinom_lr(R[tr], y[tr], n_classes=12, C=1.0)
            P[te] = predict_proba_padded(clf, R[te], 12)
        q = label_structure_stats(Rall, y, 12)
        return macro_f1_from_proba(y, P), fast_macro_auroc(y, P, 12), q["ratio_trB_trW"]

    from joblib import Parallel, delayed

    def run_level(s, n, seed0):
        return Parallel(n_jobs=8, batch_size=8)(delayed(one_sim)((s, seed0 + i)) for i in range(n))

    # null calibration (s=0)
    t0 = time.time()
    null = np.array(run_level(0.0, n_sim_null, 1000000))
    null_f1, null_auc, null_q = null[:, 0], null[:, 1], null[:, 2]
    c95_f1 = float(np.quantile(null_f1, 0.95))
    c95_auc = float(np.quantile(null_auc, 0.95))
    c95_q = float(np.quantile(null_q, 0.95))
    out = {
        "note": "parametric simulation: within-class covariance = empirical covariance of the corrected vCBM residuals; class means = s*U_c (fixed random unit directions); per-fold probe exactly as the residual probe (Multinomial LR C=1.0, trained on ~226 wells, tested on the fold). n=302 wells / 12 classes / 38 compounds.",
        "n_sim_null": n_sim_null,
        "null_probe_macro_f1_mean": float(null_f1.mean()),
        "null_probe_macro_f1_sd": float(null_f1.std()),
        "null_probe_macro_auroc_mean": float(null_auc.mean()),
        "null_probe_macro_auroc_sd": float(null_auc.std()),
        "null_quadratic_ratio_mean": float(null_q.mean()),
        "null_quadratic_ratio_sd": float(null_q.std()),
        "critical_q95_probe_macro_f1": c95_f1,
        "critical_q95_probe_macro_auroc": c95_auc,
        "critical_q95_quadratic_ratio": c95_q,
        "observed_permutation_null_reference": {
            "probe_macro_f1_mean": 0.0761, "probe_macro_f1_sd": 0.0368,
            "probe_macro_auroc_mean": 0.5034, "probe_macro_auroc_sd": 0.0447,
            "source": "h1_residual_probe.json (vCBM)",
        },
        "observed_vCBM_values_to_compare": {
            "probe_macro_f1": 0.1155, "probe_macro_auroc": 0.5607,
            "note": "computed on the (units-corrupted) stored residuals -> not a valid test (see part A)",
        },
        "power_curve": [],
    }
    print(f"[E] null calibration done in {time.time()-t0:.0f}s: probe F1 {null_f1.mean():.3f}±{null_f1.std():.3f}, "
          f"AUROC {null_auc.mean():.3f}±{null_auc.std():.3f}, quad {null_q.mean():.3f}±{null_q.std():.3f}", flush=True)

    # signal levels s (class mean shift in residual SD units along fixed random directions)
    levels = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3]
    for s in levels:
        sims = np.array(run_level(s, n_sim, 2000000 + int(1000 * s)))
        f1, auc, q = sims[:, 0], sims[:, 1], sims[:, 2]
        etas = []
        # theoretical between/all variance fraction for this s: tr(B) ~ n*mean_c ||s U_c||^2 ; tr(W) = n*tr(Sw)
        tb = len(y) * (s ** 2) * float((U ** 2).sum(axis=1).mean()) if s > 0 else 0.0
        tw = len(y) * float(np.trace(Sw))
        out["power_curve"].append(
            {
                "s": s,
                "mean_quadratic_ratio": float(q.mean()),
                "frac_between_variance_theory": tb / max(tb + tw, 1e-12),
                "probe_macro_f1_mean": float(f1.mean()),
                "probe_macro_f1_sd": float(f1.std()),
                "probe_macro_auroc_mean": float(auc.mean()),
                "probe_macro_auroc_sd": float(auc.std()),
                "power_probe_macro_f1": float((f1 > c95_f1).mean()),
                "power_probe_macro_auroc": float((auc > c95_auc).mean()),
                "power_quadratic": float((q > c95_q).mean()),
                "n_sim": n_sim,
            }
        )
        print(f"[E] s={s:.2f}: probe F1 {f1.mean():.3f} power {out['power_curve'][-1]['power_probe_macro_f1']:.2f} | "
              f"AUROC {auc.mean():.3f} power {out['power_curve'][-1]['power_probe_macro_auroc']:.2f} | "
              f"quad power {out['power_curve'][-1]['power_quadratic']:.2f}", flush=True)

    # minimum detectable probe macro-AUROC at 80% power (interpolate on mean AUROC)
    pcs = out["power_curve"]
    aurocs = [p["probe_macro_auroc_mean"] for p in pcs if p["s"] > 0]
    pw = [p["power_probe_macro_auroc"] for p in pcs if p["s"] > 0]
    mde = None
    for i in range(1, len(pw)):
        if pw[i - 1] < 0.8 <= pw[i]:
            frac = (0.8 - pw[i - 1]) / max(pw[i] - pw[i - 1], 1e-9)
            mde = aurocs[i - 1] + frac * (aurocs[i] - aurocs[i - 1])
            break
    out["probe_macro_auroc_mde80_approx"] = mde
    out["probe_macro_auroc_min_overline_from_sim"] = float(np.max(aurocs)) if aurocs else None
    res["E_probe_power_simulation"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A,B,C,D,E")
    ap.add_argument("--n-draws", type=int, default=30)
    ap.add_argument("--n-sim", type=int, default=200)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--n-draws-enc", type=int, default=2)
    args = ap.parse_args()
    parts = args.parts.split(",")
    out_path = OUT / ("h1_hardening_power" + args.out_suffix + ".json")
    res = {}
    if out_path.exists():
        try:
            res = json.loads(out_path.read_text())
        except Exception:
            res = {}
    df, feature_cols, _ = load_table()
    order = None
    if "A" in parts:
        order = part_A(df, res)
    if order is None:
        treat = (~df["is_dmso"]).to_numpy()
        order = np.concatenate([np.where(treat & (df["primary_fold"].astype(int).to_numpy() == f))[0] for f in [0, 1, 2, 3]])
    if "B" in parts:
        part_B(df, order, res)
    if "C" in parts:
        part_C(df, res, n_draws=args.n_draws, n_draws_enc=args.n_draws_enc)
    if "D" in parts:
        part_D(df, res)
    if "E" in parts:
        part_E(df, order, res, n_sim=args.n_sim)
    save_json(res, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
