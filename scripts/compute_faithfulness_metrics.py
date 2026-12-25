#!/usr/bin/env python3
"""Compute H1-H4 faithfulness metrics for profile models on the primary split.

Reads experiments/runs/<mode>/* outputs (requires rerun with saved train stats)
and writes experiments/metrics/<mode>/h1..h4 tables.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(os.environ.get("CONCEPTFAITH_ROOT", Path(__file__).resolve().parents[1]))
RUNS = ROOT / "experiments/runs"
PGCBM_RUNS = ROOT / "experiments/pgcbm_runs"
METRICS = ROOT / "experiments/metrics"
CONCEPTS = [
    "nuclear_area",
    "nuclear_eccentricity",
    "chromatin_condensation",
    "nuclear_dapi_content",
    "nuclear_to_cell_area_ratio",
    "microtubule_intensity",
    "microtubule_texture_contrast",
    "actin_intensity",
    "actin_texture_contrast",
    "cortical_actin_index",
    "cell_area",
    "cell_eccentricity",
    "cell_density",
    "cell_cell_contact",
]
DMSO = "DMSO"
N_BOOT = 10000
BOOT_SEED = 20261221


def load_links():
    bank = pd.read_csv(ROOT / "experiments/concept-bank.csv")
    rows = []
    for _, r in bank.iterrows():
        for part in str(r["expected_links"]).split(";"):
            part = part.strip()
            if ":" not in part:
                continue
            moa, d = part.split(":", 1)
            rows.append({"concept": r["concept_id"], "moa": moa.strip(), "direction": d.strip()})
    links = pd.DataFrame(rows)
    links["type"] = np.where(links["direction"].isin(["up", "down"]), "directional", "exploratory")
    return links


def macro_f1_counts(y, p, n_classes, eval_labels):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    cm = np.bincount(y * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.mean([f1[c] for c in eval_labels]))


def softmax(logits, axis=-1):
    x = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def auc_fast(y, x):
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n = len(y)
    if n1 == 0 or n1 == n:
        return np.nan
    ranks = rankdata(x)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (n - n1)))


def compound_bootstrap_metric(df, y_col, p_col, n_classes, eval_labels, n_boot=N_BOOT, seed=BOOT_SEED + 17):
    compounds = sorted(df["compound"].unique())
    idx_by_comp = {c: np.where(df["compound"].to_numpy() == c)[0] for c in compounds}
    y = df[y_col].to_numpy(dtype=int)
    p = df[p_col].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=float)
    k = len(compounds)
    for b in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([idx_by_comp[compounds[j]] for j in picks])
        stats[b] = macro_f1_counts(y[idx], p[idx], n_classes, eval_labels)
    return stats


def paired_bootstrap_diffs(pred_by_model, n_classes, eval_labels, n_boot=N_BOOT, seed=BOOT_SEED):
    """pred_by_model: model -> DataFrame with plate,well,compound,y,p aligned by plate/well."""
    models = list(pred_by_model.keys())
    keys = pred_by_model[models[0]][["plate", "well"]].astype(str).agg("|".join, axis=1)
    dfs = []
    for m in models:
        d = pred_by_model[m].copy().reset_index(drop=True)
        assert (d[["plate", "well"]].astype(str).agg("|".join, axis=1).to_numpy() == keys.to_numpy()).all(), f"order mismatch {m}"
        dfs.append(d)
    y = dfs[0]["y"].to_numpy(dtype=int)
    comp = dfs[0]["compound"].to_numpy()
    compounds = sorted(pd.unique(comp))
    idx_by_comp = {c: np.where(comp == c)[0] for c in compounds}
    preds = {m: dfs[i]["p"].to_numpy(dtype=int) for i, m in enumerate(models)}
    point = {m: macro_f1_counts(y, preds[m], n_classes, eval_labels) for m in models}
    rng = np.random.default_rng(seed)
    arr = {m: np.empty(n_boot) for m in models}
    k = len(compounds)
    for b in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([idx_by_comp[compounds[j]] for j in picks])
        for m in models:
            arr[m][b] = macro_f1_counts(y[idx], preds[m][idx], n_classes, eval_labels)
    out = {"point": point, "bootstrap": {}}
    for m in models:
        lo, hi = np.percentile(arr[m], [2.5, 97.5])
        out["bootstrap"][m] = {"ci_low": float(lo), "ci_high": float(hi)}
    out["pairwise_diff"] = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = models[i], models[j]
            diff = arr[a] - arr[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            out["pairwise_diff"][f"{a} - {b}"] = {
                "point": float(point[a] - point[b]),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "p_two_sided_boot": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
            }
    return out


# ---------------- loading model concepts / heads ----------------
def standardize_head_for_concepts(cdf, model_name, head_json):
    """Return z (n,14), W_row (n,13,14), b_row (n,13), q10,q90 (n,14), z_true (n,14)."""
    clusters13 = head_json[next(iter(head_json))]["classes13"]
    n = len(cdf)
    z = np.empty((n, len(CONCEPTS)))
    z_true = np.empty((n, len(CONCEPTS)))
    q10 = np.empty((n, len(CONCEPTS)))
    q90 = np.empty((n, len(CONCEPTS)))
    W_row = np.empty((n, len(clusters13), len(CONCEPTS)))
    b_row = np.empty((n, len(clusters13)))
    for i, r in cdf.reset_index(drop=True).iterrows():
        fold = int(r["fold"])
        key = f"fold_{fold}_seed_0"
        hw = head_json[key]
        coef = np.asarray(hw["coef"], dtype=float)
        intercept = np.asarray(hw["intercept"], dtype=float)
        assert hw["classes13"] == clusters13
        if model_name == "CO-TRUE":
            z[i] = [float(r[f"z_true_{c}"]) for c in CONCEPTS]
            z_true[i] = z[i]
            q10[i] = [float(r[f"train_q10_z_true_{c}"]) for c in CONCEPTS]
            q90[i] = [float(r[f"train_q90_z_true_{c}"]) for c in CONCEPTS]
            W_row[i] = coef
            b_row[i] = intercept
        else:
            z[i] = [float(r[f"z_hat_{c}"]) for c in CONCEPTS]
            z_true[i] = [float(r[f"z_true_{c}"]) for c in CONCEPTS]
            q10[i] = [float(r[f"train_q10_z_hat_{c}"]) for c in CONCEPTS]
            q90[i] = [float(r[f"train_q90_z_hat_{c}"]) for c in CONCEPTS]
            mu = np.array([float(r[f"train_mean_c_hat_{c}"]) for c in CONCEPTS])
            sd = np.array([float(r[f"train_sd_c_hat_{c}"]) for c in CONCEPTS])
            W_row[i] = coef * sd[None, :]
            b_row[i] = intercept + coef @ mu
    return z, z_true, W_row, b_row, q10, q90, clusters13


def logits_from(z, W_row, b_row):
    return np.einsum("nc,nkc->nk", z, W_row) + b_row


def _run_dir(mode, model_name):
    return PGCBM_RUNS / mode if model_name == "PG-CBM" else RUNS / mode


def load_model_bundle(mode, model_name, links, run_dir=None):
    if run_dir is None:
        run_dir = _run_dir(mode, model_name)
    run_dir = Path(run_dir)
    probs = pd.read_csv(run_dir / f"{model_name}_oof_probs.csv")
    probs = probs[probs["seed"] == 0].reset_index(drop=True)
    # drop probability columns from copy? keep
    if model_name == "CO-TRUE":
        cdf = pd.read_csv(run_dir / "CO-TRUE_oof_concepts.csv")
        head_json = json.load(open(run_dir / "CO-TRUE_head_weights.json"))
    elif model_name in ("vCBM", "mCBM", "PG-CBM"):
        cdf = pd.read_csv(run_dir / f"{model_name}_oof_concepts.csv")
        cdf = cdf[cdf["seed"] == 0].reset_index(drop=True)
        head_json = json.load(open(run_dir / f"{model_name}_head_weights.json"))
    else:
        return None
    # align cdf rows to probs by plate, well
    key_c = cdf["plate"].astype(str) + "|" + cdf["well"].astype(str)
    key_p = probs["plate"].astype(str) + "|" + probs["well"].astype(str)
    assert len(key_p) == len(key_c) and set(key_p) == set(key_c), f"key mismatch {model_name}"
    cdf = cdf.set_index(key_c).loc[key_p.to_numpy()].reset_index(drop=True)
    # audit is restricted to treated wells (DMSO is training-only reference)
    treated_mask = probs["moa"].to_numpy() != DMSO
    if not treated_mask.all():
        probs = probs[treated_mask].reset_index(drop=True)
        cdf = cdf[treated_mask].reset_index(drop=True)
    z, z_true, W_row, b_row, q10, q90, classes13 = standardize_head_for_concepts(cdf, model_name, head_json)
    # sanity check logits reproduce stored probabilities
    logits = logits_from(z, W_row, b_row)
    probs_re = softmax(logits, axis=1)
    p_cols = [f"p_{c}" for c in classes13]
    max_diff = float(np.abs(probs_re - probs[p_cols].to_numpy()).max())
    return {
        "model": model_name,
        "probs": probs,
        "cdf": cdf,
        "z": z,
        "z_true": z_true,
        "W_row": W_row,
        "b_row": b_row,
        "q10": q10,
        "q90": q90,
        "classes13": classes13,
        "max_prob_diff": max_diff,
    }


def predict_from(bundle, z, classes13):
    logits = logits_from(z, bundle["W_row"], bundle["b_row"])
    probs = softmax(logits, axis=1)
    return probs, np.argmax(logits, axis=1)


def restrict_treated(pred, classes13):
    """For treated-only evaluation (primary/random), DMSO is not a valid prediction."""
    dmso_idx = classes13.index(DMSO)
    return np.where(np.asarray(pred) == dmso_idx, -1, np.asarray(pred))


def h1_metrics(mode, out_dir):
    probs_by_model = {}
    for m in ["BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM", "PG-CBM"]:
        p = _run_dir(mode, m) / f"{m}_oof_probs.csv"
        if p.exists():
            d = pd.read_csv(p)
            d = d[(d["seed"] == 0) & (d["moa"] != DMSO)].reset_index(drop=True)
            probs_by_model[m] = d
    # build predicted 12-class index (exclude DMSO col)
    pred = {}
    for m, d in probs_by_model.items():
        classes = [c[2:] for c in d.columns if c.startswith("p_")]
        dmso_idx = classes.index(DMSO)
        proba = d[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
        proba12 = proba.copy()
        proba12[:, dmso_idx] = -np.inf
        pred[m] = pd.DataFrame({
            "plate": d["plate"], "well": d["well"], "compound": d["compound"],
            "y": d["y_true_idx"].to_numpy(dtype=int), "p": np.argmax(proba12, axis=1),
        })
    eval_labels12 = list(range(12))
    res = {"mode": mode, "n_wells": int(len(pred[next(iter(pred))]))}
    # sufficiency gaps and leak gaps from pairwise bootstrap over available pairs
    pairs = {}
    for a, b, label in [("BB-LR", "CO-TRUE", "G_suff_BB-LR_vs_CO-TRUE"),
                        ("BB-MLP", "CO-TRUE", "G_suff_BB-MLP_vs_CO-TRUE"),
                        ("vCBM", "CO-TRUE", "Delta_leak_vCBM_vs_CO-TRUE"),
                        ("mCBM", "CO-TRUE", "Delta_leak_mCBM_vs_CO-TRUE"),
                        ("PG-CBM", "CO-TRUE", "Delta_leak_PG-CBM_vs_CO-TRUE")]:
        if a in pred and b in pred:
            pb = paired_bootstrap_diffs({a: pred[a], b: pred[b]}, 13, eval_labels12)
            pairs[label] = pb
    res["gaps"] = pairs
    # concept prediction quality for vCBM/mCBM seed 0 pooled OOF
    qrows = []
    for m in ["vCBM", "mCBM", "PG-CBM"]:
        bundle = load_model_bundle(mode, m, None)
        if bundle is None:
            continue
        for j, c in enumerate(CONCEPTS):
            yt = bundle["z_true"][:, j]
            yh = bundle["z"][:, j]
            sse = np.sum((yt - yh) ** 2)
            sst = np.sum((yt - yt.mean()) ** 2)
            r2 = 1 - sse / sst if sst > 0 else np.nan
            mae = np.mean(np.abs(yt - yh))
            corr = np.corrcoef(yt, yh)[0, 1] if np.std(yt) > 0 and np.std(yh) > 0 else np.nan
            qrows.append({"model": m, "concept": c, "r2": float(r2), "mae": float(mae), "pearson_r": float(corr)})
    qdf = pd.DataFrame(qrows)
    qdf.to_csv(out_dir / "h1_concept_prediction_error.csv", index=False)
    res["concept_prediction_error_mean"] = qdf.groupby("model")[["r2", "mae", "pearson_r"]].mean().to_dict("index") if len(qdf) else {}
    with open(out_dir / "h1_concept_leakage.json", "w") as f:
        json.dump(res, f, indent=2, default=str)
    return res, qdf


def attribute_matrix(z, W_row, y_pred):
    # a_{i,c} = z_{i,c} * w_{yhat_i,c}
    n, nc = z.shape
    a = np.empty_like(z)
    for i in range(n):
        a[i] = z[i] * W_row[i, int(y_pred[i]), :]
    return a


def h2_metrics(mode, out_dir, models=None):
    all_rows = []
    single_rows = []
    details = {}
    for m in (models or ["CO-TRUE", "vCBM", "mCBM"]):
        bundle = load_model_bundle(mode, m, None)
        if bundle is None:
            continue
        z = bundle["z"]
        z_true = bundle["z_true"]
        W_row = bundle["W_row"]
        b_row = bundle["b_row"]
        classes13 = bundle["classes13"]
        y = bundle["probs"]["y_true_idx"].to_numpy(dtype=int)
        comp = bundle["probs"]["compound"].to_numpy()
        probs_intact, pred_intact13 = predict_from(bundle, z, classes13)
        dmso_idx_h2 = classes13.index(DMSO)
        if True:
            # treated-only endpoint: choose best non-DMSO class
            p_tmp = probs_intact.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
            pred_intact = np.argmax(p_tmp, axis=1)
        else:
            pred_intact = pred_intact13
        p_intact_true = probs_intact[np.arange(len(y)), y]
        a = attribute_matrix(z, W_row, pred_intact)
        abs_a = np.abs(a)
        top_order = np.argsort(-abs_a, axis=1)  # per-well top concepts
        eval_labels = list(range(12))
        intact_macro_f1 = macro_f1_counts(y, pred_intact, 13, eval_labels)
        rng = np.random.default_rng(20261221 + 5)
        random_draws = [rng.permutation(len(CONCEPTS)) for _ in range(100)]
        for k in [1, 3, 5, 7]:
            # prep top-k sets
            top_sets = [top_order[i, :k] for i in range(len(y))]
            # top-k ablation
            z_abl = z.copy()
            for i in range(len(y)):
                z_abl[i, top_sets[i]] = 0.0
            probs_abl, pred_abl13 = predict_from(bundle, z_abl, classes13)
            if True:
                p_tmp = probs_abl.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
                pred_abl = np.argmax(p_tmp, axis=1)
            else:
                pred_abl = pred_abl13
            p_abl_true = probs_abl[np.arange(len(y)), y]
            nec_drop_top = p_intact_true - p_abl_true
            ll_top = -np.log(np.clip(p_abl_true, 1e-12, 1)) + np.log(np.clip(p_intact_true, 1e-12, 1))
            mf1_abl_top = macro_f1_counts(y, pred_abl, 13, eval_labels)
            # top-k sufficiency (keep only top-k; zero others)
            z_keep = np.zeros_like(z)
            for i in range(len(y)):
                z_keep[i, top_sets[i]] = z[i, top_sets[i]]
            probs_keep_top, pred_keep13 = predict_from(bundle, z_keep, classes13)
            if True:
                p_tmp = probs_keep_top.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
                pred_keep_top = np.argmax(p_tmp, axis=1)
            else:
                pred_keep_top = pred_keep13
            mf1_keep_top = macro_f1_counts(y, pred_keep_top, 13, eval_labels)
            pres_top = float((pred_keep_top == pred_intact).mean())
            # random-k controls across 100 draws
            rand_nec, rand_ll, rand_mf1_abl, rand_mf1_keep, rand_pres = [], [], [], [], []
            rand_nec_per_well = np.zeros(len(y))
            for perm in random_draws:
                sets = [perm[:k] for _ in range(len(y))]
                z_a = z.copy()
                z_k = np.zeros_like(z)
                for i in range(len(y)):
                    z_a[i, sets[i]] = 0.0
                    z_k[i, sets[i]] = z[i, sets[i]]
                p_a, pred_a13 = predict_from(bundle, z_a, classes13)
                p_k, pred_k13 = predict_from(bundle, z_k, classes13)
                if True:
                    p_tmp = p_a.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
                    pred_a = np.argmax(p_tmp, axis=1)
                    p_tmp = p_k.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
                    pred_k = np.argmax(p_tmp, axis=1)
                else:
                    pred_a, pred_k = pred_a13, pred_k13
                p_at = p_a[np.arange(len(y)), y]
                rand_nec_per_well += (p_intact_true - p_at)
                rand_nec.append(float(np.mean(p_intact_true - p_at)))
                rand_ll.append(float(np.mean(-np.log(np.clip(p_at, 1e-12, 1)) + np.log(np.clip(p_intact_true, 1e-12, 1)))))
                rand_mf1_abl.append(macro_f1_counts(y, pred_a, 13, eval_labels))
                rand_mf1_keep.append(macro_f1_counts(y, pred_k, 13, eval_labels))
                rand_pres.append(float((pred_k == pred_intact).mean()))
            rand_nec_per_well /= len(random_draws)
            diff_per_well = nec_drop_top - rand_nec_per_well
            # compound cluster bootstrap CI of mean diff
            compounds = sorted(np.unique(comp))
            idx_by_comp = {c: np.where(comp == c)[0] for c in compounds}
            rng_b = np.random.default_rng(20261221 + 100 + k)
            boots = np.empty(2000)
            for bi in range(2000):
                picks = rng_b.integers(0, len(compounds), size=len(compounds))
                idx = np.concatenate([idx_by_comp[compounds[j]] for j in picks])
                boots[bi] = diff_per_well[idx].mean()
            ci = np.percentile(boots, [2.5, 97.5])
            all_rows.append({
                "model": m, "k": k, "n_wells": len(y),
                "intact_macro_f1": intact_macro_f1,
                "nec_drop_topk": float(np.mean(nec_drop_top)),
                "nec_drop_randomk_mean": float(np.mean(rand_nec)),
                "nec_drop_diff": float(np.mean(diff_per_well)),
                "nec_drop_diff_ci_low": float(ci[0]), "nec_drop_diff_ci_high": float(ci[1]),
                "logloss_inc_topk": float(np.mean(ll_top)),
                "logloss_inc_randomk_mean": float(np.mean(rand_ll)),
                "macro_f1_ablate_topk": mf1_abl_top,
                "macro_f1_ablate_randomk_mean": float(np.mean(rand_mf1_abl)),
                "macro_f1_suff_topk": mf1_keep_top,
                "macro_f1_suff_randomk_mean": float(np.mean(rand_mf1_keep)),
                "present_topk": pres_top,
                "present_randomk_mean": float(np.mean(rand_pres)),
            })
        # single-concept ablation curve
        mean_abs_attr = abs_a.mean(axis=0)
        for j, c in enumerate(CONCEPTS):
            z_a = z.copy()
            z_a[:, j] = 0.0
            probs_a, pred_a13 = predict_from(bundle, z_a, classes13)
            if True:
                p_tmp = probs_a.copy(); p_tmp[:, dmso_idx_h2] = -np.inf
                pred_a = np.argmax(p_tmp, axis=1)
            else:
                pred_a = pred_a13
            p_a_true = probs_a[np.arange(len(y)), y]
            single_rows.append({
                "model": m, "concept": c,
                "mean_abs_attribution": float(mean_abs_attr[j]),
                "delta_p_true_mean": float(np.mean(p_intact_true - p_a_true)),
                "delta_macro_f1": float(intact_macro_f1 - macro_f1_counts(y, pred_a, 13, eval_labels)),
            })
    pd.DataFrame(all_rows).to_csv(out_dir / "h2_necessity_sufficiency.csv", index=False)
    pd.DataFrame(single_rows).to_csv(out_dir / "h2_single_concept_ablation.csv", index=False)
    return all_rows, single_rows


def link_metrics(z, cdf, links, n_boot=2000, n_perm=1000, seed=BOOT_SEED):
    """Oriented link AUROCs with compound bootstrap and compound-label permutation null.

    Fast implementation: rank each concept vector once per bootstrap/permutation
    draw and compute binary AUROC via Mann-Whitney rank sums (ties averaged).
    """
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    moa = cdf["moa"].to_numpy()
    comp = cdf["compound"].to_numpy()
    compounds = sorted(pd.unique(comp))
    idx_by_comp = {c: np.where(comp == c)[0] for c in compounds}
    n = len(moa)
    # concept rank matrix on full z (once)
    R0 = np.vstack([rankdata(z[:, j]) for j in range(z.shape[1])])  # (C, n)
    link_js = np.array([CONCEPTS.index(c) for c in dir_links["concept"]], dtype=int)
    link_m = dir_links["moa"].to_numpy()
    link_sign = np.array([1.0 if d == "up" else -1.0 for d in dir_links["direction"]])
    out_rows = []
    for li, (_, l) in enumerate(dir_links.iterrows()):
        y_m = moa == l["moa"]
        raw = auc_fast(y_m, z[:, link_js[li]])
        ori = raw if l["direction"] == "up" else 1 - raw
        out_rows.append({"concept": l["concept"], "moa": l["moa"], "direction": l["direction"],
                         "n_moa_wells": int(y_m.sum()), "auc_raw_other": float(raw),
                         "auc_oriented_other": float(ori)})
    link_df = pd.DataFrame(out_rows)
    conc = float((link_df["auc_oriented_other"] > 0.5).mean())
    mean_ori = float(link_df["auc_oriented_other"].mean())
    rng = np.random.default_rng(seed)
    b_conc = np.empty(n_boot)
    b_mean = np.empty(n_boot)
    k = len(compounds)
    comp_idx_arrays = [idx_by_comp[c] for c in compounds]
    # directed link lookup per MoA (for permutation null)
    unique_moas = list(dict.fromkeys(dir_links["moa"].tolist()))
    for b in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([comp_idx_arrays[p] for p in picks])
        nr = len(idx)
        zb = z[idx]
        Rb = np.vstack([rankdata(zb[:, j]) for j in range(zb.shape[1])])
        moa_b = moa[idx]
        vals = []
        for li in range(len(dir_links)):
            y_m = moa_b == link_m[li]
            n1 = int(y_m.sum())
            if n1 == 0 or n1 == nr:
                continue
            raw = (Rb[link_js[li], y_m].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (nr - n1))
            vals.append(raw if link_sign[li] > 0 else 1.0 - raw)
        vals = np.array(vals)
        b_conc[b] = np.mean(vals > 0.5)
        b_mean[b] = np.mean(vals)
    # compound-level label permutation null
    comp_moa = cdf.drop_duplicates("compound").set_index("compound")["moa"].to_dict()
    comp_order = sorted(comp_moa.keys())
    true_labels = np.array([comp_moa[c] for c in comp_order])
    comp_pos = {c: i for i, c in enumerate(comp_order)}
    idx_map = np.empty(n, dtype=int)
    for c in comp_order:
        idx_map[idx_by_comp[c]] = comp_pos[c]
    perm_mean = np.empty(n_perm)
    perm_conc = np.empty(n_perm)
    for p in range(n_perm):
        perm_labels = rng.permutation(true_labels)
        well_moa = perm_labels[idx_map]
        vals = []
        for li in range(len(dir_links)):
            y_m = well_moa == link_m[li]
            n1 = int(y_m.sum())
            if n1 == 0 or n1 == n:
                continue
            raw = (R0[link_js[li], y_m].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (n - n1))
            vals.append(raw if link_sign[li] > 0 else 1.0 - raw)
        vals = np.array(vals)
        perm_mean[p] = np.mean(vals)
        perm_conc[p] = np.mean(vals > 0.5)
    res = {
        "n_links": int(len(link_df)),
        "concordance_oriented_auc_gt_0.5": conc,
        "mean_oriented_auc": mean_ori,
        "bootstrap_concordance": {"ci_low": float(np.percentile(b_conc, 2.5)), "ci_high": float(np.percentile(b_conc, 97.5))},
        "bootstrap_mean_oriented": {"ci_low": float(np.percentile(b_mean, 2.5)), "ci_high": float(np.percentile(b_mean, 97.5))},
        "permutation_null_mean_oriented": {
            "null_mean": float(np.mean(perm_mean)),
            "null_sd": float(np.std(perm_mean)),
            "p_perm_ge_observed": float((1 + np.sum(perm_mean >= mean_ori)) / (1 + n_perm)),
        },
        "permutation_null_concordance": {
            "null_mean": float(np.mean(perm_conc)),
            "null_sd": float(np.std(perm_conc)),
            "p_perm_ge_observed": float((1 + np.sum(perm_conc >= conc)) / (1 + n_perm)),
        },
    }
    return link_df, res


def h3_metrics(mode, out_dir, links, models=None):
    rows = []
    summaries = {}
    cdf_base = None
    for m in (models or ["CO-TRUE", "vCBM", "mCBM"]):
        bundle = load_model_bundle(mode, m, links)
        if bundle is None:
            continue
        cdf = bundle["cdf"].copy()
        cdf["moa"] = bundle["probs"]["moa"].to_numpy()
        cdf["compound"] = bundle["probs"]["compound"].to_numpy()
        cdf_base = cdf
        # predicted concepts (z) and true concepts
        for kind, zmat in [("model_activation", bundle["z"]), ("true_concept", bundle["z_true"])]:
            if m == "CO-TRUE" and kind == "true_concept":
                pass
            link_df, summary = link_metrics(zmat, cdf, links)
            link_df["model"] = m
            link_df["kind"] = kind
            rows.append(link_df)
            summaries[f"{m}:{kind}"] = summary
        # attribution validity: top1/top3 in expected concept set
        probs_intact, pred_intact13 = predict_from(bundle, bundle["z"], bundle["classes13"])
        if True:
            p_tmp = probs_intact.copy(); p_tmp[:, bundle["classes13"].index(DMSO)] = -np.inf
            pred_intact = np.argmax(p_tmp, axis=1)
        else:
            pred_intact = pred_intact13
        a = attribute_matrix(bundle["z"], bundle["W_row"], pred_intact)
        top_order = np.argsort(-np.abs(a), axis=1)
        exp_map = {}
        for _, l in links.iterrows():
            exp_map.setdefault(l["moa"], set()).add(l["concept"])
        valid_idx = [i for i, moa in enumerate(cdf["moa"]) if moa in exp_map]
        top1_hit = []
        top3_hit = []
        per_moa = {}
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
        summaries[f"{m}:attribution_validity"] = {
            "n_wells_with_expected_set": len(valid_idx),
            "top1_in_expected": float(np.mean(top1_hit)) if top1_hit else None,
            "top3_intersects_expected": float(np.mean(top3_hit)) if top3_hit else None,
            "per_moa": per_moa,
        }
    pd.concat(rows, ignore_index=True).to_csv(out_dir / "h3_link_concordance.csv", index=False)
    with open(out_dir / "h3_link_concordance_summary.json", "w") as f:
        json.dump(summaries, f, indent=2, default=str)
    return summaries


def h4_metrics(mode, out_dir, links, n_boot=5000, n_perm=1000, models=None):
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    classes13_ref = None
    results = {"clamping": {}, "donor_swap": {}}
    for m in (models or ["CO-TRUE", "vCBM", "mCBM"]):
        bundle = load_model_bundle(mode, m, links)
        if bundle is None:
            continue
        z = bundle["z"]
        z_true = bundle["z_true"]
        W_row = bundle["W_row"]
        b_row = bundle["b_row"]
        q10 = bundle["q10"]
        q90 = bundle["q90"]
        classes13 = bundle["classes13"]
        classes13_ref = classes13
        y = bundle["probs"]["y_true_idx"].to_numpy(dtype=int)
        comp = bundle["probs"]["compound"].to_numpy()
        probs_intact, pred_intact13 = predict_from(bundle, z, classes13)
        dmso_idx_h4_init = classes13.index(DMSO)
        if True:
            p_tmp = probs_intact.copy(); p_tmp[:, dmso_idx_h4_init] = -np.inf
            pred_intact = np.argmax(p_tmp, axis=1)
        else:
            pred_intact = pred_intact13
        # precompute high/low effects for all concepts and classes: shape (nc, nwells, nclasses)
        n, nc = z.shape
        nk = len(classes13)
        eff = np.empty((nc, n, nk))
        for j in range(nc):
            zh = z.copy(); zh[:, j] = q90[:, j]
            zl = z.copy(); zl[:, j] = q10[:, j]
            ph = softmax(logits_from(zh, W_row, b_row), axis=1)
            pl = softmax(logits_from(zl, W_row, b_row), axis=1)
            eff[j] = ph - pl
        per_link = []
        E_links = np.empty((len(dir_links), n))
        for li, l in dir_links.iterrows():
            j = CONCEPTS.index(l["concept"])
            k = classes13.index(l["moa"])
            sign = 1.0 if l["direction"] == "up" else -1.0
            d = sign * eff[j, :, k]
            E_links[li] = d
            per_link.append({"concept": l["concept"], "moa": l["moa"], "direction": l["direction"],
                             "delta_p_target_high_minus_low": float(np.mean(eff[j, :, k])),
                             "oriented_delta_p": float(np.mean(d))})
        mean_oriented = float(E_links.mean())
        conc = float((E_links.mean(axis=1) > 0).mean())
        # compound bootstrap on mean oriented IE
        compounds = sorted(np.unique(comp))
        idx_by_comp = {c: np.where(comp == c)[0] for c in compounds}
        rng = np.random.default_rng(BOOT_SEED + 31)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            picks = rng.integers(0, len(compounds), size=len(compounds))
            idx = np.concatenate([idx_by_comp[compounds[p]] for p in picks])
            boots[b] = E_links[:, idx].mean()
        # permutation null: random concept-class links matched count/signs
        signs = np.array([1.0 if l["direction"] == "up" else -1.0 for _, l in dir_links.iterrows()])
        Eall = eff.mean(axis=1)  # (nc, nk)
        rng_p = np.random.default_rng(BOOT_SEED + 37)
        perm = np.empty(n_perm)
        for p in range(n_perm):
            cs = rng_p.integers(0, nc, size=len(dir_links))
            ks = rng_p.integers(0, nk, size=len(dir_links))
            ss = signs[rng_p.integers(0, len(signs), size=len(dir_links))]
            perm[p] = np.mean(ss * Eall[cs, ks])
        results["clamping"][m] = {
            "n_links": len(dir_links),
            "mean_oriented_delta_p": mean_oriented,
            "sign_concordance": conc,
            "bootstrap_mean_ci_low": float(np.percentile(boots, 2.5)),
            "bootstrap_mean_ci_high": float(np.percentile(boots, 97.5)),
            "permutation_null_mean": float(perm.mean()),
            "p_perm_ge_observed": float((1 + np.sum(perm >= mean_oriented)) / (1 + n_perm)),
            "per_link": per_link,
        }
        # ---- donor swap ----
        # assign donor within same fold, different compound, different MoA
        cdf = bundle["probs"][["fold", "compound", "moa", "plate", "well"]].reset_index(drop=True)
        donor_idx = np.full(n, -1, dtype=int)
        for fold in sorted(cdf["fold"].unique()):
            idxs = np.where(cdf["fold"].to_numpy() == fold)[0]
            for pos, i in enumerate(idxs):
                ci = cdf.loc[i, "compound"]; mi = cdf.loc[i, "moa"]
                for off in range(1, len(idxs)):
                    j = idxs[(pos + off) % len(idxs)]
                    if cdf.loc[j, "compound"] != ci and cdf.loc[j, "moa"] != mi:
                        donor_idx[i] = j
                        break
        valid = donor_idx >= 0
        # top-1 attributed concept per well
        a = attribute_matrix(z, W_row, pred_intact)
        top1 = np.argmax(np.abs(a), axis=1)
        donor_moa_idx = np.array([classes13.index(cdf.loc[donor_idx[i], "moa"]) if valid[i] else 0 for i in range(n)])
        z_top = z.copy()
        for i in np.where(valid)[0]:
            c = top1[i]
            z_top[i, c] = z[donor_idx[i], c]
        probs_top, pred_top13 = predict_from(bundle, z_top, classes13)
        dmso_idx_h4 = classes13.index(DMSO)
        if True:
            p_tmp = probs_top.copy(); p_tmp[:, dmso_idx_h4] = -np.inf
            pred_top = np.argmax(p_tmp, axis=1)
        else:
            pred_top = pred_top13
        p0_donor = probs_intact[np.arange(n), donor_moa_idx]
        p1_donor = probs_top[np.arange(n), donor_moa_idx]
        delta_top = p1_donor - p0_donor
        switch_top = (pred_top == donor_moa_idx).astype(float)
        rng_s = np.random.default_rng(BOOT_SEED + 41)
        rand_delta = np.zeros(n)
        rand_switch = np.zeros(n)
        n_draws = 100
        for d_i in range(n_draws):
            cs = rng_s.integers(0, nc, size=n)
            z_r = z.copy()
            for i in np.where(valid)[0]:
                c = cs[i]
                z_r[i, c] = z[donor_idx[i], c]
            probs_r, pred_r13 = predict_from(bundle, z_r, classes13)
            if True:
                p_tmp = probs_r.copy(); p_tmp[:, dmso_idx_h4] = -np.inf
                pred_r = np.argmax(p_tmp, axis=1)
            else:
                pred_r = pred_r13
            rand_delta += probs_r[np.arange(n), donor_moa_idx] - p0_donor
            rand_switch += (pred_r == donor_moa_idx).astype(float)
        rand_delta /= n_draws
        rand_switch /= n_draws
        diff_delta = delta_top - rand_delta
        diff_switch = switch_top - rand_switch
        results["donor_swap"][m] = {
            "n_wells": int(n), "n_valid_donors": int(valid.sum()),
            "donor_class": "different compound and different MoA within same fold",
            "top1_delta_p_donor_mean": float(np.mean(delta_top[valid])),
            "random_delta_p_donor_mean": float(np.mean(rand_delta[valid])),
            "delta_difference_mean": float(np.mean(diff_delta[valid])),
            "top1_switch_to_donor": float(np.mean(switch_top[valid])),
            "random_switch_to_donor": float(np.mean(rand_switch[valid])),
            "switch_difference": float(np.mean(diff_switch[valid])),
        }
        # bootstrap CI for delta difference
        mean_diff = diff_delta[valid]
        comp_valid = comp[valid]
        comps_v = sorted(np.unique(comp_valid))
        idxv = {c: np.where(comp_valid == c)[0] for c in comps_v}
        rng_b = np.random.default_rng(BOOT_SEED + 43)
        bd = np.empty(2000)
        bs = np.empty(2000)
        for bi in range(2000):
            picks = rng_b.integers(0, len(comps_v), size=len(comps_v))
            idx = np.concatenate([idxv[comps_v[p]] for p in picks])
            bd[bi] = mean_diff[idx].mean()
            bs[bi] = diff_switch[valid][idx].mean()
        results["donor_swap"][m]["delta_difference_ci_low"] = float(np.percentile(bd, 2.5))
        results["donor_swap"][m]["delta_difference_ci_high"] = float(np.percentile(bd, 97.5))
        results["donor_swap"][m]["switch_difference_ci_low"] = float(np.percentile(bs, 2.5))
        results["donor_swap"][m]["switch_difference_ci_high"] = float(np.percentile(bs, 97.5))
        # donor swap using true concepts? for CO-TRUE z=z_true; else model only
    with open(out_dir / "h4_intervention.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="primary", choices=["primary", "random", "plate"])
    ap.add_argument("--skip-h12", action="store_true")
    ap.add_argument("--only", default="", help="comma list: h1,h2,h3,h4")
    ap.add_argument("--models", default="CO-TRUE,vCBM,mCBM", help="models for h2-h4")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (METRICS / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    links = load_links()
    parts = [p.strip() for p in args.only.split(",") if p.strip()] or ["h1", "h2", "h3", "h4"]
    if args.skip_h12:
        parts = [p for p in parts if p not in ("h1", "h2")]
    if "h1" in parts:
        h1, qdf = h1_metrics(args.mode, out_dir)
        print("H1 done:", json.dumps(h1.get("concept_prediction_error_mean", {}), indent=2))
        print("Gaps:")
        for k, v in h1["gaps"].items():
            print(" ", k, v["point"], {kk: (round(vv["ci_low"], 3), round(vv["ci_high"], 3)) for kk, vv in v["bootstrap"].items()}, v["pairwise_diff"])
    if "h2" in parts:
        h2, single = h2_metrics(args.mode, out_dir, models=models)
        print("H2 rows:", len(h2))
        for r in h2:
            if r["model"] == "vCBM":
                print(" ", r["model"], "k=", r["k"], "NecDrop top/rand=%.4f/%.4f diff CI (%.4f, %.4f); suff top/rand=%.3f/%.3f" % (
                    r["nec_drop_topk"], r["nec_drop_randomk_mean"], r["nec_drop_diff_ci_low"], r["nec_drop_diff_ci_high"],
                    r["macro_f1_suff_topk"], r["macro_f1_suff_randomk_mean"]))
    if "h3" in parts:
        h3 = h3_metrics(args.mode, out_dir, links, models=models)
        for k, v in h3.items():
            if isinstance(v, dict) and "concordance_oriented_auc_gt_0.5" in v:
                print("H3", k, "conc=", round(v["concordance_oriented_auc_gt_0.5"], 3),
                      "mean_oriented=", round(v["mean_oriented_auc"], 3),
                      "boot_ci=", (round(v["bootstrap_mean_oriented"]["ci_low"], 3), round(v["bootstrap_mean_oriented"]["ci_high"], 3)),
                      "perm p=", round(v["permutation_null_mean_oriented"]["p_perm_ge_observed"], 4))
    if "h4" in parts:
        h4 = h4_metrics(args.mode, out_dir, links, models=models)
        for m, v in h4["clamping"].items():
            print("H4 clamp", m, "mean_or=", round(v["mean_oriented_delta_p"], 5), "conc=", round(v["sign_concordance"], 3), "perm p=", round(v["p_perm_ge_observed"], 4))
        for m, v in h4["donor_swap"].items():
            print("H4 swap", m, "dP top/rand=", round(v["top1_delta_p_donor_mean"], 5), round(v["random_delta_p_donor_mean"], 5),
                  "switch top/rand=", round(v["top1_switch_to_donor"], 3), round(v["random_switch_to_donor"], 3))


if __name__ == "__main__":
    main()
