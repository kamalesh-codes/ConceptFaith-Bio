"""H1 concept-leakage audits.

Two analyses are provided:

``delta_leak_by_seed``
    Per-seed ``Delta_leak = macro-F1(vCBM on predicted concepts) - macro-F1(head
    on true concepts)`` computed from existing OOF probability files, with
    paired compound-cluster bootstrap intervals.

``run_residual_probe``
    Re-runs the residual probe with early-stopped, multi-seed inner encoders
    (instead of fixed 100-epoch seed-0 inner encoders). Inner encoders
    early-stop on a compound-disjoint subset of the inner-training compounds so
    the residual wells are never used for early stopping; residuals are
    averaged across seeds before fitting the probe. Results and intermediate
    residuals are cached so interrupted runs resume.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from ..config import Paths, as_dict
from ..constants import CLASSES12, DMSO
from ..data.profiles import ProfileTable
from ..data.splits import Fold, inner_seed, make_inner_compound_folds
from ..dist import DistInfo, resolve_device
from ..models.profile import CBMEncoder, IBConceptBottleneck
from ..training.checkpoint import atomic_write_json, load_torch
from ..training.loop import TrainSettings, train_net
from ..training.lr import class_weights

C_GRID = [0.01, 0.1, 1.0, 10.0]


# --------------------------------------------------------------------------- #
# Part 1: per-seed Delta_leak
# --------------------------------------------------------------------------- #
def _treated_confusion(df: pd.DataFrame, classes: list[str], dmso_index: int | None):
    probs = df[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
    p = probs.copy()
    if dmso_index is not None:
        p[:, dmso_index] = -np.inf
    pred = np.argmax(p, axis=1)
    y = df["y_true_idx"].to_numpy(dtype=int)
    comps = df["compound"].astype(str).to_numpy()
    uc = np.array(sorted(set(comps)))
    n_cls = len(classes)
    mats = np.zeros((len(uc), n_cls, n_cls), dtype=np.float64)
    idx = {c: i for i, c in enumerate(uc)}
    for ci_, c in enumerate(comps):
        mats[idx[c], y[ci_], pred[ci_]] += 1
    return uc, mats


def _macro_f1_from_cm(cm: np.ndarray, eval_labels: list[int]) -> np.ndarray:
    """Vectorised macro-F1 over the last two axes of a stack of confusion matrices."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(axis=-2) - tp
    fn = cm.sum(axis=-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1[..., eval_labels].mean(axis=-1)


def _paired_delta_boot(df_a: pd.DataFrame, df_b: pd.DataFrame, classes: list[str],
                       dmso_index: int | None, n_boot: int, seed: int):
    eval_labels = [i for i, c in enumerate(classes) if c != DMSO]
    k_a = df_a["plate"].astype(str) + "|" + df_a["well"].astype(str)
    k_b = df_b["plate"].astype(str) + "|" + df_b["well"].astype(str)
    assert list(k_a) == list(k_b), "models must be aligned by well"
    uc, ma = _treated_confusion(df_a, classes, dmso_index)
    _, mb = _treated_confusion(df_b, classes, dmso_index)
    # Point estimates must use the same statistic as the bootstrap: macro-F1 over the
    # *pooled* confusion matrix. (Averaging per-compound macro-F1 uses a ~1/12 scale
    # because each compound covers a single MoA class; recorded 2026-12-24.)
    point_a = float(_macro_f1_from_cm(ma.sum(axis=0), eval_labels))
    point_b = float(_macro_f1_from_cm(mb.sum(axis=0), eval_labels))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uc), size=(n_boot, len(uc)))
    cm_a = ma[picks].sum(axis=1)
    cm_b = mb[picks].sum(axis=1)
    diff = _macro_f1_from_cm(cm_a, eval_labels) - _macro_f1_from_cm(cm_b, eval_labels)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "model_a_macro_f1": point_a,
        "model_b_macro_f1": point_b,
        "delta": point_a - point_b,
        "delta_ci_low": float(lo),
        "delta_ci_high": float(hi),
        "p_two_sided_boot": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
    }


def delta_leak_by_seed(run_dir: str | Path, classes: list[str], dmso_index: int | None,
                      n_boot: int = 10000, boot_seed: int = 20261221) -> dict:
    run_dir = Path(run_dir)
    frames: dict[str, pd.DataFrame] = {}
    for name in ("BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM", "IB-CBM", "PG-CBM"):
        p = run_dir / f"{name}_oof_probs.csv"
        if p.exists():
            d = pd.read_csv(p)
            d = d[d["moa"] != DMSO].reset_index(drop=True)
            frames[name] = d
    if "CO-TRUE" not in frames:
        raise FileNotFoundError(f"CO-TRUE_oof_probs.csv missing in {run_dir}")

    out: dict[str, Any] = {"run_dir": str(run_dir), "classes": classes, "per_seed": {}, "summary": {}}
    rows = []
    co_true = frames["CO-TRUE"]
    co_seed0 = co_true[co_true["seed"] == 0].reset_index(drop=True)
    anchors = [("vCBM", "Delta_leak_vCBM_vs_CO-TRUE"), ("mCBM", "Delta_leak_mCBM_vs_CO-TRUE"),
               ("IB-CBM", "Delta_leak_IB-CBM_vs_CO-TRUE"), ("PG-CBM", "Delta_leak_PG-CBM_vs_CO-TRUE")]
    for model, label in anchors:
        if model not in frames:
            continue
        df = frames[model]
        seeds = sorted(int(s) for s in df["seed"].unique())
        out["per_seed"][model] = {}
        per_seed_deltas = []
        for s in seeds:
            sub = df[df["seed"] == s].reset_index(drop=True)
            # CO-TRUE may only have seed 0; align on well keys
            ref = co_true[co_true["seed"] == s].reset_index(drop=True)
            if len(ref) == 0:
                ref = co_seed0
            key_sub = sub["plate"].astype(str) + "|" + sub["well"].astype(str)
            key_ref = ref["plate"].astype(str) + "|" + ref["well"].astype(str)
            ref = ref.set_index(key_ref).loc[key_sub.to_numpy()].reset_index(drop=True)
            res = _paired_delta_boot(sub, ref, classes, dmso_index, n_boot, boot_seed + 101 * s + 7)
            out["per_seed"][model][f"seed_{s}"] = res
            per_seed_deltas.append(res["delta"])
            rows.append({"model": model, "label": label, "seed": s, **res})
        out["summary"][model] = {
            "label": label,
            "mean_delta": float(np.mean(per_seed_deltas)),
            "sd_delta": float(np.std(per_seed_deltas, ddof=1)) if len(per_seed_deltas) > 1 else 0.0,
            "n_seeds": len(per_seed_deltas),
            "min_delta": float(np.min(per_seed_deltas)),
            "max_delta": float(np.max(per_seed_deltas)),
        }

    for model in ("BB-LR", "BB-MLP"):
        if model not in frames:
            continue
        sub = frames[model]
        sub = sub[sub["seed"] == sub["seed"].min()].reset_index(drop=True)
        key_sub = sub["plate"].astype(str) + "|" + sub["well"].astype(str)
        key_ref = co_seed0["plate"].astype(str) + "|" + co_seed0["well"].astype(str)
        ref = co_seed0.set_index(key_ref).loc[key_sub.to_numpy()].reset_index(drop=True)
        res = _paired_delta_boot(sub, ref, classes, dmso_index, n_boot, boot_seed + 31)
        out["summary"][f"G_suff_{model}_vs_CO-TRUE"] = {"model_a": model, "model_b": "CO-TRUE", **res}
        rows.append({"model": model, "label": f"G_suff_{model}_vs_CO-TRUE", "seed": int(sub["seed"].iloc[0]), **res})

    pd.DataFrame(rows).to_csv(run_dir / "h1_delta_leak_by_seed.csv", index=False)
    atomic_write_json(out, run_dir / "h1_delta_leak_by_seed.json")
    return out


# --------------------------------------------------------------------------- #
# Part 2: residual probe with early-stopped multi-seed inner encoders
# --------------------------------------------------------------------------- #
def _model_kind(model_name: str) -> str:
    return {"vCBM": "vcbm", "mCBM": "mcbm", "IB-CBM": "ibcbm", "PG-CBM": "pgcbm"}[model_name]


def _pgcbm_loss_cfg(acfg: dict) -> dict:
    """PG-CBM loss weights used when training its inner residual-probe encoders.

    Defaults match ``configs/model/pgcbm.yaml``; override under ``audit.h1.pgcbm`` when
    auditing an ablation variant (recorded in the probe output's ``config`` block).
    """
    pg = dict(acfg.get("pgcbm") or {})
    return {
        "lambda_ld": float(pg.get("lambda_ld", 1.0)),
        "lambda_supcon": float(pg.get("lambda_supcon", 1.0)),
        "supcon_temp": float(pg.get("supcon_temp", 0.1)),
        "ld_surrogate": str(pg.get("ld_surrogate", "class_mean")),
        "shuffle_supcon_labels": bool(pg.get("shuffle_supcon_labels", False)),
    }


def _train_inner_encoder(model_name: str, X_fit: np.ndarray, y_fit: np.ndarray, C_fit: np.ndarray,
                         X_es: np.ndarray, y_es: np.ndarray, C_es: np.ndarray,
                         n_classes: int, n_concepts: int, cfg: dict, seed: int,
                         device: torch.device, compound_fit: np.ndarray | None = None) -> tuple[Any, Any, dict]:
    hidden = int(cfg.get("hidden", 128))
    kind = _model_kind(model_name)
    mode = {"vcbm": "vcbm", "mcbm": "encoder", "ibcbm": "ibcbm", "pgcbm": "pgcbm"}[kind]
    metric = "mse" if mode == "encoder" else "macro_f1"
    cw = None if mode == "encoder" else class_weights(y_fit, n_classes)
    pg = _pgcbm_loss_cfg(cfg) if kind == "pgcbm" else {}
    settings = TrainSettings(
        mode=mode,
        max_epochs=int(cfg.get("max_epochs", 200)),
        patience=int(cfg.get("patience", 25)),
        batch_size=int(cfg.get("batch_size", 64)),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        beta=float(cfg.get("ibcbm_beta", 1e-2)),
        class_weight=cw,
        metric=metric,
        amp=bool(cfg.get("amp", True)),
        dmso_index=len(CLASSES12),
        eval_labels=list(range(len(CLASSES12))),
        lambda_ld=float(pg.get("lambda_ld", 0.0)),
        lambda_supcon=float(pg.get("lambda_supcon", 0.0)),
        supcon_temp=float(pg.get("supcon_temp", 0.1)),
        ld_surrogate=str(pg.get("ld_surrogate", "class_mean")),
        shuffle_supcon_labels=bool(pg.get("shuffle_supcon_labels", False)),
    )
    if kind == "ibcbm":
        model = IBConceptBottleneck(X_fit.shape[1], n_concepts, n_classes, hidden=hidden)
    else:
        model = CBMEncoder(X_fit.shape[1], n_concepts, n_classes, hidden=hidden)
    res = train_net(
        model, X_fit, y_fit, C_fit, X_es, y_es, C_es, settings, seed, device, DistInfo(),
        compound_train=(compound_fit if kind == "pgcbm" else None),
    )
    return model, res, {"best_epoch": int(res.best_epoch), "best_metric": float(res.best_metric)}


def _inner_holdout_mask(inner: np.ndarray, train_mask: np.ndarray, df: pd.DataFrame, fold_id: int,
                        k: int, fraction: float) -> np.ndarray:
    """Compound-disjoint early-stopping wells inside the inner-training set."""
    inner_train = train_mask & (inner != k) & (inner >= 0) & (~df["is_dmso"].astype(bool).to_numpy())
    idx = np.where(inner_train)[0]
    mask = np.zeros(len(df), dtype=bool)
    if len(idx) == 0 or fraction <= 0:
        return mask
    comps = df.iloc[idx]["compound"].astype(str).to_numpy()
    uc = np.array(sorted(set(comps)))
    if len(uc) < 4:
        return mask
    rng = np.random.default_rng(20261221 + 100 * fold_id + 31 * k + 5)
    n_es = max(1, int(round(len(uc) * fraction)))
    chosen = set(rng.choice(uc, size=n_es, replace=False).tolist())
    keep = np.array([c in chosen for c in comps])
    mask[idx[keep]] = True
    return mask


def _probe_fit(X: np.ndarray, y: np.ndarray):
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=0)
    clf.fit(X, y)
    return clf


def _probe_proba(clf, X: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(X), n_classes), dtype=float)
    p = clf.predict_proba(X)
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = p[:, j]
    return out


def _probe_metrics(y: np.ndarray, proba: np.ndarray, n_classes: int) -> tuple[float, float]:
    pred = np.argmax(proba, axis=1)
    mf1 = float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    except ValueError:
        auc = float("nan")
    return mf1, auc


def _load_oof_concepts(run_dir: Path, model_name: str, seed: int) -> pd.DataFrame | None:
    p = run_dir / f"{model_name}_oof_concepts.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    sub = df[df["seed"] == seed]
    return sub if len(sub) else None


def _test_residuals(table: ProfileTable, run_dir: Path, model_name: str, fold_id: int, seeds: list[int],
                    fold: Fold) -> tuple[np.ndarray, np.ndarray]:
    """Average test residuals over seeds present in OOF concepts and checkpoints."""
    concepts = table.concept_cols
    test_idx = np.where(fold.test_mask)[0]
    per_seed = []
    for s in seeds:
        oof = _load_oof_concepts(run_dir, model_name, s)
        ckpt = run_dir / "checkpoints" / model_name / f"fold{fold_id}_seed{s}.pt"
        if oof is None or not ckpt.exists():
            continue
        payload = load_torch(ckpt, map_location="cpu")
        if "pp_c" not in payload:
            continue
        pp_c = payload["pp_c"]
        mu = np.asarray(pp_c["mu"], dtype=float)
        sd = np.asarray(pp_c["sd"], dtype=float)
        sd = np.where(sd == 0, 1.0, sd)
        oof = oof.copy()
        oof["_key"] = oof["plate"].astype(str) + "|" + oof["well"].astype(str)
        lookup = oof.set_index("_key")
        resid = []
        for gi in test_idx:
            key = f"{table.df.iloc[gi]['plate']}|{table.df.iloc[gi]['well']}"
            if key not in lookup.index:
                raise KeyError(f"{model_name} OOF missing {key} (seed {s})")
            row = lookup.loc[key]
            c_hat = np.array([float(row[f"c_hat_{c}"]) for c in concepts])
            z_hat = (c_hat - mu) / sd
            z_true = np.array([float(row[f"z_true_{c}"]) for c in concepts])
            resid.append(z_hat - z_true)
        per_seed.append(np.stack(resid, axis=0))
    if not per_seed:
        raise FileNotFoundError(
            f"no OOF concepts + checkpoints with pp_c found for {model_name} in {run_dir}; run training first"
        )
    return test_idx, np.mean(per_seed, axis=0)


def run_residual_probe(cfg: Any, paths: Paths, table: ProfileTable, folds: list[Fold],
                       dist_info: DistInfo | None = None) -> dict:
    """Early-stopped multi-seed residual probe with resumable caching."""
    raw = as_dict(cfg)
    acfg = dict(raw.get("audit", {}).get("h1", {}))
    models = list(acfg.get("models", ["vCBM", "mCBM"]))
    inner_folds = int(acfg.get("inner_folds", 3))
    seeds = [int(s) for s in acfg.get("seeds", [0, 1, 2])]
    es_fraction = float(acfg.get("early_stop_holdout_fraction", 0.25))
    n_perm = int(acfg.get("n_perm", 1000))
    n_classes = len(CLASSES12)
    run_dir = paths.run_dir
    audit_dir = run_dir
    device = resolve_device(raw.get("train", {}).get("device", "auto"))
    df = table.df
    X = table.features()
    C = table.concepts()
    y = table.y

    results: dict[str, Any] = {"config": {**acfg, "models": models, "inner_folds": inner_folds, "seeds": seeds,
                                          "n_perm": n_perm, "pgcbm_loss": _pgcbm_loss_cfg(acfg)},
                               "models": {}}
    for model_name in models:
        # Use only seeds for which outer OOF concepts and checkpoints exist.
        seeds_avail = []
        for s in seeds:
            ck = list((run_dir / "checkpoints" / model_name).glob(f"fold*_seed{s}.pt"))
            oof_ok = False
            p_oof = run_dir / f"{model_name}_oof_concepts.csv"
            if p_oof.exists():
                _df_oof = pd.read_csv(p_oof, usecols=["seed"])
                oof_ok = bool((_df_oof["seed"] == s).any())
            if ck and oof_ok:
                seeds_avail.append(s)
        if not seeds_avail:
            raise FileNotFoundError(
                f"no outer OOF concepts + checkpoints found for {model_name} (seeds {seeds}) in {run_dir}"
            )
        model_seeds = seeds_avail
        results["config"][f"seeds_{model_name}"] = model_seeds
        mdir = audit_dir / "residual_probe" / model_name
        res_dir = mdir / "inner_residuals"
        res_dir.mkdir(parents=True, exist_ok=True)
        fold_pool = []
        for fold in folds:
            fold_id = fold.fold_id
            train_mask = np.asarray(fold.train_mask, dtype=bool)
            inner = make_inner_compound_folds(df, train_mask, n_folds=inner_folds, seed=inner_seed(fold_id))
            pooled_path = mdir / f"fold{fold_id}_pooled.npz"
            if pooled_path.exists():
                d = np.load(pooled_path)
                fold_pool.append({k: d[k] for k in d.files})
                continue

            accum: dict[int, list[np.ndarray]] = {}
            val_global_ref: np.ndarray | None = None
            es_meta = []
            for k in range(inner_folds):
                val_mask = inner == k
                val_global = np.where(val_mask)[0]
                if len(val_global) == 0:
                    continue
                es_mask = _inner_holdout_mask(inner, train_mask, df, fold_id, k, es_fraction)
                fit_mask = train_mask & (inner != k) & (~es_mask)
                if es_mask.sum() == 0:
                    # fallback: early-stop on the residual fold itself (recorded as limitation)
                    es_mask = val_mask
                    fit_mask = train_mask & (inner != k)
                per_seed_resid = []
                for s in model_seeds:
                    cache = res_dir / f"fold{fold_id}_inner{k}_seed{s}.npz"
                    if cache.exists():
                        d = np.load(cache)
                        vg, resid = d["val_global"], d["resid"]
                    else:
                        from ..data.preprocess import fit_standardizer

                        pp_x = fit_standardizer(X[fit_mask])
                        pp_c = fit_standardizer(C[fit_mask])
                        model, _res, info = _train_inner_encoder(
                            model_name,
                            pp_x.transform(X[fit_mask]), y[fit_mask], pp_c.transform(C[fit_mask]),
                            pp_x.transform(X[es_mask]), y[es_mask], pp_c.transform(C[es_mask]),
                            table.n_classes, table.n_concepts, acfg, s, device,
                            compound_fit=df.iloc[fit_mask]["compound"].astype(str).to_numpy(),
                        )
                        model.eval()
                        with torch.no_grad():
                            c_hat = model.concepts(torch.as_tensor(pp_x.transform(X[val_global]), dtype=torch.float32, device=device))
                        c_hat = c_hat.cpu().numpy()
                        z_true = pp_c.transform(C[val_global])
                        resid = c_hat - z_true
                        vg = val_global
                        np.savez(cache, val_global=vg, resid=resid, best_epoch=info["best_epoch"],
                                 best_metric=info["best_metric"], es_n=int(es_mask.sum()), fit_n=int(fit_mask.sum()))
                    per_seed_resid.append(resid)
                    if val_global_ref is None:
                        val_global_ref = vg
                accum[k] = per_seed_resid
                es_meta.append({"inner_fold": k, "n_fit": int(fit_mask.sum()), "n_es": int(es_mask.sum()),
                                "n_val_residual": int(len(val_global))})

            # concatenate all inner-validation residuals -> every outer-train treated well once
            vg_all, resid_all = [], []
            for k, lst in accum.items():
                vg_all.append(np.load(res_dir / f"fold{fold_id}_inner{k}_seed{model_seeds[0]}.npz")["val_global"])
                resid_all.append(np.mean(lst, axis=0))
            train_global = np.concatenate(vg_all)
            train_resid = np.concatenate(resid_all, axis=0)
            order = np.argsort(train_global)
            train_global = train_global[order]
            train_resid = train_resid[order]
            train_y = y[train_global]
            train_compound = df.iloc[train_global]["compound"].astype(str).to_numpy()

            test_global, test_resid = _test_residuals(table, run_dir, model_name, fold_id, model_seeds, fold)
            test_y = y[test_global]
            test_compound = df.iloc[test_global]["compound"].astype(str).to_numpy()
            np.savez(pooled_path, train_global=train_global, train_resid=train_resid, train_y=train_y,
                     test_global=test_global, test_resid=test_resid, test_y=test_y)
            atomic_write_json({"fold": fold_id, "inner_folds": es_meta, "seeds": model_seeds}, mdir / f"fold{fold_id}_meta.json")
            fold_pool.append({"train_global": train_global, "train_resid": train_resid, "train_y": train_y,
                              "test_global": test_global, "test_resid": test_resid, "test_y": test_y})

        # Fit probe per outer fold and pool out-of-fold predictions
        proba_parts, y_parts, comp_parts, fold_parts = [], [], [], []
        test_globals = []
        for fold, d in zip(folds, fold_pool):
            clf = _probe_fit(d["train_resid"], d["train_y"])
            p = _probe_proba(clf, d["test_resid"], n_classes)
            proba_parts.append(p)
            y_parts.append(d["test_y"])
            comp_parts.append(df.iloc[d["test_global"]]["compound"].astype(str).to_numpy())
            fold_parts.append(np.full(len(d["test_y"]), fold.fold_id))
            test_globals.append(d["test_global"])
        oof_proba = np.vstack(proba_parts)
        y_true = np.concatenate(y_parts)
        comp = np.concatenate(comp_parts)
        fold_ids = np.concatenate(fold_parts)
        test_global = np.concatenate(test_globals)
        mf1, auc = _probe_metrics(y_true, oof_proba, n_classes)
        print(f"[residual probe] {model_name}: observed macro-F1={mf1:.4f}, macro-AUROC={auc:.4f}", flush=True)

        # Permutation null with resume
        null_path = mdir / "null_progress.npz"
        if null_path.exists():
            nd = np.load(null_path)
            null_mf1 = list(nd["null_mf1"])
            null_auc = list(nd["null_auc"])
            start_perm = int(nd["done"])
        else:
            null_mf1, null_auc, start_perm = [], [], 0
        slices = []
        pos = 0
        for d in fold_pool:
            n = len(d["test_y"])
            slices.append((pos, pos + n))
            pos += n
        rng_seed = 20261221 + 77
        for p_idx in range(start_perm, n_perm):
            rng = np.random.default_rng(rng_seed + p_idx)
            perm_probas = []
            for d in fold_pool:
                y_perm = d["train_y"][rng.permutation(len(d["train_y"]))]
                clf = _probe_fit(d["train_resid"], y_perm)
                perm_probas.append(_probe_proba(clf, d["test_resid"], n_classes))
            pp = np.vstack(perm_probas)
            mf1_p, auc_p = _probe_metrics(y_true, pp, n_classes)
            null_mf1.append(mf1_p)
            null_auc.append(auc_p)
            if (p_idx + 1) % 100 == 0 or p_idx + 1 == n_perm:
                np.savez(null_path, null_mf1=np.asarray(null_mf1), null_auc=np.asarray(null_auc), done=p_idx + 1)
                print(f"  [residual probe] {model_name} perm {p_idx + 1}/{n_perm}", flush=True)
        null_mf1_a = np.asarray(null_mf1)
        null_auc_a = np.asarray(null_auc)
        result = {
            "observed_macro_f1": float(mf1),
            "observed_macro_auroc": float(auc),
            "null_macro_f1_mean": float(np.nanmean(null_mf1_a)) if len(null_mf1_a) else float("nan"),
            "null_macro_f1_sd": float(np.nanstd(null_mf1_a)) if len(null_mf1_a) else float("nan"),
            "null_macro_auroc_mean": float(np.nanmean(null_auc_a)) if len(null_auc_a) else float("nan"),
            "null_macro_auroc_sd": float(np.nanstd(null_auc_a)) if len(null_auc_a) else float("nan"),
            "p_perm_macro_f1": float((1 + np.sum(null_mf1_a >= mf1)) / (1 + len(null_mf1_a))),
            "p_perm_macro_auroc": float((1 + np.sum(null_auc_a >= auc)) / (1 + len(null_auc_a))),
            "n_wells": int(len(y_true)),
            "n_train_residual_wells": int(sum(len(d["train_y"]) for d in fold_pool)),
            "n_perm": int(len(null_mf1_a)),
            "early_stop": "compound-disjoint holdout inside inner-train" if es_fraction > 0 else "inner-val (fallback)",
            "seeds": model_seeds,
        }
        results["models"][model_name] = result
        np.save(mdir / f"h1_residual_probe_{model_name}_proba.npy", oof_proba)
        # residual table for downstream inspection (aligned to pooled test wells)
        test_resid_all = np.vstack([d["test_resid"] for d in fold_pool])
        rdf = pd.DataFrame(test_resid_all, columns=[f"resid_{c}" for c in table.concept_cols])
        rdf["moa"] = [table.classes[int(v)] for v in y_true]
        rdf["compound"] = comp
        rdf["fold"] = fold_ids
        rdf.to_csv(mdir / f"h1_residual_probe_{model_name}_residuals.csv", index=False)
        atomic_write_json(results, audit_dir / "h1_residual_probe.json")
    return results
