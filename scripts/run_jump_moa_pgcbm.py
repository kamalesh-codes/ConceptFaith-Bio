#!/usr/bin/env python3
"""JUMP-MOA perturbation-grounded audit of vCBM vs PG-CBM (protocol v2.2 §12).

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 BEFORE any fit.
Trains vCBM and PG-CBM (lambda_ld = 1.0, lambda_supcon = 0.1, tau = 0.1) on the
JUMP-MOA non-dose replication task (43 two-compound MoA classes + DMSO, 86
compounds, 344 treated wells, 24 DMSO wells) across pre-registered arms
(primary LOCO, descriptive random well split, and four secondary instruments),
then computes the residual-probe leakage metric Lambda with a shared label
permutation null and compound-cluster bootstrap, paired DeltaLambda and paired
Delta macro-F1 contrasts, and the replication decision.

Outputs (default ``<root>/experiments/metrics/jump_moa``):
* ``fits_<arm>.csv`` — per-fit metadata;
* ``oof_<arm>.csv`` — per-treated-test-well OOF residuals (z_hat - z_true);
* ``metrics_<arm>.json`` — full per-arm metrics;
* ``jump_moa_summary.json`` — compact cross-arm summary keyed by arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_utils import (  # noqa: E402
    ROOT,
    apply_preprocess,
    class_weights,
    fit_preprocess,
    make_inner_compound_folds,
    save_json,
)
from jump_moa_data import (  # noqa: E402
    CONDITIONS,
    DMSO,
    EXTRA_FEATURE,
    build_condition,
    concept_matrix,
    load_concept_spec,
    loco_folds,
    make_inner_well_folds,
    probe_folds,
    random_split_folds,
    select_task_frame,
)
from conceptfaith.audit import leakage as L  # noqa: E402
from conceptfaith.models.profile import CBMEncoder  # noqa: E402
from conceptfaith.training.loop import (  # noqa: E402
    TrainSettings,
    predict_probs,
    train_fixed,
    train_net,
)
from jump_moa_monitor import JumpMonitor  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

# --------------------------------------------------------------------------- #
# Pre-registered constants (protocol v2.2 §12 — do not change)
# --------------------------------------------------------------------------- #
MODEL_SPECS = {
    "vCBM": {"mode": "vcbm", "lambda_ld": 0.0, "lambda_supcon": 0.0},
    "PG-CBM": {"mode": "pgcbm", "lambda_ld": 1.0, "lambda_supcon": 0.1},
}
ARMS = {  # arm -> (condition, split, seeds)
    "primary": ("primary", "loco", [0, 1, 2, 3, 4]),
    "random": ("primary", "random", [0, 1, 2, 3, 4]),
    "sec_nikon": ("sec_nikon", "loco", [0, 1]),
    "sec_pe": ("sec_pe", "loco", [0, 1]),
    "sec_moldev": ("sec_moldev", "loco", [0, 1]),
    "sec_us": ("sec_us", "loco", [0, 1]),
}
MAX_EPOCHS = 200
PATIENCE = 25
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 128
NUM_THREADS = 4
SUPCON_TEMP = 0.1
INNER_SEED_BASE = 20261221
PERM_SEED = 20261221
BOOT_SEED = 20261225
N_PERM = 1000
N_BOOT = 2000
NI_MARGIN = -0.03
DEFAULT_OUT = ROOT / "experiments/metrics/jump_moa"

DECISION_RULE = (
    "replication supported iff paired DeltaLambda < 0 with 95% CI upper bound < 0 "
    "AND PG-CBM p_perm >= 0.05"
)


# --------------------------------------------------------------------------- #
# Model / training settings
# --------------------------------------------------------------------------- #
def make_settings(spec: dict, cw: np.ndarray, dmso_index: int, n_classes: int,
                  max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
                  num_threads: int = NUM_THREADS) -> TrainSettings:
    eval_labels = [i for i in range(n_classes) if i != dmso_index]
    return TrainSettings(
        mode=spec["mode"],
        max_epochs=int(max_epochs),
        patience=int(patience),
        batch_size=BATCH,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        beta=0.0,
        concept_weight=1.0,
        class_weight=cw,
        metric="ce",
        amp=True,
        grad_clip=5.0,
        dmso_index=dmso_index,
        eval_labels=eval_labels,
        deterministic=True,
        num_threads=int(num_threads),
        lambda_ld=float(spec.get("lambda_ld", 0.0)),
        lambda_supcon=float(spec.get("lambda_supcon", 0.0)),
        supcon_temp=SUPCON_TEMP,
        ld_surrogate="class_mean",
        shuffle_supcon_labels=False,
    )


def fold_array(cond: dict, split: str) -> np.ndarray:
    if split == "loco":
        return cond["fold"].copy()
    if split == "random":
        return random_split_folds(cond["n_wells"], n_folds=2, seed=20261221)
    raise ValueError(f"unknown split: {split!r}")


def _normalize_loco_folds(cond: dict) -> dict:
    """Map non-negative LOCO fold ids to dense sorted 0..K-1 when needed."""
    fold = np.asarray(cond["fold"], dtype=int).copy()
    vals = sorted(int(v) for v in np.unique(fold[fold >= 0]))
    if vals and vals != list(range(len(vals))):
        mapping = {old: new for new, old in enumerate(vals)}
        new_fold = np.where(fold >= 0, [mapping.get(int(v), -1) for v in fold], -1).astype(int)
        cond["fold"] = new_fold
        if "table" in cond and "fold" in cond["table"].columns:
            cond["table"] = cond["table"].copy()
            cond["table"]["fold"] = new_fold
    return cond


def _load_condition(name: str, data_dir=None, spec=None) -> dict:
    """Load a condition, working around ``jump_moa_data.build_condition``'s strict
    feature-select/normalized well-set check when feature-select retains the
    screened-out wells (all 384 wells vs 368 task wells). Falls back to the same
    construction restricted to the task wells; identical outputs otherwise.
    """
    try:
        cond = build_condition(name, data_dir, spec=spec)
        return _normalize_loco_folds(cond)
    except ValueError as exc:
        if "feature_select and normalized well sets differ" not in str(exc):
            raise
    from pathlib import Path
    data_root = Path(data_dir) if data_dir is not None else ROOT / "sources/downloads/data/jump_moa"
    if name not in CONDITIONS:
        raise ValueError(f"unknown condition: {name}")
    spec = spec if spec is not None else load_concept_spec()
    c = CONDITIONS[name]
    norm = pd.read_csv(data_root / c["normalized"])
    fs = pd.read_csv(data_root / c["feature_select"])
    sub, classes = select_task_frame(norm)
    is_dmso = sub["Metadata_moa"].isna().to_numpy()
    n_treated_classes = len(classes)
    concepts, concept_names = concept_matrix(sub, spec)
    fs = fs.set_index("Metadata_Well")
    missing = set(sub["Metadata_Well"]) - set(fs.index)
    if missing:
        raise ValueError(f"feature_select missing task wells: {sorted(missing)[:5]}")
    fs = fs.loc[sub["Metadata_Well"].tolist()]
    feat_cols = [col for col in fs.columns
                 if (not col.startswith("Metadata_")) or col == EXTRA_FEATURE]
    keep_cols = [col for col in feat_cols
                 if fs[col].notna().all() and fs[col].nunique() > 1]
    dropped = [col for col in feat_cols if col not in set(keep_cols)]
    X = fs[keep_cols].to_numpy(dtype=np.float64)
    table = pd.DataFrame({
        "well": sub["Metadata_Well"].astype(str),
        "plate": sub["Metadata_Plate"].astype(str),
        "compound": np.where(is_dmso, DMSO, sub["Metadata_broad_sample"].astype(str)),
        "is_dmso": is_dmso,
    })
    table["compound_n"] = table["compound"]
    table["moa"] = np.where(is_dmso, DMSO, sub["Metadata_moa"].astype(str))
    table["label"] = table["moa"]
    classes_all = list(classes) + [DMSO]
    idx = {c_: i for i, c_ in enumerate(classes_all)}
    table["y_true_idx"] = [idx[v] for v in table["label"]]
    y = table["y_true_idx"].to_numpy(dtype=np.int64)
    dmso_index = n_treated_classes
    fold = loco_folds(table)
    table["fold"] = fold
    table["probe_fold"] = probe_folds(table)
    return _normalize_loco_folds({
        "name": name,
        "label": c["label"],
        "table": table,
        "X": X,
        "feature_cols": keep_cols,
        "dropped_feature_cols": dropped,
        "C": concepts,
        "concepts": concept_names,
        "y": y,
        "classes": classes_all,
        "n_treated_classes": n_treated_classes,
        "dmso_index": dmso_index,
        "n_classes": len(classes_all),
        "fold": fold,
        "probe_fold": table["probe_fold"].to_numpy(dtype=int),
        "n_compounds": int(table.loc[~is_dmso, "compound"].nunique()),
        "n_wells": int(len(table)),
        "n_treated_wells": int((~is_dmso).sum()),
        "n_dmso_wells": int(is_dmso.sum()),
    })


def macro_f1_from_pred(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y)
    pred = np.asarray(pred)
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


# --------------------------------------------------------------------------- #
# One (model, fold, seed) fit
# --------------------------------------------------------------------------- #
def fit_one(cond: dict, model_name: str, seed: int, fold_id: int, folds: np.ndarray,
            inner_mode: str, device: torch.device, max_epochs: int = MAX_EPOCHS,
            patience: int = PATIENCE, num_threads: int = NUM_THREADS,
            progress: bool = False) -> dict:
    """Fit one (model, fold, seed) and return treated-test-well OOF rows + meta."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"unknown model: {model_name!r}")
    if inner_mode not in ("compound", "well"):
        raise ValueError(f"unknown inner_mode: {inner_mode!r}")
    spec = MODEL_SPECS[model_name]
    table = cond["table"]
    X = np.asarray(cond["X"], dtype=np.float64)
    C = np.asarray(cond["C"], dtype=np.float64)
    y = np.asarray(cond["y"], dtype=np.int64)
    concepts = list(cond["concepts"])
    n_classes = int(cond["n_classes"])
    dmso_index = int(cond["dmso_index"])
    n_treated_classes = int(cond["n_treated_classes"])
    is_dmso = table["is_dmso"].to_numpy(dtype=bool)

    tr = folds != fold_id
    te = (folds == fold_id) & (~is_dmso)
    idx_tr = np.where(tr)[0]
    idx_te = np.where(te)[0]

    X_tr_full = X[idx_tr]
    C_tr_full = C[idx_tr]
    y_tr_full = y[idx_tr]

    # Inner validation folds on the fold training rows.
    tr_table = table.iloc[idx_tr].reset_index(drop=True)
    inner_seed = INNER_SEED_BASE + 100 * int(fold_id) + 7
    if inner_mode == "compound":
        inner = make_inner_compound_folds(tr_table, n_folds=3, seed=inner_seed)
    else:
        inner = make_inner_well_folds(len(tr_table), n_folds=3, seed=inner_seed)
    val_side = inner == 0
    trn_side = ~val_side
    # Class-seen validation restriction (DMSO unseen, and any class absent from the
    # inner training side, is excluded from inner validation).
    seen = np.unique(y_tr_full[trn_side])
    val_side = val_side & np.isin(y_tr_full, seen)

    comp_tr = table.iloc[idx_tr]["compound"].astype(str).to_numpy()
    cw = class_weights(y, n_classes)
    settings = make_settings(spec, cw, dmso_index, n_classes, max_epochs=max_epochs,
                             patience=patience, num_threads=num_threads)

    pp_x_in = fit_preprocess(X_tr_full[trn_side])
    pp_c_in = fit_preprocess(C_tr_full[trn_side])
    X_in_tr = apply_preprocess(X_tr_full[trn_side], pp_x_in)
    X_in_va = apply_preprocess(X_tr_full[val_side], pp_x_in)
    C_in_tr = apply_preprocess(C_tr_full[trn_side], pp_c_in)
    C_in_va = apply_preprocess(C_tr_full[val_side], pp_c_in)

    t0 = time.time()
    model_in = CBMEncoder(X.shape[1], len(concepts), n_classes, hidden=HIDDEN)
    res = train_net(
        model_in, X_in_tr, y_tr_full[trn_side], C_in_tr,
        X_in_va, y_tr_full[val_side], C_in_va,
        settings, int(seed), device,
        compound_train=comp_tr[trn_side], progress=progress,
    )
    best_epoch = max(1, int(res.best_epoch))

    # Refit on all fold-training rows for the early-stopped epoch count.
    pp_x = fit_preprocess(X_tr_full)
    pp_c = fit_preprocess(C_tr_full)
    X_tr = apply_preprocess(X_tr_full, pp_x)
    C_tr = apply_preprocess(C_tr_full, pp_c)
    model = CBMEncoder(X.shape[1], len(concepts), n_classes, hidden=HIDDEN)
    train_fixed(
        model, X_tr, y_tr_full, C_tr, settings, int(seed), device, best_epoch,
        compound_train=comp_tr, progress=progress,
    )
    seconds = float(time.time() - t0)

    # Predictions on all wells (and on fold-train rows for standardisation).
    X_all = apply_preprocess(X, pp_x)
    probs_all, c_hat_all = predict_probs(model, X_all, spec["mode"], device)
    _, c_hat_train = predict_probs(model, X_tr, spec["mode"], device)
    mu = c_hat_train.mean(axis=0)
    sd = c_hat_train.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    z_hat_all = (c_hat_all - mu) / sd

    # True-concept reference standardised on treated fold-training wells only.
    tr_treated = tr & (~is_dmso)
    pp_c_ref = fit_preprocess(C[tr_treated])
    z_true_all = apply_preprocess(C, pp_c_ref)

    # DMSO masked: argmax over the first n_treated_classes probabilities.
    pred_all = np.argmax(probs_all[:, :n_treated_classes], axis=1)

    oof_rows: list[dict] = []
    probe_fold = cond["probe_fold"]
    for i in idx_te:
        row = {
            "model": model_name,
            "seed": int(seed),
            "well": str(table.iloc[i]["well"]),
            "compound": str(table.iloc[i]["compound"]),
            "moa": str(table.iloc[i]["moa"]),
            "y_true_idx": int(y[i]),
            "fold": int(fold_id),
            "probe_fold": int(probe_fold[i]),
            "pred_idx": int(pred_all[i]),
        }
        for j, c in enumerate(concepts):
            row[f"z_hat_{c}"] = float(z_hat_all[i, j])
            row[f"z_true_{c}"] = float(z_true_all[i, j])
        oof_rows.append(row)

    test_compounds = sorted(set(table.iloc[idx_te]["compound"].astype(str).tolist()))
    test_moas = sorted(set(table.iloc[idx_te]["moa"].astype(str).tolist()))
    meta = {
        "model": model_name,
        "fold": int(fold_id),
        "compound": test_compounds[0] if len(test_compounds) == 1 else "",
        "moa": test_moas[0] if len(test_moas) == 1 else "",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "inner_val_loss": float(res.best_metric),
        "n_train_wells": int(tr.sum()),
        "n_dmso_train_wells": int((tr & is_dmso).sum()),
        "n_val_wells": int(val_side.sum()),
        "n_test_wells": int(te.sum()),
        "seconds": seconds,
        "lambda_ld": float(settings.lambda_ld),
        "lambda_supcon": float(settings.lambda_supcon),
    }
    return {"oof_rows": oof_rows, "meta": meta}


# --------------------------------------------------------------------------- #
# Arm-level metrics
# --------------------------------------------------------------------------- #
def _emit(progress_cb, event: str, **info) -> None:
    """Call ``progress_cb(event, info)`` and never let monitoring break a run."""
    if progress_cb is None:
        return
    try:
        progress_cb(event, info)
    except Exception:  # noqa: BLE001
        pass


def compute_arm_metrics(arm: str, cond_name: str, split: str, oof: pd.DataFrame,
                        n_classes: int, n_compounds: int, n_wells: int,
                        n_boot: int = N_BOOT, n_perm: int = N_PERM,
                        n_jobs: int = 1, progress_cb=None) -> dict:
    """Compute residual-probe leakage, contrasts and decision for one arm."""
    oof = oof.copy()
    concepts = [c[len("z_hat_"):] for c in oof.columns if c.startswith("z_hat_")]
    if not concepts:
        raise ValueError("oof frame has no z_hat_<concept> columns")
    models = [m for m in ("vCBM", "PG-CBM") if m in set(oof["model"].astype(str))]
    seeds = sorted({int(s) for s in oof["seed"].unique()})
    if not models:
        raise ValueError("oof frame has no recognised models")

    z_hat_cols = [f"z_hat_{c}" for c in concepts]
    z_true_cols = [f"z_true_{c}" for c in concepts]

    perms = L.draw_permutations(n_wells, n_perm, seed=PERM_SEED)
    choices = L.draw_cluster_bootstrap(n_compounds, n_boot, seed=BOOT_SEED)

    ref_wells: np.ndarray | None = None
    ref_y: np.ndarray | None = None
    ref_comp: np.ndarray | None = None
    data: dict[str, dict[int, dict]] = {}
    for m in models:
        data[m] = {}
        for s in seeds:
            sub = oof[(oof["model"].astype(str) == m) & (oof["seed"].astype(int) == s)]
            sub = sub.sort_values("well", kind="stable")
            if len(sub) != n_wells:
                raise ValueError(
                    f"model {m} seed {s}: expected {n_wells} OOF rows, got {len(sub)}"
                )
            wells = sub["well"].astype(str).to_numpy()
            y_s = sub["y_true_idx"].to_numpy(dtype=int)
            fold_s = sub["probe_fold"].to_numpy(dtype=int)
            comp_s = sub["compound"].astype(str).to_numpy()
            pred_s = sub["pred_idx"].to_numpy(dtype=int)
            R_s = (sub[z_hat_cols].to_numpy(dtype=float)
                   - sub[z_true_cols].to_numpy(dtype=float))
            if ref_wells is None:
                ref_wells = wells
                ref_y = y_s
                ref_comp = comp_s
            else:
                if not np.array_equal(wells, ref_wells):
                    raise AssertionError("well ordering differs across models/seeds")
                if not np.array_equal(y_s, ref_y):
                    raise AssertionError("y_true_idx differs across models/seeds")
                if not np.array_equal(comp_s, ref_comp):
                    raise AssertionError("compound labels differ across models/seeds")
            data[m][s] = {"R": R_s, "y": y_s, "fold": fold_s,
                          "comp": comp_s, "pred": pred_s}

    assert ref_y is not None and ref_comp is not None
    y = ref_y
    comp = ref_comp
    fold_ref = data[models[0]][seeds[0]]["fold"]

    per_model: dict[str, dict] = {}
    boot_arrays: dict[str, np.ndarray] = {}
    for m in models:
        seed_list = [data[m][s] for s in seeds]
        R_list = [d["R"] for d in seed_list]

        lambda_point_seeds = []
        for s, d in zip(seeds, seed_list):
            val = float(L.lambda_metrics(d["R"], d["y"], d["fold"],
                                         n_classes=n_classes)["lambda_auroc"])
            lambda_point_seeds.append(val)
            _emit(progress_cb, "lambda_point", model=m, seed=int(s), value=val)
        lambda_mean = float(np.mean(lambda_point_seeds))
        lambda_sd = (float(np.std(lambda_point_seeds, ddof=1))
                     if len(lambda_point_seeds) > 1 else 0.0)

        null_stack = []
        for s, d in zip(seeds, seed_list):
            nulls = L.permutation_null(d["R"], d["y"], d["fold"], perms,
                                       n_classes=n_classes, n_jobs=n_jobs)["null_macro_auroc"]
            null_stack.append(nulls)
            _emit(progress_cb, "permutation_null", model=m, seed=int(s),
                  mean=float(np.nanmean(nulls)))
        null_seedavg = np.mean(np.stack(null_stack, axis=0), axis=0)
        null_mean = float(np.nanmean(null_seedavg))
        null_sd = float(np.nanstd(null_seedavg))
        null_q95 = float(np.nanquantile(null_seedavg, 0.95))
        p_perm = float(L.p_perm_upper(lambda_mean, null_seedavg))
        leakage_present = bool(p_perm < 0.05 and lambda_mean > null_q95)

        boot = L.bootstrap_lambda_series(
            R_list, y, fold_ref, comp, choices,
            n_classes=n_classes, n_jobs=n_jobs,
        )
        boot = np.asarray(boot, dtype=float)
        boot_arrays[m] = boot
        bootstrap = {
            "n_boot": int(n_boot),
            "mean": float(np.nanmean(boot)),
            "sd": float(np.nanstd(boot)),
            "ci95": L.quantile_ci(boot),
            "draws": [float(v) for v in boot],
        }
        _emit(progress_cb, "bootstrap", model=m,
              mean=bootstrap["mean"], ci95=bootstrap["ci95"])

        macro_f1_seeds = [
            macro_f1_from_pred(d["y"], d["pred"]) for d in seed_list
        ]
        accuracy_seeds = [
            float(np.mean(d["pred"] == d["y"])) for d in seed_list
        ]
        macro_f1_mean = float(np.mean(macro_f1_seeds))
        macro_f1_sd = (float(np.std(macro_f1_seeds, ddof=1))
                       if len(macro_f1_seeds) > 1 else 0.0)
        accuracy_mean = float(np.mean(accuracy_seeds))

        concept_r2: dict[str, float] = {}
        for j, c in enumerate(concepts):
            vals = []
            for s in seeds:
                sub = oof[(oof["model"].astype(str) == m) & (oof["seed"].astype(int) == s)]
                sub = sub.sort_values("well", kind="stable")
                zh = sub[f"z_hat_{c}"].to_numpy(dtype=float)
                zt = sub[f"z_true_{c}"].to_numpy(dtype=float)
                var = float(np.var(zt, ddof=0))
                r2 = 1.0 - float(np.mean((zh - zt) ** 2)) / var if var > 0 else float("nan")
                vals.append(r2)
            concept_r2[c] = float(np.mean(vals))
        concept_r2_mean = float(np.mean(list(concept_r2.values())))

        per_model[m] = {
            "lambda_point_seeds": lambda_point_seeds,
            "lambda_mean": lambda_mean,
            "lambda_sd": lambda_sd,
            "null_macro_auroc_mean": null_mean,
            "null_macro_auroc_sd": null_sd,
            "null_mean": null_mean,
            "null_sd": null_sd,
            "null_q95": null_q95,
            "p_perm": p_perm,
            "n_perm": int(n_perm),
            "leakage_present": leakage_present,
            "bootstrap_lambda": bootstrap,
            "bootstrap": bootstrap,
            "macro_f1_seeds": [float(v) for v in macro_f1_seeds],
            "macro_f1_mean": macro_f1_mean,
            "macro_f1_sd": macro_f1_sd,
            "accuracy_seeds": [float(v) for v in accuracy_seeds],
            "accuracy_mean": accuracy_mean,
            "concept_r2": concept_r2,
            "concept_r2_mean": concept_r2_mean,
        }

    paired_delta_lambda = None
    paired_delta_macro_f1 = None
    replication_supported = None
    if "vCBM" in per_model and "PG-CBM" in per_model:
        boot_v = boot_arrays["vCBM"]
        boot_pg = boot_arrays["PG-CBM"]
        d = L.paired_delta_ci(boot_pg, boot_v)
        paired_delta_lambda = {
            "delta_lambda_point": float(
                per_model["PG-CBM"]["lambda_mean"] - per_model["vCBM"]["lambda_mean"]
            ),
            "delta_boot_mean": float(d["delta_boot_mean"]),
            "delta_boot_sd": float(d["delta_boot_sd"]),
            "ci95": [float(d["ci95"][0]), float(d["ci95"][1])],
            "ci_upper_lt_zero": bool(d["ci95"][1] < 0),
            "ci_excludes_zero": bool(d["ci95"][0] > 0 or d["ci95"][1] < 0),
            "n": int(d["n"]),
        }

        uc, idx_by = L.cluster_index_lists(comp)
        deltas = np.empty(int(n_boot), dtype=float)
        f1_every = max(1, int(n_boot) // 20)
        for b in range(int(n_boot)):
            choice = choices[b]
            idx = np.concatenate([idx_by[int(i)] for i in choice])
            means = {}
            for m in ("vCBM", "PG-CBM"):
                f1s = [
                    macro_f1_from_pred(data[m][s]["y"][idx], data[m][s]["pred"][idx])
                    for s in seeds
                ]
                means[m] = float(np.mean(f1s))
            deltas[b] = means["PG-CBM"] - means["vCBM"]
            if (b + 1) % f1_every == 0 or b + 1 == int(n_boot):
                _emit(progress_cb, "f1_bootstrap", done=b + 1, total=int(n_boot))
        ci95_f1 = L.quantile_ci(deltas)
        paired_delta_macro_f1 = {
            "delta_macro_f1_point": float(
                per_model["PG-CBM"]["macro_f1_mean"] - per_model["vCBM"]["macro_f1_mean"]
            ),
            "bootstrap": {
                "n_boot": int(n_boot),
                "seed": int(BOOT_SEED),
                "mean": float(np.nanmean(deltas)),
                "sd": float(np.nanstd(deltas)),
                "ci95": [float(ci95_f1[0]), float(ci95_f1[1])],
            },
            "non_inferiority_margin": float(NI_MARGIN),
            "non_inferior_ci_lower_ge_margin": bool(ci95_f1[0] >= NI_MARGIN),
        }
        replication_supported = bool(
            paired_delta_lambda["ci_upper_lt_zero"]
            and per_model["PG-CBM"]["p_perm"] >= 0.05
        )

    return {
        "arm": arm,
        "condition": cond_name,
        "split": split,
        "n_wells": int(n_wells),
        "n_compounds": int(n_compounds),
        "n_classes": int(n_classes),
        "seeds": [int(s) for s in seeds],
        "models": list(models),
        "config": {
            "n_boot": int(n_boot),
            "n_perm": int(n_perm),
            "boot_seed": int(BOOT_SEED),
            "perm_seed": int(PERM_SEED),
            "probe_C": 1.0,
            "probe_max_iter": 2000,
            "n_probe_folds": 4,
            "class_skip_rule": True,
            "concept_shuffle": False,
        },
        "per_model": per_model,
        "paired_delta_lambda": paired_delta_lambda,
        "paired_delta_macro_f1": paired_delta_macro_f1,
        "replication_supported": replication_supported,
        "decision_rule": DECISION_RULE,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _compact_summary_block(metrics: dict) -> dict:
    per_model = {}
    for m, blk in metrics["per_model"].items():
        per_model[m] = {
            "lambda_mean": float(blk["lambda_mean"]),
            "lambda_sd": float(blk["lambda_sd"]),
            "null_q95": float(blk["null_q95"]),
            "p_perm": float(blk["p_perm"]),
            "leakage_present": bool(blk["leakage_present"]),
            "bootstrap_ci95": [float(v) for v in blk["bootstrap_lambda"]["ci95"]],
            "macro_f1_mean": float(blk["macro_f1_mean"]),
            "macro_f1_sd": float(blk["macro_f1_sd"]),
            "accuracy_mean": float(blk["accuracy_mean"]),
        }
    return {
        "arm": metrics["arm"],
        "condition": metrics["condition"],
        "split": metrics["split"],
        "seeds": list(metrics["seeds"]),
        "per_model": per_model,
        "paired_delta_lambda": metrics["paired_delta_lambda"],
        "paired_delta_macro_f1": metrics["paired_delta_macro_f1"],
        "replication_supported": metrics["replication_supported"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="all",
                    help="comma-separated arm keys (" + ",".join(ARMS) + ") or 'all'")
    ap.add_argument("--stage", choices=["train", "metrics", "all"], default="all")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seeds", default="", help="comma override; empty = arm defaults")
    ap.add_argument("--folds", default="", help="comma override subset of fold ids; empty = all")
    ap.add_argument("--models", default="vCBM,PG-CBM")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--num-threads", type=int, default=NUM_THREADS)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--no-wandb", action="store_true",
                    help="disable optional W&B progress monitoring")
    args = ap.parse_args(argv)

    torch.set_num_threads(int(args.num_threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    monitor = JumpMonitor(enabled=False if args.no_wandb else None)

    if args.arm == "all":
        arm_names = list(ARMS.keys())
    else:
        arm_names = [a.strip() for a in args.arm.split(",") if a.strip()]
    for a in arm_names:
        if a not in ARMS:
            raise SystemExit(f"unknown arm: {a}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODEL_SPECS:
            raise SystemExit(f"unknown model: {m}")
    seed_override = [int(s) for s in args.seeds.split(",") if s.strip() != ""] \
        if args.seeds.strip() != "" else None
    fold_override = [int(f) for f in args.folds.split(",") if f.strip() != ""] \
        if args.folds.strip() != "" else None
    spec = load_concept_spec()
    data_dir = args.data_dir if args.data_dir else None
    monitor.stage("run_start", n_arms=len(arm_names), n_models=len(models),
                  n_seeds=len(seed_override) if seed_override is not None else 0)

    summary_path = out_dir / "jump_moa_summary.json"
    if args.stage in ("train", "all"):
        for arm in arm_names:
            cond_name, split, default_seeds = ARMS[arm]
            seeds = seed_override if seed_override is not None else list(default_seeds)
            cond = _load_condition(cond_name, data_dir, spec=spec)
            folds = fold_array(cond, split)
            inner_mode = "compound" if split == "loco" else "well"

            fits_path = out_dir / f"fits_{arm}.csv"
            oof_path = out_dir / f"oof_{arm}.csv"
            fits_rows: list[dict] = []
            oof_rows: list[dict] = []
            done: set[tuple[str, int, int]] = set()
            if fits_path.exists():
                existing_fits = pd.read_csv(fits_path)
                if not existing_fits.empty:
                    fits_rows = existing_fits.to_dict("records")
                    done = set(zip(existing_fits["model"].astype(str),
                                   existing_fits["fold"].astype(int),
                                   existing_fits["seed"].astype(int)))
            if oof_path.exists():
                existing_oof = pd.read_csv(oof_path)
                if not existing_oof.empty:
                    oof_rows = existing_oof.to_dict("records")

            fold_ids = sorted(int(f) for f in np.unique(folds[folds >= 0]))
            if fold_override is not None:
                keep = set(fold_override)
                fold_ids = [f for f in fold_ids if f in keep]

            print(f"[jump] arm={arm} cond={cond_name} split={split} "
                  f"seeds={seeds} folds={len(fold_ids)} models={models} "
                  f"device={device}", flush=True)
            for fold_id in fold_ids:
                for seed in seeds:
                    for model_name in models:
                        if (model_name, fold_id, seed) in done:
                            continue
                        t0 = time.time()
                        fit = fit_one(
                            cond, model_name, int(seed), int(fold_id), folds,
                            inner_mode, device, max_epochs=args.max_epochs,
                            patience=args.patience, num_threads=args.num_threads,
                            progress=False,
                        )
                        meta = dict(fit["meta"])
                        meta["arm"] = arm
                        meta["condition"] = cond_name
                        meta["split"] = split
                        fits_rows.append(meta)
                        for r in fit["oof_rows"]:
                            rr = dict(r)
                            rr["arm"] = arm
                            rr["condition"] = cond_name
                            rr["split"] = split
                            oof_rows.append(rr)
                        done.add((model_name, int(fold_id), int(seed)))
                        print(f"[train] {arm} {model_name} fold{fold_id} seed{seed} "
                              f"best_epoch={meta['best_epoch']} "
                              f"val={meta['inner_val_loss']:.4f} "
                              f"n_train={meta['n_train_wells']} "
                              f"n_test={meta['n_test_wells']} "
                              f"({time.time() - t0:.1f}s)", flush=True)
                        monitor.fit(arm=arm, model=model_name, fold=int(fold_id),
                                    seed=int(seed),
                                    best_epoch=int(meta["best_epoch"]),
                                    val_loss=float(meta["inner_val_loss"]),
                                    seconds=float(time.time() - t0),
                                    n_train=int(meta["n_train_wells"]),
                                    n_test=int(meta["n_test_wells"]))
                # Flush after each fold so a pre-empted run keeps finished work.
                fits_df = pd.DataFrame(fits_rows)
                if not fits_df.empty and {"model", "fold", "seed"}.issubset(fits_df.columns):
                    fits_df = fits_df.sort_values(
                        ["model", "fold", "seed"], kind="stable"
                    )
                fits_df.to_csv(fits_path, index=False)
                oof_df = pd.DataFrame(oof_rows)
                if not oof_df.empty:
                    for col in ("model", "well", "compound", "moa"):
                        if col in oof_df.columns:
                            oof_df[col] = oof_df[col].astype(str)
                    oof_df = oof_df.sort_values(
                        ["model", "seed", "well"], kind="stable"
                    )
                oof_df.to_csv(oof_path, index=False)
            print(f"[train] arm={arm} complete fits={len(fits_rows)} "
                  f"oof_rows={len(oof_rows)}", flush=True)
            monitor.stage(f"train_done_{arm}", fits=len(fits_rows),
                          oof_rows=len(oof_rows))

    if args.stage in ("metrics", "all"):
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
        else:
            summary = {}
        for arm in arm_names:
            cond_name, split, _ = ARMS[arm]
            cond = _load_condition(cond_name, data_dir, spec=spec)
            oof_path = out_dir / f"oof_{arm}.csv"
            if not oof_path.exists():
                raise SystemExit(f"oof incomplete for arm {arm}: missing {oof_path}")
            oof = pd.read_csv(oof_path)
            if oof.empty:
                raise SystemExit(f"oof incomplete for arm {arm}: empty oof")
            n_treated = int(cond["n_treated_wells"])
            expected_wells = set(
                cond["table"].loc[~cond["table"]["is_dmso"].astype(bool), "well"].astype(str)
            )
            for m in sorted(set(oof["model"].astype(str))):
                for s in sorted({int(v) for v in oof["seed"].unique()}):
                    sub = oof[(oof["model"].astype(str) == m)
                              & (oof["seed"].astype(int) == s)]
                    if len(sub) != n_treated:
                        raise SystemExit(
                            f"oof incomplete for arm {arm}: model {m} seed {s} "
                            f"has {len(sub)} rows (expected {n_treated} treated wells)"
                        )
                    if set(sub["well"].astype(str)) != expected_wells:
                        raise SystemExit(
                            f"oof incomplete for arm {arm}: model {m} seed {s} "
                            f"does not cover the treated wells"
                        )
            metrics = compute_arm_metrics(
                arm, cond_name, split, oof,
                n_classes=int(cond["n_classes"]),
                n_compounds=int(cond["n_compounds"]),
                n_wells=int(cond["n_treated_wells"]),
                n_boot=int(args.n_boot), n_perm=int(args.n_perm),
                n_jobs=int(args.n_jobs),
                progress_cb=lambda event, info, _arm=arm: monitor.metric_event(_arm, event, info),
            )
            save_json(metrics, out_dir / f"metrics_{arm}.json")
            summary[arm] = _compact_summary_block(metrics)
            save_json(summary, summary_path)
            monitor.arm_metrics(arm, summary[arm])
            for m, blk in metrics["per_model"].items():
                print(f"[metrics] {arm} {m}: lambda={blk['lambda_mean']:.4f} "
                      f"(sd={blk['lambda_sd']:.4f}, null_q95={blk['null_q95']:.4f}, "
                      f"p_perm={blk['p_perm']:.4f}, leak={blk['leakage_present']}) "
                      f"F1={blk['macro_f1_mean']:.4f} "
                      f"acc={blk['accuracy_mean']:.4f}", flush=True)
            if metrics["paired_delta_lambda"] is not None:
                pl = metrics["paired_delta_lambda"]
                pf = metrics["paired_delta_macro_f1"]
                print(f"[metrics] {arm}: dLambda={pl['delta_lambda_point']:.4f} "
                      f"ci95={pl['ci95']} dF1={pf['delta_macro_f1_point']:.4f} "
                      f"ci95={pf['bootstrap']['ci95']} "
                      f"replication_supported={metrics['replication_supported']}",
                      flush=True)
            monitor.stage(f"metrics_done_{arm}")
    monitor.stage("run_end")
    try:
        save_json(monitor.status(), out_dir / "monitor_status.json")
    except Exception:  # noqa: BLE001
        pass
    monitor.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
