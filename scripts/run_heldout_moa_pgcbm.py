#!/usr/bin/env python3
"""Row 8 — PG-CBM held-out-MoA audit (protocol v2.0 §5 row 8 / §2.4).

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 BEFORE any run (no outcome
seen): 12 held-out-MoA folds (``experiments/splits/heldout_moa_folds.csv``), models vCBM
and PG-CBM (lambda_ld = 1.0, lambda_supcon = 0.1, tau = 0.1 — inner-CV-selected weights
frozen from the pilot), 5 seeds, same vCBM training protocol (winsor 1/99 + z, class
weights, batch 64, lr 1e-3, wd 1e-4, 200 max epochs, patience 25 on inner-validation
CE + concept-MSE, inner 3-fold compound-disjoint split seed 20261221 + 100*fold + 7,
refit on all fold training rows for the early-stopped epoch count).

Two training-set conditions:
* ``include`` (primary, protocol §2.4): all wells of the other 11 MoA classes + all
  DMSO wells (DMSO = 13th class for CE/concept-MSE, masked out of the PG-CBM LD/SC
  terms via ``dmso_index``);
* ``exclude`` (sensitivity; matches the recorded v1.0 held-out-MoA deviation): the
  other 11 treated MoA classes only, no DMSO rows.

Endpoint: for each of the 22 pre-registered directional links, oriented AUROC of the
model's predicted concept separating held-out-MoA wells from (a) all other treated
wells and (b) all DMSO wells. Class value = mean over that class's links of the
5-seed-averaged oriented AUROC; macro = mean across the 8 classes with >= 1 link.
Primary contrast: Delta = PG-CBM - vCBM in macro mean oriented AUROC vs other treated,
paired by class (8 units); non-inferior iff the 95% class-level percentile bootstrap
CI lower bound >= -0.03; exact paired sign-flip permutation p (2^8) reported.

Outputs (default ``<root>/experiments/metrics/pgcbm/heldout_moa``):
* ``heldout_moa_pgcbm_links.csv`` — one row per (dmso_mode, model, kind, moa, seed,
  link);
* ``heldout_moa_pgcbm_by_class.csv`` — per class / model / kind / dmso_mode values;
* ``heldout_moa_pgcbm_fits.csv`` — per-fit meta (best epoch, inner val loss, seconds);
* ``heldout_moa_pgcbm_summary.json`` — macro values, contrast, config, reference.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from model_utils import (  # noqa: E402
    CONCEPTS,
    DMSO,
    EXPERIMENTS,
    ROOT,
    apply_preprocess,
    class_weights,
    fit_preprocess,
    load_table,
    make_inner_compound_folds,
    save_json,
)
from compute_faithfulness_metrics import auc_fast, load_links  # noqa: E402
from conceptfaith.models.profile import CBMEncoder  # noqa: E402
from conceptfaith.training.loop import TrainSettings, predict_probs, train_fixed, train_net  # noqa: E402

MODEL_SPECS = {
    "vCBM": {"mode": "vcbm", "lambda_ld": 0.0, "lambda_supcon": 0.0},
    "PG-CBM": {"mode": "pgcbm", "lambda_ld": 1.0, "lambda_supcon": 0.1},
}
SEEDS = [0, 1, 2, 3, 4]
DMSO_MODES = ["include", "exclude"]
MAX_EPOCHS = 200
PATIENCE = 25
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 128
NUM_THREADS = 4
SUPCON_TEMP = 0.1
INNER_SEED_BASE = 20261221
BOOT_SEED = 20261225
N_BOOT = 10000
NI_MARGIN = -0.03
ALPHA = 0.05
DEFAULT_OUT = ROOT / "experiments/metrics/pgcbm/heldout_moa"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_heldout_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Load the 12 held-out-MoA folds, or rebuild them deterministically.

    ``experiments/splits/heldout_moa_folds.csv`` is a derived table written by
    ``scripts/build_data_card_and_splits.py`` (sorted MoA order; not tracked in git and
    not fetched by ``fetch_inputs``). When the file is absent (e.g. a fresh clone on a
    Kaggle kernel) it is rebuilt with the exact same grouping/reindex/order.
    """
    path = EXPERIMENTS / "splits/heldout_moa_folds.csv"
    if path.exists():
        return pd.read_csv(path)
    moa_classes = sorted(df.loc[~df["is_dmso"].astype(bool), "moa"].unique())
    assert len(moa_classes) == 12, len(moa_classes)
    hmoa = (
        df[~df["is_dmso"].astype(bool)]
        .groupby("moa")
        .agg(n_compounds=("compound_n", "nunique"), n_wells=("moa", "size"),
             n_treatments=("treatment_id", "nunique"))
        .reindex(moa_classes)
        .reset_index()
    )
    hmoa["heldout_fold"] = range(len(hmoa))
    return hmoa


def encode_labels_last_dmso(labels: pd.Series, classes12: list[str]) -> tuple[np.ndarray, list[str], int]:
    """Encode labels with the 12 MoAs sorted and DMSO as the last (13th) class."""
    classes = list(classes12) + [DMSO]
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx[str(v)] for v in labels], dtype=np.int64)
    return y, classes, classes.index(DMSO)


def build_train_masks(df: pd.DataFrame, held_moa: str, dmso_mode: str) -> dict:
    is_dmso = df["is_dmso"].astype(bool)
    treated = ~is_dmso
    held = treated & (df["moa"] == held_moa)
    other = treated & (df["moa"] != held_moa)
    if dmso_mode == "include":
        train = other | is_dmso
    elif dmso_mode == "exclude":
        train = other
    else:
        raise ValueError(dmso_mode)
    return {"train": train.to_numpy(), "held": held.to_numpy(), "other": other.to_numpy(),
            "dmso": is_dmso.to_numpy(), "treated": treated.to_numpy()}


def make_settings(spec: dict, cw: np.ndarray, dmso_index: int, n_classes: int) -> TrainSettings:
    eval_labels = [i for i in range(n_classes) if i != dmso_index]
    return TrainSettings(
        mode=spec["mode"],
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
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
        num_threads=NUM_THREADS,
        lambda_ld=float(spec.get("lambda_ld", 0.0)),
        lambda_supcon=float(spec.get("lambda_supcon", 0.0)),
        supcon_temp=SUPCON_TEMP,
        ld_surrogate="class_mean",
        shuffle_supcon_labels=False,
    )


def link_aucs(z_hat: np.ndarray, z_true: np.ndarray, masks: dict, sub_links: pd.DataFrame,
              extra: dict, kinds: tuple[str, ...] = ("model_activation", "true_concept")) -> list[dict]:
    """Oriented AUROC for every directional link of the held-out MoA."""
    rows: list[dict] = []
    y_held = masks["held"]
    y_other_treated = masks["other"]
    y_dmso = masks["dmso"]
    mask_other = y_held | y_other_treated
    mask_dmso = y_held | y_dmso
    y_ind_other = y_held[mask_other].astype(bool)
    y_ind_dmso = y_held[mask_dmso].astype(bool)
    for kind, zmat in (("model_activation", z_hat), ("true_concept", z_true)):
        if kind not in kinds:
            continue
        for _, l in sub_links.iterrows():
            j = CONCEPTS.index(l["concept"])
            sign = 1.0 if l["direction"] == "up" else -1.0
            raw_other = auc_fast(y_ind_other, zmat[mask_other, j])
            ori_other = raw_other if sign > 0 else 1.0 - raw_other if np.isfinite(raw_other) else float("nan")
            raw_dmso = auc_fast(y_ind_dmso, zmat[mask_dmso, j])
            ori_dmso = raw_dmso if sign > 0 else 1.0 - raw_dmso if np.isfinite(raw_dmso) else float("nan")
            row = {
                "kind": kind,
                "moa": l["moa"],
                "concept": l["concept"],
                "direction": l["direction"],
                "auc_raw_other": float(raw_other),
                "auc_oriented_other": float(ori_other),
                "auc_raw_dmso": float(raw_dmso),
                "auc_oriented_dmso": float(ori_dmso),
                "n_heldout_wells": int(y_held.sum()),
                "n_other_treated_wells": int(y_other_treated.sum()),
                "n_dmso_wells": int(y_dmso.sum()),
            }
            row.update(extra)
            rows.append(row)
    return rows


def fit_one(model_name: str, spec: dict, fold_id: int, held_moa: str, seed: int, dmso_mode: str,
            df: pd.DataFrame, feats: np.ndarray, concepts: np.ndarray, y: np.ndarray,
            dmso_index: int, n_classes: int, device: torch.device, progress: bool = True) -> dict:
    """One (model, fold, seed) fit. Returns the model, preprocess params and fit meta."""
    masks = build_train_masks(df, held_moa, dmso_mode)
    tr_mask = masks["train"]
    idx_tr = np.where(tr_mask)[0]

    # Inner compound-disjoint validation on the fold training rows (fold 0 = validation).
    inner_df = df.loc[tr_mask].reset_index(drop=True)
    inner = make_inner_compound_folds(inner_df, n_folds=3, seed=INNER_SEED_BASE + 100 * fold_id + 7)
    val_inner = inner == 0
    tr_inner = ~val_inner

    X_tr_full = feats[idx_tr]
    C_tr_full = concepts[idx_tr]
    y_tr_full = y[idx_tr]
    comp_tr = df.loc[tr_mask, "compound"].astype(str).to_numpy()

    cw = class_weights(y_tr_full, n_classes)
    settings = make_settings(spec, cw, dmso_index, n_classes)

    pp_x_in = fit_preprocess(X_tr_full[tr_inner])
    pp_c_in = fit_preprocess(C_tr_full[tr_inner])
    X_in_tr = apply_preprocess(X_tr_full[tr_inner], pp_x_in)
    X_in_va = apply_preprocess(X_tr_full[val_inner], pp_x_in)
    C_in_tr = apply_preprocess(C_tr_full[tr_inner], pp_c_in)
    C_in_va = apply_preprocess(C_tr_full[val_inner], pp_c_in)

    t0 = time.time()
    model_in = CBMEncoder(X_tr_full.shape[1], len(CONCEPTS), n_classes, hidden=HIDDEN)
    res = train_net(
        model_in, X_in_tr, y_tr_full[tr_inner], C_in_tr,
        X_in_va, y_tr_full[val_inner], C_in_va,
        settings, seed, device, compound_train=comp_tr[tr_inner],
        desc=f"{model_name} {dmso_mode} fold{fold_id} s{seed}", progress=progress,
    )
    best_epoch = max(1, int(res.best_epoch))

    # Refit on all fold training rows for the early-stopped epoch count (vCBM convention).
    pp_x = fit_preprocess(X_tr_full)
    pp_c = fit_preprocess(C_tr_full)
    X_tr = apply_preprocess(X_tr_full, pp_x)
    C_tr = apply_preprocess(C_tr_full, pp_c)
    model = CBMEncoder(X_tr_full.shape[1], len(CONCEPTS), n_classes, hidden=HIDDEN)
    train_fixed(
        model, X_tr, y_tr_full, C_tr, settings, seed, device, best_epoch,
        compound_train=comp_tr, desc=f"{model_name} {dmso_mode} fold{fold_id} s{seed}",
        progress=progress,
    )
    seconds = float(time.time() - t0)

    # Predictions on all 632 wells with the training-fold preprocessing.
    X_all = apply_preprocess(feats, pp_x)
    _, c_hat_all = predict_probs(model, X_all, spec["mode"], device)
    _, c_hat_train = predict_probs(model, X_tr, spec["mode"], device)
    mu = c_hat_train.mean(axis=0)
    sd = c_hat_train.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    z_hat_all = (c_hat_all - mu) / sd

    # True-concept reference standardised on the 11-class treated training rows only
    # (identical across dmso modes, matches the v1.0 held-out-MoA script).
    tr_treated = (~df["is_dmso"].to_numpy()) & (df["moa"].to_numpy() != held_moa)
    pp_c_ref = fit_preprocess(concepts[tr_treated])
    z_true_all = apply_preprocess(concepts, pp_c_ref)

    meta = {
        "dmso_mode": dmso_mode,
        "model": model_name,
        "fold": int(fold_id),
        "moa": held_moa,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "inner_val_loss": float(res.best_metric),
        "n_train_wells": int(tr_mask.sum()),
        "n_dmso_train_wells": int(df.loc[tr_mask, "is_dmso"].astype(bool).sum()),
        "seconds": seconds,
        "lambda_ld": float(settings.lambda_ld),
        "lambda_supcon": float(settings.lambda_supcon),
    }
    return {"z_hat_all": z_hat_all, "z_true_all": z_true_all, "n_train": int(tr_mask.sum()),
            "meta": meta, "masks": masks}


# --------------------------------------------------------------------------- #
# Aggregation / contrast (pure functions, unit-tested)
# --------------------------------------------------------------------------- #
def summarize_links(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Seed-averaged per-link values -> per-class table -> macro summary.

    ``rows`` is one (dmso_mode, model, kind) slice of the link table for
    model_activation, or one (dmso_mode, kind) slice for true_concept.
    """
    per_link = rows.groupby(["moa", "concept", "direction"], as_index=False).agg(
        other=("auc_oriented_other", "mean"),
        dmso=("auc_oriented_dmso", "mean"),
        n_seeds=("seed", "nunique") if "seed" in rows.columns else ("moa", "size"),
    )
    per_class = per_link.groupby("moa", as_index=False).agg(
        n_links=("concept", "size"),
        mean_oriented_auc_other=("other", "mean"),
        mean_oriented_auc_dmso=("dmso", "mean"),
        concordance_other=("other", lambda s: float((s > 0.5).mean())),
        concordance_dmso=("dmso", lambda s: float((s > 0.5).mean())),
    )
    macro = {
        "n_classes_with_links": int(len(per_class)),
        "n_links": int(len(per_link)),
        "mean_of_class_mean_oriented_auc_other": float(per_class["mean_oriented_auc_other"].mean()),
        "mean_of_class_mean_oriented_auc_dmso": float(per_class["mean_oriented_auc_dmso"].mean()),
        "mean_of_class_concordance_other": float(per_class["concordance_other"].mean()),
        "mean_of_class_concordance_dmso": float(per_class["concordance_dmso"].mean()),
    }
    return per_link, per_class, macro


def paired_contrast(a: pd.Series, b: pd.Series, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                    margin: float = NI_MARGIN) -> dict:
    """Paired by-class contrast a - b with class bootstrap CI and exact sign-flip p."""
    idx = sorted(set(a.index) & set(b.index))
    d = np.asarray([float(a[i]) - float(b[i]) for i in idx], dtype=float)
    k = len(d)
    macro = float(d.mean())
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, k, size=(n_boot, k))].mean(axis=1)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    signs = ((np.arange(2 ** k)[:, None] >> np.arange(k)[None, :]) & 1) * 2 - 1
    perm = (signs * d).mean(axis=1)
    p_two = float(np.mean(np.abs(perm) >= abs(macro) - 1e-12))
    p_less = float(np.mean(perm <= macro + 1e-12))
    return {
        "n_classes": int(k),
        "classes": [str(i) for i in idx],
        "delta_macro": macro,
        "class_deltas": {str(i): float(v) for i, v in zip(idx, d)},
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed),
                      "mean": float(boot.mean()), "sd": float(boot.std(ddof=1)),
                      "ci95": ci},
        "sign_flip_permutation": {"n_patterns": int(2 ** k), "p_two_sided": p_two,
                                  "p_delta_less_than_zero": p_less},
        "non_inferiority_margin": float(margin),
        "non_inferior_ci_lower_ge_margin": bool(ci[0] >= margin),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="vCBM,PG-CBM")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--folds", default="all", help="comma-separated fold ids (0-11) or 'all'")
    ap.add_argument("--dmso-modes", default="include,exclude")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--no-true-concept", action="store_true")
    args = ap.parse_args(argv)

    torch.set_num_threads(NUM_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols, _ = load_table()
    feats = np.asarray(df[feature_cols], dtype=np.float64)
    concepts = np.asarray(df[CONCEPTS], dtype=np.float64)
    classes12 = sorted(c for c in df["label"].unique() if c != DMSO)
    y, classes, dmso_index = encode_labels_last_dmso(df["label"], classes12)
    n_classes = len(classes)

    links = load_links()
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    folds_df = load_heldout_folds(df)
    if args.folds != "all":
        keep = {int(f) for f in args.folds.split(",")}
        folds_df = folds_df[folds_df["heldout_fold"].astype(int).isin(keep)]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    dmso_modes = [m.strip() for m in args.dmso_modes.split(",") if m.strip()]

    links_path = out_dir / "heldout_moa_pgcbm_links.csv"
    fits_path = out_dir / "heldout_moa_pgcbm_fits.csv"
    existing = pd.read_csv(links_path) if links_path.exists() else pd.DataFrame()
    done = set()
    if not existing.empty:
        done = set(zip(existing["dmso_mode"], existing["model"], existing["fold"].astype(int),
                       existing["seed"].astype(int)))
    all_rows: list[dict] = existing.to_dict("records") if not existing.empty else []
    fit_rows: list[dict] = []
    if fits_path.exists():
        fit_rows = pd.read_csv(fits_path).to_dict("records")

    t_start = time.time()
    for _, fr in folds_df.sort_values("heldout_fold").iterrows():
        held_moa = str(fr["moa"])
        fold_id = int(fr["heldout_fold"])
        sub_links = dir_links[dir_links["moa"] == held_moa].reset_index(drop=True)

        # True-concept reference (deterministic, no model/seed)
        if not args.no_true_concept:
            masks = build_train_masks(df, held_moa, "include")
            tr_treated = (~df["is_dmso"].to_numpy()) & (df["moa"].to_numpy() != held_moa)
            z_true = apply_preprocess(concepts, fit_preprocess(concepts[tr_treated]))
            key_true = ("true_concept", "true_concept", fold_id, -1)
            have_true = existing.empty or not (
                (existing["dmso_mode"] == "include") & (existing["kind"] == "true_concept") &
                (existing["fold"].astype(int) == fold_id)
            ).any()
            if have_true:
                rows = link_aucs(z_true, z_true, masks, sub_links,
                                 {"dmso_mode": "include", "model": "true_concept", "fold": fold_id,
                                  "seed": -1, "best_epoch": -1}, kinds=("model_activation",))
                # store as kind=true_concept (same values; kind label distinguishes the oracle)
                for r in rows:
                    r["kind"] = "true_concept"
                all_rows.extend(rows)

        for dmso_mode in dmso_modes:
            for model_name in models:
                spec = MODEL_SPECS[model_name]
                for seed in seeds:
                    if (dmso_mode, model_name, fold_id, seed) in done:
                        continue
                    t0 = time.time()
                    fit = fit_one(model_name, spec, fold_id, held_moa, seed, dmso_mode,
                                  df, feats, concepts, y, dmso_index, n_classes, device,
                                  progress=True)
                    meta = fit["meta"]
                    rows = link_aucs(fit["z_hat_all"], fit["z_true_all"], fit["masks"], sub_links,
                                     {"dmso_mode": dmso_mode, "model": model_name,
                                      "fold": fold_id, "seed": seed,
                                      "best_epoch": meta["best_epoch"]},
                                     kinds=("model_activation",))
                    all_rows.extend(rows)
                    fit_rows.append(meta)
                    print(f"[row8] {dmso_mode} {model_name} fold{fold_id} {held_moa} seed{seed} "
                          f"best_epoch={meta['best_epoch']} val={meta['inner_val_loss']:.4f} "
                          f"n_train={meta['n_train_wells']} ({time.time() - t0:.1f}s)", flush=True)
                    # Flush per fit so a pre-empted kernel keeps finished parts.
                    pd.DataFrame(all_rows).to_csv(links_path, index=False)
                    pd.DataFrame(fit_rows).to_csv(fits_path, index=False)
                    done.add((dmso_mode, model_name, fold_id, seed))

    links_out = pd.DataFrame(all_rows)
    links_out.to_csv(links_path, index=False)
    fits_out = pd.DataFrame(fit_rows)
    fits_out.to_csv(fits_path, index=False)

    # ---- aggregation -------------------------------------------------------
    present_modes = ([m for m in DMSO_MODES if m in set(links_out["dmso_mode"])]
                     if not links_out.empty else [])
    for m in sorted(set(links_out["dmso_mode"])) if not links_out.empty else []:
        if m not in present_modes:
            present_modes.append(m)
    act = links_out[links_out["kind"] == "model_activation"] if not links_out.empty else pd.DataFrame()
    present_models = [m for m in ["vCBM", "PG-CBM"] + models
                      if not act.empty and m in set(act["model"])]
    present_models = list(dict.fromkeys(present_models))
    present_seeds = sorted({int(s) for s in act["seed"].unique()}) if not act.empty else []

    summary: dict = {
        "protocol": "protocol v2.0 §5 row 8 / §2.4 (row-8 operationalisation pre-registered 2026-12-26)",
        "generated": time.strftime("%Y-%m-%d"),
        "config": {
            "models": present_models, "seeds": present_seeds, "dmso_modes": present_modes,
            "model_specs": {m: MODEL_SPECS[m] for m in present_models if m in MODEL_SPECS},
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch": BATCH, "lr": LR,
            "weight_decay": WEIGHT_DECAY, "hidden": HIDDEN, "num_threads": NUM_THREADS,
            "supcon_temp": SUPCON_TEMP, "inner_seed_base": INNER_SEED_BASE,
            "boot_seed": BOOT_SEED, "n_boot": N_BOOT, "ni_margin": NI_MARGIN,
            "device": str(device),
        },
        "by_dmso_mode": {},
    }
    by_class_frames: list[pd.DataFrame] = []

    for dmso_mode in present_modes:
        md = links_out[links_out["dmso_mode"] == dmso_mode] if not links_out.empty else pd.DataFrame()
        if md.empty:
            continue
        block: dict = {"macro": {}, "per_class": {}, "contrast": {}}
        class_table: dict[str, pd.DataFrame] = {}
        for model_name in present_models:
            sub = md[(md["model"] == model_name) & (md["kind"] == "model_activation")]
            if sub.empty:
                continue
            per_link, per_class, macro = summarize_links(sub)
            class_table[model_name] = per_class.set_index("moa")
            block["macro"][model_name] = macro
            block["per_class"][model_name] = per_class.to_dict("records")
            pc = per_class.copy()
            pc.insert(0, "model", model_name)
            pc.insert(0, "kind", "model_activation")
            pc.insert(0, "dmso_mode", dmso_mode)
            by_class_frames.append(pc)
        tc = links_out[links_out["kind"] == "true_concept"] if not links_out.empty else md
        if not tc.empty:
            _, per_class_tc, macro_tc = summarize_links(tc.assign(seed=-1))
            block["macro"]["true_concept"] = macro_tc
            block["per_class"]["true_concept"] = per_class_tc.to_dict("records")
            pc = per_class_tc.copy()
            pc.insert(0, "model", "true_concept")
            pc.insert(0, "kind", "true_concept")
            pc.insert(0, "dmso_mode", dmso_mode)
            by_class_frames.append(pc)

        if "vCBM" in class_table and "PG-CBM" in class_table:
            for comp, col in [("vs_other_treated", "mean_oriented_auc_other"),
                              ("vs_DMSO", "mean_oriented_auc_dmso")]:
                a = class_table["PG-CBM"][col]
                b = class_table["vCBM"][col]
                block["contrast"][comp] = paired_contrast(a, b)
                block["contrast"][comp]["primary_endpoint"] = bool(comp == "vs_other_treated")
        summary["by_dmso_mode"][dmso_mode] = block

    # Frozen v1.0 concept-only-encoder held-out-MoA reference (descriptive context).
    # Values below are copied verbatim from the frozen file
    # ``experiments/metrics/heldout_moa/heldout_moa_summary.json`` (macro block) and are
    # used only when that file is absent in the run checkout (e.g. a fresh clone).
    frozen_macro = {
        "model_activation:vs_other_treated": {
            "n_classes": 8, "mean_of_class_mean_oriented_auc": 0.5704742688685656,
            "mean_of_class_concordance": 0.6625},
        "model_activation:vs_DMSO": {
            "n_classes": 8, "mean_of_class_mean_oriented_auc": 0.6626576679293066,
            "mean_of_class_concordance": 0.69375},
        "true_concept:vs_other_treated": {
            "n_classes": 8, "mean_of_class_mean_oriented_auc": 0.5658412693827832,
            "mean_of_class_concordance": 0.5375},
        "true_concept:vs_DMSO": {
            "n_classes": 8, "mean_of_class_mean_oriented_auc": 0.6438158143939394,
            "mean_of_class_concordance": 0.6625},
    }
    ref_path = EXPERIMENTS / "metrics/heldout_moa/heldout_moa_summary.json"
    if ref_path.exists():
        try:
            ref = json.loads(ref_path.read_text())
            summary["frozen_v1_heldout_moa_concept_only_encoder_reference"] = {
                "source": str(ref_path),
                "macro": ref.get("macro"),
                "note": "frozen v1.0 protocol (concept-only shallow encoder, no DMSO training, seed 0); "
                        "descriptive context only, not a head-to-head comparator",
            }
        except Exception as exc:  # noqa: BLE001
            summary["frozen_v1_heldout_moa_concept_only_encoder_reference"] = {
                "error": f"{type(exc).__name__}: {exc}"}
    else:
        summary["frozen_v1_heldout_moa_concept_only_encoder_reference"] = {
            "source": "constants copied verbatim from "
                      "experiments/metrics/heldout_moa/heldout_moa_summary.json (macro)",
            "macro": frozen_macro,
            "note": "frozen v1.0 protocol (concept-only shallow encoder, no DMSO training, seed 0); "
                    "descriptive context only, not a head-to-head comparator",
        }

    if by_class_frames:
        pd.concat(by_class_frames, ignore_index=True).to_csv(
            out_dir / "heldout_moa_pgcbm_by_class.csv", index=False)

    summary["n_fit_groups"] = int(
        links_out[links_out["kind"] == "model_activation"]
        .groupby(["dmso_mode", "model", "fold", "seed"]).ngroups) if not links_out.empty else 0
    summary["n_fits_logged"] = int(len(fits_out))
    summary["elapsed_sec"] = float(time.time() - t_start)
    save_json(summary, out_dir / "heldout_moa_pgcbm_summary.json")

    print("\n=== row 8 summary (macro) ===", flush=True)
    for mode, block in summary["by_dmso_mode"].items():
        for model_name, macro in block.get("macro", {}).items():
            print(f"{mode:8s} {model_name:14s} other={macro['mean_of_class_mean_oriented_auc_other']:.4f} "
                  f"dmso={macro['mean_of_class_mean_oriented_auc_dmso']:.4f} "
                  f"conc_other={macro['mean_of_class_concordance_other']:.3f}", flush=True)
        for comp, c in block.get("contrast", {}).items():
            print(f"{mode:8s} contrast {comp}: delta={c['delta_macro']:.4f} "
                  f"CI95={c['bootstrap']['ci95']} p_signflip={c['sign_flip_permutation']['p_two_sided']:.4f} "
                  f"non_inferior={c['non_inferior_ci_lower_ge_margin']}", flush=True)
    print(f"[row8] fits={len(fits_out)} elapsed={summary['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
