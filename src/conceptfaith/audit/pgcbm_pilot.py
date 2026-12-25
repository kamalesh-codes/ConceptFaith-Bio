"""Pre-registered inner-CV weight pilot for PG-CBM (protocol v2.0 §3.4, §6).

Runs inner compound-disjoint CV **inside the outer training folds only** to:

1. choose ``(lambda_ld, lambda_supcon)`` among the pre-registered four-combo grid
   (``lambda_ld, lambda_supcon in {0.1, 1}``) by mean inner-validation macro-F1
   (tie-break toward smaller weights);
2. evaluate the pre-registered kill criteria on inner-fold residuals: inner-fold Λ
   (residual-probe macro-AUROC, cross-fitted over the three inner folds of each
   outer training set) for the selected weights vs vCBM, and the inner-fold
   macro-F1 drop vs vCBM.

Outer test wells are never read: the inner folds are built from each outer
training split with the frozen ``make_inner_compound_folds`` machinery and the
same ``inner_seed(fold_id)`` convention used by the training runner.  One NPZ +
JSON per ``(outer fold, inner fold, seed, variant)`` is cached so Kaggle sessions
resume.  The pre-registered decision is recorded in the returned summary; the
outer audit is evaluated once with the selected weights and never tunes them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.preprocess import fit_standardizer
from ..data.splits import inner_seed, make_inner_compound_folds
from ..models.profile import CBMEncoder
from ..training.loop import evaluate_net, predict_probs, train_net
from ..training.profile_runner import ProfileRunner, _z_stats
from . import leakage as L

#: Approved protocol v2.0 grid: lambda_ld, lambda_supcon in {0.1, 1} (four combos).
PILOT_GRID: tuple[tuple[float, float], ...] = (
    (0.1, 0.1),
    (0.1, 1.0),
    (1.0, 0.1),
    (1.0, 1.0),
)
REFERENCE_VARIANT = "vCBM"
#: Pre-registered accuracy kill threshold (macro-F1 drop vs vCBM on inner folds).
KILL_ACC_DROP = 0.03
PILOT_BOOT_SEED = 20261225


def variant_name(lam_ld: float, lam_supcon: float) -> str:
    """Stable variant key for a PG-CBM weight pair (e.g. ``pgcbm_ld1_sc0.1``)."""
    return f"pgcbm_ld{float(lam_ld):g}_sc{float(lam_supcon):g}"


def grid_variants(grid: tuple[tuple[float, float], ...] = PILOT_GRID) -> dict[str, tuple[float, float]]:
    return {variant_name(ld, sc): (float(ld), float(sc)) for ld, sc in grid}


# --------------------------------------------------------------------------- #
# One inner-CV fit
# --------------------------------------------------------------------------- #
def _fit_inner_part(
    runner: ProfileRunner,
    model_cfg: dict,
    variant: str,
    lam: tuple[float, float] | None,
    fold_id: int,
    seed: int,
    k: int,
    Xtr_raw: np.ndarray,
    Ctr_raw: np.ndarray,
    ytr: np.ndarray,
    tr_df: pd.DataFrame,
    comp_tr: np.ndarray,
    inner: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict]:
    """Train one inner-fold model; return validation arrays + metrics metadata.

    ``lam`` is ``None`` for the vCBM reference, else ``(lambda_ld, lambda_supcon)``.
    Early stopping and the best-checkpoint rule are the vCBM protocol (validation
    loss = CE + concept MSE); the reported ``val_macro_f1`` is evaluated on the
    best-loss checkpoint of the same inner fold, as in the IB-CBM inner-CV rule.
    """
    trn = inner != k
    val = inner == k
    if not val.any() or not trn.any():
        raise ValueError(f"empty inner split (fold {fold_id}, inner {k})")
    pp_x = fit_standardizer(Xtr_raw[trn], **runner.prep)
    pp_c = fit_standardizer(Ctr_raw[trn], **runner.prep)
    Xt, Xv = pp_x.transform(Xtr_raw[trn]), pp_x.transform(Xtr_raw[val])
    Ct, Cv = pp_c.transform(Ctr_raw[trn]), pp_c.transform(Ctr_raw[val])
    hidden = int(model_cfg.get("hidden", 128))
    model = CBMEncoder(Xtr_raw.shape[1], runner.table.n_concepts, runner.table.n_classes, hidden=hidden)

    if lam is None:
        mode = "vcbm"
        settings = runner._settings("vcbm", "ce")
        comp_train = None
    else:
        mode = "pgcbm"
        settings = runner._settings(
            "pgcbm", "ce",
            lambda_ld=float(lam[0]),
            lambda_supcon=float(lam[1]),
            supcon_temp=float(model_cfg.get("supcon_temp", 0.1)),
            ld_surrogate=str(model_cfg.get("ld_surrogate", "class_mean")),
            shuffle_supcon_labels=False,
        )
        comp_train = comp_tr[trn]

    res = train_net(
        model, Xt, ytr[trn], Ct, Xv, ytr[val], Cv, settings, seed,
        runner.device, runner.loop_info, compound_train=comp_train,
    )
    ev = evaluate_net(
        model,
        torch.as_tensor(Xv, dtype=torch.float32),
        torch.as_tensor(ytr[val], dtype=torch.long),
        torch.as_tensor(Cv, dtype=torch.float32),
        settings, runner.device,
    )
    c_hat_val = np.asarray(ev["c_hat"], dtype=float)
    _, c_hat_train = predict_probs(model, Xt, mode, runner.device)
    mean, sd, _, _ = _z_stats(np.asarray(c_hat_train, dtype=float))
    z_hat = (c_hat_val - mean) / sd
    sub = tr_df.loc[val]
    arrays = {
        "z_hat": z_hat.astype(np.float64),
        "z_true": Cv.astype(np.float64),
        "y_true_idx": np.asarray(ytr[val], dtype=np.int64),
        "inner_fold": np.full(int(val.sum()), int(k), dtype=np.int64),
        "plate": np.asarray(sub["plate"].astype(str).tolist(), dtype=str),
        "well": np.asarray(sub["well"].astype(str).tolist(), dtype=str),
        "compound": np.asarray(sub["compound"].astype(str).tolist(), dtype=str),
    }
    meta = {
        "variant": variant,
        "lambda_ld": None if lam is None else float(lam[0]),
        "lambda_supcon": None if lam is None else float(lam[1]),
        "outer_fold": int(fold_id),
        "inner_fold": int(k),
        "seed": int(seed),
        "best_epoch": int(res.best_epoch),
        "val_loss": float(ev["loss"]),
        "val_macro_f1": float(ev["macro_f1"]),
        "n_train": int(trn.sum()),
        "n_val": int(val.sum()),
    }
    return arrays, meta


# --------------------------------------------------------------------------- #
# Part cache (resumable)
# --------------------------------------------------------------------------- #
def _part_stem(cache_dir: Path, variant: str, fold: int, seed: int, k: int) -> Path:
    return cache_dir / "parts" / f"f{fold}_k{k}_s{seed}_{variant}"


def _save_part(stem: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = stem.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as fh:
        np.savez(fh, **arrays)
    tmp_npz.replace(stem.with_suffix(".npz"))
    tmp_json = stem.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2))
    tmp_json.replace(stem.with_suffix(".json"))


def _load_part(stem: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    meta = json.loads(stem.with_suffix(".json").read_text())
    return arrays, meta


# --------------------------------------------------------------------------- #
# Pure aggregation helpers (unit-testable without training)
# --------------------------------------------------------------------------- #
def select_weights(
    mean_by_variant: dict[str, float],
    grid: tuple[tuple[float, float], ...] = PILOT_GRID,
) -> dict:
    """Pick the grid combo with highest mean inner-validation macro-F1.

    Tie-break: smaller weight sum, then smaller lambda_ld, then smaller lambda_supcon.
    """
    cands = []
    for ld, sc in grid:
        name = variant_name(ld, sc)
        if name not in mean_by_variant:
            continue
        cands.append((-float(mean_by_variant[name]), float(ld) + float(sc), float(ld), float(sc), name))
    if not cands:
        raise ValueError("no candidate variants present")
    cands.sort()
    _, _, ld, sc, name = cands[0]
    return {
        "variant": name,
        "lambda_ld": float(ld),
        "lambda_supcon": float(sc),
        "mean_val_macro_f1": float(mean_by_variant[name]),
        "ranking": [
            {"variant": c[4], "lambda_ld": c[2], "lambda_supcon": c[3], "mean_val_macro_f1": -c[0]}
            for c in cands
        ],
    }


def summarize_selection(metas: list[dict], grid: tuple[tuple[float, float], ...] = PILOT_GRID) -> dict:
    """Mean/SD of inner-validation macro-F1 and loss per variant, plus the selection."""
    variants = [REFERENCE_VARIANT] + list(grid_variants(grid))
    per_variant: dict[str, dict] = {}
    for v in variants:
        rows = [m for m in metas if m.get("variant") == v]
        if not rows:
            continue
        f1 = np.array([m["val_macro_f1"] for m in rows], dtype=float)
        loss = np.array([m["val_loss"] for m in rows], dtype=float)
        per_variant[v] = {
            "n_parts": int(len(rows)),
            "mean_val_macro_f1": float(np.nanmean(f1)),
            "sd_val_macro_f1": float(np.nanstd(f1)),
            "mean_val_loss": float(np.nanmean(loss)),
            "sd_val_loss": float(np.nanstd(loss)),
        }
    means = {v: q["mean_val_macro_f1"] for v, q in per_variant.items() if v != REFERENCE_VARIANT}
    selection = select_weights(means, grid)
    selection["reference_variant"] = REFERENCE_VARIANT
    selection["reference_mean_val_macro_f1"] = per_variant.get(REFERENCE_VARIANT, {}).get("mean_val_macro_f1")
    selection["delta_val_macro_f1_vs_reference"] = (
        selection["mean_val_macro_f1"] - selection["reference_mean_val_macro_f1"]
        if selection.get("reference_mean_val_macro_f1") is not None else None
    )
    return {"per_variant": per_variant, "selection": selection}


def inner_frames_from_parts(
    parts: dict[tuple[str, int, int, int], dict[str, np.ndarray]],
    variants: list[str],
    folds: list[int],
    seeds: list[int],
    inner_folds: int,
) -> dict[tuple[str, int, int], dict]:
    """Build per-(variant, seed, outer fold) residual frames and cross-fitted probe metrics.

    For each outer fold the three inner folds are the probe CV folds, so probe
    training and test residuals come from disjoint inner compound sets.
    """
    frames: dict[tuple[str, int, int], dict] = {}
    for v in variants:
        for s in seeds:
            for f in folds:
                z_hat, z_true, y, kfold, comp = [], [], [], [], []
                for k in range(inner_folds):
                    arr = parts[(v, f, s, k)]
                    z_hat.append(np.asarray(arr["z_hat"], dtype=float))
                    z_true.append(np.asarray(arr["z_true"], dtype=float))
                    y.append(np.asarray(arr["y_true_idx"], dtype=int))
                    kfold.append(np.asarray(arr["inner_fold"], dtype=int))
                    comp.append(np.asarray(arr["compound"]).astype(str))
                R = np.concatenate(z_hat, axis=0) - np.concatenate(z_true, axis=0)
                yy = np.concatenate(y, axis=0)
                kk = np.concatenate(kfold, axis=0)
                cc = np.concatenate(comp, axis=0)
                m = L.lambda_metrics(R, yy, kk)
                frames[(v, s, f)] = {
                    "resid": R, "y": yy, "fold": kk, "compound": cc,
                    "proba": m["probe_proba"],
                    "lambda_auroc": float(m["lambda_auroc"]),
                    "probe_macro_f1": float(m["probe_macro_f1"]),
                }
    return frames


def inner_lambda_summary(
    frames: dict[tuple[str, int, int], dict],
    variants: list[str],
    folds: list[int],
    seeds: list[int],
) -> dict:
    """Mean inner-fold Λ per variant: average over the outer folds, then over seeds."""
    out: dict[str, dict] = {}
    for v in variants:
        per_seed: dict[str, float] = {}
        per_fold_f1 = []
        per_fold_auc = []
        for s in seeds:
            aucs = [frames[(v, s, f)]["lambda_auroc"] for f in folds]
            f1s = [frames[(v, s, f)]["probe_macro_f1"] for f in folds]
            per_seed[str(int(s))] = float(np.mean(aucs))
            per_fold_auc.extend(float(a) for a in aucs)
            per_fold_f1.extend(float(a) for a in f1s)
        vals = np.array(list(per_seed.values()), dtype=float)
        out[v] = {
            "lambda_mean": float(np.mean(vals)) if len(vals) else float("nan"),
            "lambda_sd_seeds": float(np.std(vals)) if len(vals) else float("nan"),
            "per_seed": per_seed,
            "per_fold_mean_lambda": float(np.mean(per_fold_auc)) if per_fold_auc else float("nan"),
            "per_fold_sd_lambda": float(np.std(per_fold_auc)) if per_fold_auc else float("nan"),
            "probe_macro_f1_mean": float(np.mean(per_fold_f1)) if per_fold_f1 else float("nan"),
        }
    return out


def bootstrap_delta_inner(
    frames: dict[tuple[str, int, int], dict],
    variant_a: str,
    variant_b: str,
    folds: list[int],
    seeds: list[int],
    n_boot: int = 2000,
    seed: int = PILOT_BOOT_SEED,
    n_classes: int = L.N_CLASSES,
) -> dict:
    """Paired compound-cluster bootstrap of the inner-fold Λ difference.

    Resamples the compounds (same draws for both variants, seeds and folds) and
    recomputes the macro-AUROC from the cached cross-fitted probe probabilities
    (probes are **not** refitted per resample: descriptive pilot interval).
    """
    comps = sorted({
        str(c)
        for (v, s, f), fr in frames.items()
        if v in (variant_a, variant_b)
        for c in fr["compound"]
    })
    n_comp = len(comps)
    comp_index = {c: i for i, c in enumerate(comps)}
    choices = L.draw_cluster_bootstrap(n_comp, n_boot, seed=seed)
    counts = np.stack([np.bincount(ch, minlength=n_comp) for ch in choices], axis=0)  # (B, C)
    pre: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in (variant_a, variant_b):
        for s in seeds:
            for f in folds:
                fr = frames[(v, s, f)]
                ci = np.array([comp_index[str(c)] for c in fr["compound"]], dtype=int)
                pre[(v, s, f)] = (np.asarray(fr["y"], int), np.asarray(fr["proba"], float), ci)
    boots = {variant_a: np.full(n_boot, np.nan), variant_b: np.full(n_boot, np.nan)}
    for b in range(n_boot):
        w = counts[b]
        for v in (variant_a, variant_b):
            seed_vals = []
            for s in seeds:
                fold_vals = []
                for f in folds:
                    y, proba, ci = pre[(v, s, f)]
                    rw = w[ci]
                    if not rw.any():
                        continue
                    idx = np.repeat(np.arange(len(ci)), rw)
                    fold_vals.append(L.macro_auroc(y[idx], proba[idx], n_classes))
                if fold_vals:
                    seed_vals.append(float(np.nanmean(fold_vals)))
            if seed_vals:
                boots[v][b] = float(np.nanmean(seed_vals))
    delta = boots[variant_a] - boots[variant_b]
    return {
        "variant_a": variant_a,
        "variant_b": variant_b,
        "lambda_a_boot_mean": float(np.nanmean(boots[variant_a])),
        "lambda_a_ci95": L.quantile_ci(boots[variant_a]),
        "lambda_b_boot_mean": float(np.nanmean(boots[variant_b])),
        "lambda_b_ci95": L.quantile_ci(boots[variant_b]),
        "delta_boot_mean": float(np.nanmean(delta)),
        "delta_ci95": L.quantile_ci(delta),
        "n_boot": int(n_boot),
        "n_compounds": int(n_comp),
        "note": "paired compound-cluster bootstrap on cached cross-fitted probe probabilities (probes not refitted)",
    }


def paired_block_boot(diffs: list[float], n_boot: int = 2000, seed: int = PILOT_BOOT_SEED) -> dict:
    """Descriptive paired bootstrap over the inner (outer fold, inner fold, seed) blocks."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(d), size=(int(n_boot), len(d)))
    means = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": L.quantile_ci(means), "n": int(len(d))}


def apply_kill_criteria(delta_lambda: float, delta_macro_f1: float, *, tol: float = KILL_ACC_DROP) -> dict:
    """Pre-registered kill gate: continue only if inner Λ is reduced and accuracy is kept."""
    lambda_reduced = bool(np.isfinite(delta_lambda) and delta_lambda < 0.0)
    accuracy_ok = bool(np.isfinite(delta_macro_f1) and delta_macro_f1 >= -float(tol))
    reasons = []
    if not lambda_reduced:
        reasons.append("inner-fold Lambda not reduced vs vCBM")
    if not accuracy_ok:
        reasons.append(f"inner-fold macro-F1 drop > {tol} vs vCBM")
    return {
        "delta_lambda": float(delta_lambda),
        "delta_macro_f1": float(delta_macro_f1),
        "tol_macro_f1": float(tol),
        "lambda_reduced": lambda_reduced,
        "accuracy_ok": accuracy_ok,
        "continue_to_outer": bool(lambda_reduced and accuracy_ok),
        "reasons": reasons,
    }


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_pilot(
    runner: ProfileRunner,
    folds,
    seeds: list[int],
    cache_dir: Path,
    *,
    grid: tuple[tuple[float, float], ...] = PILOT_GRID,
    n_boot: int = 2000,
    force: bool = False,
    log=print,
) -> dict:
    """Fit the inner-CV pilot (cached per part) and return the pre-registered summary."""
    from ..cli.common import model_cfg_for  # local import avoids a CLI import cycle

    table = runner.table
    df = table.df
    X = table.features()
    C = table.concepts()
    y = table.y
    pgcbm_cfg = model_cfg_for(runner.cfg, "PG-CBM")
    cache_dir = Path(cache_dir)
    inner_folds = int(runner.inner_folds)

    fold_ids = [int(f.fold_id) for f in folds]
    seeds = [int(s) for s in seeds]
    metas: list[dict] = []
    parts: dict[tuple[str, int, int, int], dict[str, np.ndarray]] = {}

    for fold in folds:
        tr = np.asarray(fold.train_mask, dtype=bool)
        Xtr_raw, Ctr_raw, ytr = X[tr], C[tr], y[tr]
        tr_df = df.loc[tr].reset_index(drop=True)
        inner = make_inner_compound_folds(
            tr_df, np.ones(len(tr_df), dtype=bool), n_folds=inner_folds,
            seed=inner_seed(fold.fold_id),
        )
        comp_tr = tr_df["compound"].astype(str).to_numpy()
        for seed in seeds:
            for variant, lam in [(REFERENCE_VARIANT, None)] + [
                (variant_name(ld, sc), (float(ld), float(sc))) for ld, sc in grid
            ]:
                for k in range(inner_folds):
                    stem = _part_stem(cache_dir, variant, fold.fold_id, seed, k)
                    if (not force) and stem.with_suffix(".npz").exists() and stem.with_suffix(".json").exists():
                        arrays, meta = _load_part(stem)
                    else:
                        arrays, meta = _fit_inner_part(
                            runner, pgcbm_cfg, variant, lam, int(fold.fold_id), seed, k,
                            Xtr_raw, Ctr_raw, ytr, tr_df, comp_tr, inner,
                        )
                        _save_part(stem, arrays, meta)
                        log(
                            f"[pilot] {variant} outer={fold.fold_id} inner={k} seed={seed} "
                            f"macro_f1={meta['val_macro_f1']:.4f} loss={meta['val_loss']:.4f} "
                            f"best_epoch={meta['best_epoch']}"
                        )
                    metas.append(meta)
                    parts[(variant, int(fold.fold_id), seed, k)] = arrays

    variants = [REFERENCE_VARIANT] + list(grid_variants(grid))
    sel = summarize_selection(metas, grid)
    selected = sel["selection"]["variant"]
    frames = inner_frames_from_parts(parts, variants, fold_ids, seeds, inner_folds)
    lam_summary = inner_lambda_summary(frames, variants, fold_ids, seeds)

    # Paired inner-fold macro-F1 difference (selected minus reference) over blocks.
    f1_lookup = {
        (m["variant"], int(m["outer_fold"]), int(m["seed"]), int(m["inner_fold"])): float(m["val_macro_f1"])
        for m in metas
    }
    diffs = [
        f1_lookup[(selected, f, s, k)] - f1_lookup[(REFERENCE_VARIANT, f, s, k)]
        for f in fold_ids for s in seeds for k in range(inner_folds)
    ]
    f1_paired = paired_block_boot(diffs, n_boot=n_boot)

    boot = bootstrap_delta_inner(frames, selected, REFERENCE_VARIANT, fold_ids, seeds, n_boot=n_boot)
    delta_lambda = lam_summary[selected]["lambda_mean"] - lam_summary[REFERENCE_VARIANT]["lambda_mean"]
    kill = apply_kill_criteria(delta_lambda, f1_paired["mean"])

    return {
        "protocol": {
            "grid": [[float(ld), float(sc)] for ld, sc in grid],
            "reference_variant": REFERENCE_VARIANT,
            "kill_acc_drop_macro_f1": KILL_ACC_DROP,
            "n_boot": int(n_boot),
            "boot_seed": PILOT_BOOT_SEED,
            "outer_folds": fold_ids,
            "seeds": seeds,
            "inner_folds": inner_folds,
            "n_parts": int(len(metas)),
            "note": "inner CV strictly inside outer training folds; no outer test well used",
        },
        "selection": sel["selection"],
        "inner_validation": sel["per_variant"],
        "inner_lambda": lam_summary,
        "inner_lambda_delta": {
            "selected_minus_reference_point": float(delta_lambda),
            **boot,
        },
        "inner_macro_f1_delta": {
            "selected_variant": selected,
            "reference_variant": REFERENCE_VARIANT,
            **f1_paired,
        },
        "kill_criteria": kill,
    }
