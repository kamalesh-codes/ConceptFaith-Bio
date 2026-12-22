"""Image-level test-time stain-intensity and illumination robustness (H5).

Conditions (pre-registered, protocol section 6.6.3):

``clean``          unmodified test fields
``jitter``         per-channel multiplicative log-uniform factors in
                   [jitter_low, jitter_high], independent per channel/field,
                   ``n_jitter_draws`` draws
``illumination``   additive linear horizontal gradient spanning
                   ``illumination_fraction`` of each channel's training
                   dynamic range (p99 - p01), mean-centred
``both``           jitter and illumination together (same number of draws)

No tuning on perturbed data: checkpoints and normalisation statistics are the
frozen training-fold artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..constants import DMSO
from ..eval.metrics import fast_metrics
from ..models.cnn import build_bbcnn
from ..training.checkpoint import load_torch
from ..training.cnn_loop import _softmax, aggregate_well_logits_np
from ..training.loop import _load_state_dict, _unwrap


@dataclass
class RobustnessSettings:
    jitter_low: float = 0.85
    jitter_high: float = 1.15
    n_jitter_draws: int = 5
    illumination_fraction: float = 0.20
    seed: int = 20261221
    batch_size: int = 64
    amp: bool = True


def condition_draws(condition: str, settings: RobustnessSettings) -> int:
    if condition in ("clean", "illumination"):
        return 1
    if condition in ("jitter", "both"):
        return int(settings.n_jitter_draws)
    raise ValueError(f"unknown robustness condition: {condition!r}")


def _jitter_factors(cache_indices: np.ndarray, draw: int, settings: RobustnessSettings) -> np.ndarray:
    factors = np.empty((len(cache_indices), 3), dtype=np.float64)
    lo, hi = np.log(settings.jitter_low), np.log(settings.jitter_high)
    for b, ci in enumerate(cache_indices):
        rng = np.random.default_rng(int(settings.seed) + 100003 * int(draw) + int(ci))
        factors[b] = np.exp(rng.uniform(lo, hi, size=3))
    return factors


def perturb_batch(
    raw: np.ndarray,
    cache_indices: np.ndarray,
    draw: int,
    condition: str,
    stats: Any,
    settings: RobustnessSettings,
) -> np.ndarray:
    """Apply a test-time perturbation to a ``(B, 3, H, W)`` [0, 1] float array."""
    x = np.asarray(raw, dtype=np.float32).copy()
    if condition in ("clean",):
        return x
    use_jitter = condition in ("jitter", "both")
    use_illum = condition in ("illumination", "both")
    if use_jitter:
        fac = _jitter_factors(cache_indices, draw, settings).astype(np.float32)
        x *= fac[:, :, None, None]
    if use_illum:
        p01 = np.asarray(getattr(stats, "p01", [0.0, 0.0, 0.0]), dtype=np.float32)
        p99 = np.asarray(getattr(stats, "p99", [1.0, 1.0, 1.0]), dtype=np.float32)
        dyn = np.maximum(p99 - p01, 1e-6)
        w = x.shape[-1]
        ramp = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, None, None, :]
        grad = ramp * (float(settings.illumination_fraction) * dyn)[None, :, None, None]
        x = x + grad
    return np.clip(x, 0.0, 1.0)


@torch.no_grad()
def predict_well_probs(
    model: torch.nn.Module,
    cache_path: str,
    field_indices: np.ndarray,
    field_well: np.ndarray,
    n_wells: int,
    stats: Any,
    condition: str,
    draw: int,
    settings: RobustnessSettings,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (well_logits, well_probs) for one condition/draw."""
    net = _unwrap(model)
    net.eval()
    mm = np.load(str(cache_path), mmap_mode="r")
    field_indices = np.asarray(field_indices, dtype=np.int64)
    logits_all = []
    mean = np.asarray(stats.mean, dtype=np.float32)
    std = np.asarray(stats.std, dtype=np.float32)
    for start in range(0, len(field_indices), settings.batch_size):
        idx = field_indices[start : start + settings.batch_size]
        raw = np.asarray(mm[idx], dtype=np.float32) / 65535.0
        x = perturb_batch(raw, idx, draw, condition, stats, settings)
        x = (x - mean[None, :, None, None]) / std[None, :, None, None]
        xt = torch.from_numpy(x)
        if device.type == "cuda" and settings.amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = net(xt.to(device))
        else:
            logits = net(xt.to(device))
        logits_all.append(logits.float().cpu().numpy())
    field_logits = np.concatenate(logits_all, axis=0) if logits_all else np.zeros((0, 2), dtype=np.float32)
    well_logits = aggregate_well_logits_np(field_logits, np.asarray(field_well, dtype=np.int64), n_wells)
    return well_logits.astype(np.float64), _softmax(well_logits.astype(np.float64))


def metrics_from_well_probs(
    probs: np.ndarray,
    y_idx: np.ndarray,
    moa: np.ndarray,
    classes: list[str],
) -> dict:
    """Standard metric set: treated 12-class macro-F1/acc + all-well 13-class."""
    n = len(classes)
    dmso_index = classes.index(DMSO) if DMSO in classes else None
    p13 = np.argmax(probs, axis=1)
    p_12 = probs.copy()
    if dmso_index is not None:
        p_12[:, dmso_index] = -np.inf
    p12 = np.argmax(p_12, axis=1)
    treated = np.asarray(moa) != DMSO
    labels12 = [i for i, c in enumerate(classes) if c != DMSO]
    out = {"n_wells": int(len(y_idx)), "n_treated": int(treated.sum())}
    if treated.any():
        mf1, acc, bacc = fast_metrics(y_idx[treated], p12[treated], n, labels12)
        out.update({"macro_f1_12": mf1, "accuracy_12": acc, "balanced_accuracy_12": bacc})
    else:
        out.update({"macro_f1_12": float("nan"), "accuracy_12": float("nan"), "balanced_accuracy_12": float("nan")})
    mf1_13, acc_13, bacc_13 = fast_metrics(y_idx, p13, n, list(range(n)))
    out.update({"macro_f1_13": mf1_13, "accuracy_13": acc_13, "balanced_accuracy_13": bacc_13})
    return out


def cluster_bootstrap_draws(
    probs_list: list[np.ndarray],
    y_idx: np.ndarray,
    moa: np.ndarray,
    compound: np.ndarray,
    classes: list[str],
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict:
    """Compound-cluster bootstrap CI of metrics averaged over draws.

    For each bootstrap replicate, compounds are resampled with replacement and
    metrics are computed on the concatenated wells; for multi-draw conditions
    the replicate statistic is the mean over draws.
    """
    comps = np.array(sorted(set(compound.tolist())))
    idx_by = {c: np.where(compound == c)[0] for c in comps}
    keys = ["macro_f1_12", "accuracy_12", "balanced_accuracy_12", "macro_f1_13", "accuracy_13"]
    rng = np.random.default_rng(int(seed))
    vals = {k: np.empty(n_boot, dtype=float) for k in keys}
    for b in range(n_boot):
        picks = rng.integers(0, len(comps), size=len(comps))
        idx = np.concatenate([idx_by[comps[j]] for j in picks])
        per_draw = [metrics_from_well_probs(p[idx], y_idx[idx], moa[idx], classes) for p in probs_list]
        for k in keys:
            vals[k][b] = float(np.mean([m[k] for m in per_draw]))
    out = {}
    for k in keys:
        lo, hi = np.percentile(vals[k], [2.5, 97.5])
        out[k] = {"ci_low": float(lo), "ci_high": float(hi)}
    return out


def load_cnn_for_eval(ckpt_path: str, device: torch.device):
    payload = load_torch(ckpt_path, map_location=device)
    classes = list(payload["classes"])
    model = build_bbcnn(len(classes), pretrained=False, dropout=0.0)
    _load_state_dict(model, payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


def robustness_for_seed(
    classes: list[str],
    cache_path: str,
    folds_data: list[dict],
    settings: RobustnessSettings,
    device: torch.device,
    conditions: list[str],
    n_boot: int = 2000,
    seed_tag: int = 0,
) -> dict:
    """Evaluate all conditions for one seed across folds.

    Each item of ``folds_data`` must carry that fold/seed's frozen training
    artifacts: ``model``, ``stats``, ``fields`` (cache indices), ``field_well``
    (well id per field), ``y_idx``, ``moa``, ``compound``.
    """
    out: dict[str, Any] = {"seeds": seed_tag, "conditions": {}}
    for condition in conditions:
        draws = condition_draws(condition, settings)
        per_draw_metrics = []
        draw_probs = []
        for draw in range(draws):
            probs_parts = []
            y_parts, moa_parts, comp_parts, fold_parts = [], [], [], []
            for fi, fd in enumerate(folds_data):
                _, wprobs = predict_well_probs(
                    fd["model"], cache_path, fd["fields"], fd["field_well"], len(fd["y_idx"]),
                    fd["stats"], condition, draw, settings, device,
                )
                m = metrics_from_well_probs(wprobs, fd["y_idx"], fd["moa"], classes)
                probs_parts.append(wprobs)
                y_parts.append(fd["y_idx"])
                moa_parts.append(fd["moa"])
                comp_parts.append(fd["compound"])
                fold_parts.append(np.full(len(fd["y_idx"]), fi))
                per_draw_metrics.append({"draw": draw, "fold": fi, **m})
            probs_cat = np.vstack(probs_parts) if probs_parts else np.zeros((0, len(classes)))
            y_cat = np.concatenate(y_parts) if y_parts else np.zeros(0, dtype=int)
            moa_cat = np.concatenate(moa_parts) if moa_parts else np.array([], dtype=object)
            comp_cat = np.concatenate(comp_parts) if comp_parts else np.array([], dtype=object)
            draw_probs.append((probs_cat, y_cat, moa_cat, comp_cat, np.concatenate(fold_parts) if fold_parts else np.zeros(0, dtype=int)))
        # Primary pooled metrics: mean over draws
        pooled_per_draw = [metrics_from_well_probs(dp[0], dp[1], dp[2], classes) for dp in draw_probs]
        mean_metrics = {
            k: float(np.nanmean([m[k] for m in pooled_per_draw])) for k in pooled_per_draw[0]
            if k in ("macro_f1_12", "accuracy_12", "balanced_accuracy_12", "macro_f1_13", "accuracy_13")
        }
        sd_metrics = {
            k: float(np.nanstd([m[k] for m in pooled_per_draw], ddof=1)) if len(pooled_per_draw) > 1 else 0.0
            for k in mean_metrics
        }
        boot = cluster_bootstrap_draws(
            [dp[0] for dp in draw_probs], draw_probs[0][1], draw_probs[0][2], draw_probs[0][3],
            classes, n_boot=n_boot, seed=settings.seed + 17 * seed_tag,
        )
        res = {
            "condition": condition,
            "n_draws": draws,
            "n_wells": int(len(draw_probs[0][1])),
            "n_treated": int((draw_probs[0][2] != DMSO).sum()),
            **mean_metrics,
            "draw_sd": sd_metrics,
            "bootstrap_seed0_primary": boot,
            "per_draw_pooled": pooled_per_draw,
            "per_fold_draw0": per_draw_metrics[: len(folds_data)],
            "jitter": {
                "low": settings.jitter_low, "high": settings.jitter_high, "draws": settings.n_jitter_draws,
            } if condition in ("jitter", "both") else None,
            "illumination_fraction": settings.illumination_fraction if condition in ("illumination", "both") else None,
        }
        out["conditions"][condition] = res
    return out
