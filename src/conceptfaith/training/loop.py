"""Device-agnostic, DDP-compatible training loop for profile tensors.

Supports five objective modes:

``bb``      task cross-entropy only (BB-MLP)
``vcbm``    task CE + concept MSE (vanilla CBM)
``encoder`` concept MSE only (stage-1 encoder of mCBM)
``ibcbm``   task CE + concept MSE + beta * KL (information-bottleneck CBM)
``pgcbm``   task CE + concept MSE + lambda_ld * residual label-dependence penalty
            + lambda_supcon * cross-compound MoA SupCon (perturbation-grounded CBM, protocol v2.0)

Every rank runs the same deterministic validation (profile validation sets are
tiny), so early-stopping decisions stay in sync without extra collectives.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from ..dist import DistInfo, autocast, make_grad_scaler
from ..seeding import set_seed
from .checkpoint import capture_rng_state, restore_rng_state

TORCH_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def progress_enabled(progress: bool | None = None) -> bool:
    """Whether to draw tqdm progress bars (``None`` = auto: env var or tty)."""
    if progress is not None:
        return bool(progress)
    value = os.environ.get("CONCEPTFAITH_PROGRESS", "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    if "unittest" in sys.modules:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # pragma: no cover
        return False


def make_progress(iterable, desc: str, enabled: bool, initial: int = 0,
                  total: int | None = None, leave: bool = False):
    """Wrap ``iterable`` in a tqdm bar when enabled; falls back to ``iterable``."""
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:  # pragma: no cover - tqdm is a required dependency
        return iterable
    try:
        tty = bool(sys.stderr.isatty())
    except Exception:  # pragma: no cover
        tty = False
    return tqdm(
        iterable, desc=desc, total=total, initial=initial, leave=leave,
        dynamic_ncols=True, mininterval=(0.2 if tty else 2.0),
    )


@dataclass
class TrainSettings:
    mode: str = "bb"
    max_epochs: int = 200
    patience: int = 25
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    beta: float = 0.0
    concept_weight: float = 1.0
    class_weight: np.ndarray | None = None
    metric: str = "ce"  # ce | macro_f1 | mse
    amp: bool = True
    grad_clip: float | None = 5.0
    dmso_index: int | None = None
    eval_labels: list[int] | None = None
    deterministic: bool = True
    #: CPU thread cap for the tiny profile tensors. Fixed so that runs are
    #: reproducible across machines (multi-threaded reductions are otherwise
    #: order-dependent); ``None`` leaves torch's default.
    num_threads: int | None = 4
    # PG-CBM objective terms (protocol v2.0). All default to inactive so every
    # existing mode behaves exactly as before.
    lambda_ld: float = 0.0
    lambda_supcon: float = 0.0
    supcon_temp: float = 0.1
    ld_surrogate: str = "class_mean"  # class_mean (primary) | hsic (ablation)
    shuffle_supcon_labels: bool = False  # ablation control (never in the primary model)


@dataclass
class TrainResult:
    best_epoch: int
    best_metric: float
    trace: list[dict] = field(default_factory=list)


class _ProfileDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor | None, c: torch.Tensor | None):
        self.X = X
        self.y = y
        self.c = c

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        y = torch.tensor(-1, dtype=torch.long) if self.y is None else self.y[i]
        c = torch.zeros(1) if self.c is None else self.c[i]
        # The row index lets callers look up per-well groups (compound ids) for the
        # PG-CBM objective without changing the dataset contract for other modes.
        return self.X[i], y, c, i


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _class_weight_tensor(settings: TrainSettings, device: torch.device) -> torch.Tensor | None:
    if settings.class_weight is None:
        return None
    return torch.tensor(np.asarray(settings.class_weight, dtype=np.float32), device=device)


def _macro_f1(probs: np.ndarray, y: np.ndarray, dmso_index: int | None, eval_labels: list[int] | None) -> float:
    from sklearn.metrics import f1_score

    pred = np.argmax(probs, axis=1)
    if dmso_index is not None:
        p = probs.copy()
        p[:, dmso_index] = -np.inf
        pred = np.argmax(p, axis=1)
    labels = eval_labels if eval_labels is not None else sorted(set(y.tolist()) | set(pred.tolist()))
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def _treated_mask(yb: torch.Tensor, dmso_index: int | None) -> torch.Tensor:
    """Boolean mask of treated (non-DMSO) rows in a batch."""
    if dmso_index is None:
        return torch.ones_like(yb, dtype=torch.bool)
    return yb != int(dmso_index)


def _residual_class_mean_penalty(resid: torch.Tensor, yb: torch.Tensor, mask: torch.Tensor,
                                 eps: float = 1e-8) -> torch.Tensor:
    """PG-CBM LD term (pre-registered primary surrogate, protocol v2.0 §3.1).

    ``P = sum_j (n_j/n) ||mu_j - mu||^2 / ((1/n) sum_i ||r_i - mu||^2 + eps)`` over the
    treated rows of the batch (``r = c_hat - c_true``), i.e. the between-/total-class
    residual variance ratio (differentiable analogue of the S2 `frac_between`).
    Returns 0 for batches with <2 treated rows, <2 MoA classes, or zero residual variance.
    """
    r, y = resid[mask], yb[mask]
    zero = resid.new_zeros(())
    if r.shape[0] < 2:
        return zero
    n_cls = int(y.max().item()) + 1
    onehot = torch.zeros((r.shape[0], n_cls), dtype=r.dtype, device=r.device)
    onehot.scatter_(1, y[:, None], 1.0)
    counts = onehot.sum(0)
    if int((counts > 0).sum().item()) < 2:
        return zero
    mu = r.mean(0)
    means = (onehot.T @ r) / counts.clamp_min(1.0)[:, None]
    weights = counts / counts.sum()
    between = (weights * ((means - mu) ** 2).sum(1)).sum()
    total = ((r - mu) ** 2).sum(1).mean()
    if float(total.detach()) <= 1e-12:
        return zero
    return between / (total + eps)


def _residual_hsic(resid: torch.Tensor, yb: torch.Tensor, mask: torch.Tensor,
                   eps: float = 1e-8) -> torch.Tensor:
    """PG-CBM LD ablation surrogate: normalised HSIC between centred residuals and one-hot MoA.

    Linear-kernel HSIC ratio ``||R^T Y||_F^2 / sqrt(||R^T R||_F^2 ||Y^T Y||_F^2)`` with
    column-centred R, Y (bounded in [0, 1], batch-size invariant). Returns 0 for degenerate batches.
    """
    r, y = resid[mask], yb[mask]
    zero = resid.new_zeros(())
    n = r.shape[0]
    if n < 2:
        return zero
    r = r - r.mean(0, keepdim=True)
    n_cls = int(y.max().item()) + 1
    Y = torch.zeros((n, n_cls), dtype=r.dtype, device=r.device)
    Y.scatter_(1, y[:, None], 1.0)
    Y = Y - Y.mean(0, keepdim=True)
    num = (r.T @ Y).pow(2).sum()
    den = torch.sqrt((r.T @ r).pow(2).sum() * (Y.T @ Y).pow(2).sum())
    if float(den.detach()) <= eps:
        return zero
    return num / (den + eps)


def _supcon_cross_compound(emb: torch.Tensor, yb: torch.Tensor, comp: torch.Tensor,
                           mask: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """PG-CBM SC term: cross-compound supervised contrastive loss over MoA (protocol v2.0 §3.2).

    Treated rows of the batch only. Positive pairs: same MoA, different compound;
    negatives: different MoA; same-row and same-compound same-MoA replicates are excluded
    from both numerator and denominator. Cosine similarity on L2-normalised embeddings,
    temperature ``temp``; rows with no positives contribute 0 (mean over treated rows).
    """
    z = emb[mask].float()
    y = yb[mask]
    c = comp[mask]
    zero = emb.new_zeros(())
    n = z.shape[0]
    if n < 2:
        return zero
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = torch.nn.functional.normalize(z, dim=1, eps=1e-8)
        sim = (z @ z.T) / float(temp)
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        same_y = y[:, None] == y[None, :]
        same_c = c[:, None] == c[None, :]
        excluded = eye | (same_y & same_c)
        pos = same_y & (~same_c) & (~eye)
        pos_counts = pos.sum(1)
        if int((pos_counts > 0).sum().item()) == 0:
            return zero
        masked = sim.masked_fill(excluded, -1e4)
        lse = torch.logsumexp(masked, dim=1)
        log_prob = sim - lse[:, None]
        row_loss = -(log_prob * pos.float()).sum(1) / pos_counts.clamp_min(1).float()
        row_loss = torch.where(pos_counts > 0, row_loss, torch.zeros_like(row_loss))
        return row_loss.mean()


def _forward_loss(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    cb: torch.Tensor,
    settings: TrainSettings,
    ce: nn.Module,
    mse: nn.Module,
    comp_b: torch.Tensor | None = None,
    sc_labels_b: torch.Tensor | None = None,
    diag: dict | None = None,
) -> torch.Tensor:
    """Training loss. ``diag`` (optional) is filled with detached scalar diagnostics
    (raw loss components) without changing the returned loss or gradients."""
    mode = settings.mode
    if mode == "bb":
        return ce(model(xb), yb)
    if mode in ("vcbm", "mcbm"):
        logits, c_hat = model(xb)
        return ce(logits, yb) + settings.concept_weight * mse(c_hat, cb)
    if mode == "encoder":
        return mse(model.concepts(xb), cb)
    if mode == "ibcbm":
        logits, z, mu, logvar = model(xb)
        kl = 0.5 * torch.mean(torch.sum(mu**2 + logvar.exp() - 1.0 - logvar, dim=1))
        return ce(logits, yb) + settings.concept_weight * mse(z, cb) + settings.beta * kl
    if mode == "pgcbm":
        logits, c_hat = model(xb)
        task = ce(logits, yb)
        concept = mse(c_hat, cb)
        loss = task + settings.concept_weight * concept
        if diag is not None:
            diag["train_ce"] = float(task.detach())
            diag["train_concept_mse"] = float(concept.detach())
        mask = _treated_mask(yb, settings.dmso_index)
        pen = None
        if settings.lambda_ld > 0:
            resid = c_hat - cb
            if str(settings.ld_surrogate).lower() == "hsic":
                pen = _residual_hsic(resid, yb, mask)
            else:
                pen = _residual_class_mean_penalty(resid, yb, mask)
            loss = loss + settings.lambda_ld * pen
        elif diag is not None:
            # Diagnostic only: raw penalty value when the term is switched off (ablations).
            with torch.no_grad():
                resid = (c_hat - cb).detach()
                if str(settings.ld_surrogate).lower() == "hsic":
                    pen = _residual_hsic(resid, yb, mask)
                else:
                    pen = _residual_class_mean_penalty(resid, yb, mask)
        if diag is not None and pen is not None:
            diag["train_ld_penalty"] = float(pen.detach())
        sc = None
        if settings.lambda_supcon > 0:
            if comp_b is None:
                raise ValueError("pgcbm mode with lambda_supcon > 0 requires compound ids per row")
            y_sc = yb if sc_labels_b is None else sc_labels_b
            sc = _supcon_cross_compound(
                c_hat, y_sc, comp_b, mask, temp=settings.supcon_temp,
            )
            loss = loss + settings.lambda_supcon * sc
        elif diag is not None and comp_b is not None:
            with torch.no_grad():
                y_sc = yb if sc_labels_b is None else sc_labels_b
                sc = _supcon_cross_compound(
                    c_hat.detach(), y_sc, comp_b, mask, temp=settings.supcon_temp,
                )
        if diag is not None and sc is not None:
            diag["train_sc_loss"] = float(sc.detach())
        return loss
    raise ValueError(f"unknown training mode: {mode!r}")


@torch.no_grad()
def evaluate_net(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor | None,
    c: torch.Tensor | None,
    settings: TrainSettings,
    device: torch.device,
    batch_size: int = 512,
) -> dict:
    net = _unwrap(model)
    net.eval()
    ce = nn.CrossEntropyLoss(weight=_class_weight_tensor(settings, device), reduction="mean")
    mse = nn.MSELoss(reduction="mean")
    n = len(X)
    total_loss = 0.0
    task_total = 0.0
    concept_total = 0.0
    seen = 0
    probs_all: list[np.ndarray] = []
    chat_all: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        xb = X[start : start + batch_size].to(device)
        with autocast(device, enabled=settings.amp):
            if settings.mode == "bb":
                logits = net(xb)
                loss = ce(logits, y[start : start + batch_size].to(device)) if y is not None else torch.zeros(())
            elif settings.mode in ("vcbm", "mcbm", "pgcbm"):
                logits, c_hat = net(xb)
                # Validation loss for PG-CBM is the vCBM objective (early stopping rule
                # unchanged from vCBM; protocol v2.0 §2).
                task_val = ce(logits, y[start : start + batch_size].to(device))
                concept_val = mse(c_hat, c[start : start + batch_size].to(device))
                loss = task_val + settings.concept_weight * concept_val
                task_total += float(task_val.item()) * len(xb)
                concept_total += float(concept_val.item()) * len(xb)
            elif settings.mode == "encoder":
                c_hat = net.concepts(xb)
                loss = mse(c_hat, c[start : start + batch_size].to(device))
                logits = None
            elif settings.mode == "ibcbm":
                logits, z, mu, logvar = net(xb)
                c_hat = z
                kl = 0.5 * torch.mean(torch.sum(mu**2 + logvar.exp() - 1.0 - logvar, dim=1))
                loss = (
                    ce(logits, y[start : start + batch_size].to(device))
                    + settings.concept_weight * mse(z, c[start : start + batch_size].to(device))
                    + settings.beta * kl
                )
            else:
                raise ValueError(settings.mode)
        batch_n = len(xb)
        total_loss += float(loss.item()) * batch_n
        seen += batch_n
        if logits is not None:
            probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if settings.mode in ("vcbm", "mcbm", "pgcbm", "encoder", "ibcbm"):
            chat_all.append(c_hat.float().cpu().numpy())
    out: dict = {"loss": total_loss / max(seen, 1)}
    if settings.mode in ("vcbm", "mcbm", "pgcbm"):
        out["val_ce"] = task_total / max(seen, 1)
        out["val_concept_mse"] = concept_total / max(seen, 1)
    probs = np.concatenate(probs_all, axis=0) if probs_all else None
    if probs is not None and y is not None:
        out["probs"] = probs
        out["macro_f1"] = _macro_f1(probs, y.cpu().numpy(), settings.dmso_index, settings.eval_labels)
    if chat_all:
        out["c_hat"] = np.concatenate(chat_all, axis=0)
    return out


def _metric_value(metrics: dict, settings: TrainSettings) -> float:
    if settings.metric == "macro_f1":
        return float(metrics.get("macro_f1", -1.0))
    if settings.metric == "mse":
        return float(metrics["loss"])
    return float(metrics["loss"])


def _sampler(n: int, info: DistInfo, seed: int, epoch: int, shuffle: bool) -> DistributedSampler:
    sampler = DistributedSampler(
        range(n),  # type: ignore[arg-type]
        num_replicas=info.world_size,
        rank=info.rank,
        shuffle=shuffle,
        drop_last=(info.world_size > 1),
        seed=seed,
    )
    sampler.set_epoch(epoch)
    return sampler


def _state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in _unwrap(model).state_dict().items()}


def _load_state_dict(model: nn.Module, state: dict) -> None:
    target = _unwrap(model)
    if state and next(iter(state)).startswith("module."):
        state = {k[len("module.") :]: v for k, v in state.items()}
    target.load_state_dict(state)


def _maybe_ddp(model: nn.Module, device: torch.device, info: DistInfo) -> nn.Module:
    if not info.is_distributed:
        return model
    ids = [device.index] if device.type == "cuda" else None
    return nn.parallel.DistributedDataParallel(model, device_ids=ids)


def _tensor(X: np.ndarray, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(X), dtype=dtype)


def _compound_codes(compound_train: np.ndarray | None, n: int) -> torch.Tensor | None:
    """Integer-compound codes aligned with the training rows (PG-CBM SC grouping)."""
    if compound_train is None:
        return None
    arr = np.asarray(compound_train).astype(str)
    if len(arr) != n:
        raise ValueError(f"compound_train length {len(arr)} != number of training rows {n}")
    _, codes = np.unique(arr, return_inverse=True)
    return torch.as_tensor(codes, dtype=torch.long)


def train_net(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray | None,
    c_train: np.ndarray | None,
    X_val: np.ndarray,
    y_val: np.ndarray | None,
    c_val: np.ndarray | None,
    settings: TrainSettings,
    seed: int,
    device: torch.device,
    dist_info: DistInfo | None = None,
    checkpoint=None,
    log_fn: Callable[[int, dict], None] | None = None,
    compound_train: np.ndarray | None = None,
    desc: str | None = None,
    progress: bool | None = None,
) -> TrainResult:
    info = dist_info or DistInfo()
    set_seed(seed, deterministic=settings.deterministic)
    if settings.num_threads:
        torch.set_num_threads(int(settings.num_threads))
    model = model.to(device)
    model = _maybe_ddp(model, device, info)

    Xtr = _tensor(X_train)
    ytr = None if y_train is None else torch.as_tensor(y_train, dtype=torch.long)
    ctr = None if c_train is None else _tensor(c_train)
    comp_t = _compound_codes(compound_train, len(Xtr))
    Xva = _tensor(X_val)
    yva = None if y_val is None else torch.as_tensor(y_val, dtype=torch.long)
    cva = None if c_val is None else _tensor(c_val)

    ds = _ProfileDataset(Xtr, ytr, ctr)
    optimizer = torch.optim.AdamW(_unwrap(model).parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    scaler = make_grad_scaler(settings.amp and device.type == "cuda")
    ce = nn.CrossEntropyLoss(weight=_class_weight_tensor(settings, device))
    mse = nn.MSELoss()

    start_epoch = 1
    best = -math.inf if settings.metric == "macro_f1" else math.inf
    best_state = None
    best_epoch = 0
    bad = 0
    trace: list[dict] = []

    if checkpoint is not None and checkpoint.exists():
        payload = checkpoint.load(map_location=device)
        if payload is not None:
            _load_state_dict(model, payload["model_state"])
            optimizer.load_state_dict(payload["optimizer"])
            if payload.get("scaler") is not None:
                scaler.load_state_dict(payload["scaler"])
            start_epoch = int(payload.get("epoch", 0)) + 1
            best = float(payload.get("best", best))
            best_epoch = int(payload.get("best_epoch", 0))
            bad = int(payload.get("bad", 0))
            trace = list(payload.get("trace", []))
            restore_rng_state(payload.get("rng"))

    show_progress = progress_enabled(progress)
    bar = make_progress(
        range(start_epoch, settings.max_epochs + 1), desc=desc or "train",
        enabled=show_progress, initial=max(0, start_epoch - 1), total=settings.max_epochs,
    )
    for epoch in bar:
        sampler = _sampler(len(ds), info, seed, epoch, shuffle=True)
        loader = DataLoader(
            ds,
            batch_size=settings.batch_size,
            sampler=sampler,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        model.train()
        running = 0.0
        seen = 0
        diag_sums: dict[str, float] = {}
        y_sc_epoch = None
        if settings.mode == "pgcbm" and settings.shuffle_supcon_labels and ytr is not None:
            # Ablation control: permute the labels used by the SC term only, once per
            # epoch, with an epoch-local generator so resume from a checkpoint is exact.
            g = torch.Generator().manual_seed(int(seed) * 100003 + epoch)
            y_sc_epoch = ytr[torch.randperm(len(ytr), generator=g)]
        for xb, yb, cb, bidx in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            cb = cb.to(device, non_blocking=True)
            comp_b = None if comp_t is None else comp_t[bidx].to(device, non_blocking=True)
            sc_b = None if y_sc_epoch is None else y_sc_epoch[bidx].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            diag = {} if settings.mode == "pgcbm" else None
            with autocast(device, enabled=settings.amp):
                loss = _forward_loss(model, xb, yb, cb, settings, ce, mse, comp_b, sc_b, diag=diag)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if settings.grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(_unwrap(model).parameters(), settings.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if settings.grad_clip:
                    nn.utils.clip_grad_norm_(_unwrap(model).parameters(), settings.grad_clip)
                optimizer.step()
            running += float(loss.item()) * len(xb)
            seen += len(xb)
            if diag:
                for name, val in diag.items():
                    diag_sums[name] = diag_sums.get(name, 0.0) + float(val) * len(xb)

        metrics = evaluate_net(model, Xva, yva, cva, settings, device)
        train_loss = running / max(seen, 1)
        value = _metric_value(metrics, settings)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": metrics["loss"], "val_metric": value}
        if "macro_f1" in metrics:
            record["val_macro_f1"] = metrics["macro_f1"]
        if "val_ce" in metrics:
            record["val_ce"] = metrics["val_ce"]
        if "val_concept_mse" in metrics:
            record["val_concept_mse"] = metrics["val_concept_mse"]
        for name, total in diag_sums.items():
            record[name] = total / max(seen, 1)
        trace.append(record)
        if log_fn is not None:
            log_fn(epoch, record)
        if hasattr(bar, "set_postfix"):
            pf = {"loss": f"{record['train_loss']:.4f}", "val": f"{record['val_loss']:.4f}"}
            if "val_macro_f1" in record:
                pf["f1"] = f"{record['val_macro_f1']:.4f}"
            if "train_ld_penalty" in record:
                pf["ld"] = f"{record['train_ld_penalty']:.4f}"
            if "train_sc_loss" in record:
                pf["sc"] = f"{record['train_sc_loss']:.4f}"
            bar.set_postfix(pf, refresh=False)

        improved = value > best + 1e-8 if settings.metric == "macro_f1" else value < best - 1e-8
        if improved:
            best = value
            best_epoch = epoch
            best_state = _state_dict(model)
            bad = 0
        else:
            bad += 1

        if checkpoint is not None and info.is_main:
            checkpoint.save(
                {
                    "model_state": _state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "epoch": epoch,
                    "best": best,
                    "best_epoch": best_epoch,
                    "bad": bad,
                    "trace": trace,
                    "rng": capture_rng_state(),
                    "settings": settings.__dict__,
                }
            )
        if settings.patience and bad >= settings.patience:
            break

    if hasattr(bar, "close"):
        bar.close()
    if best_state is not None:
        _load_state_dict(model, best_state)
    return TrainResult(best_epoch=best_epoch, best_metric=float(best), trace=trace)


def train_fixed(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray | None,
    c_train: np.ndarray | None,
    settings: TrainSettings,
    seed: int,
    device: torch.device,
    epochs: int,
    dist_info: DistInfo | None = None,
    log_fn: Callable[[int, dict], None] | None = None,
    compound_train: np.ndarray | None = None,
    desc: str | None = None,
    progress: bool | None = None,
) -> TrainResult:
    """Train for a fixed number of epochs without validation (final refit)."""
    info = dist_info or DistInfo()
    set_seed(seed, deterministic=settings.deterministic)
    if settings.num_threads:
        torch.set_num_threads(int(settings.num_threads))
    model = model.to(device)
    model = _maybe_ddp(model, device, info)
    Xtr = _tensor(X_train)
    ytr = None if y_train is None else torch.as_tensor(y_train, dtype=torch.long)
    ctr = None if c_train is None else _tensor(c_train)
    comp_t = _compound_codes(compound_train, len(Xtr))
    ds = _ProfileDataset(Xtr, ytr, ctr)
    optimizer = torch.optim.AdamW(_unwrap(model).parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    scaler = make_grad_scaler(settings.amp and device.type == "cuda")
    ce = nn.CrossEntropyLoss(weight=_class_weight_tensor(settings, device))
    mse = nn.MSELoss()
    trace = []
    n_epochs = max(1, int(epochs))
    show_progress = progress_enabled(progress)
    bar = make_progress(
        range(1, n_epochs + 1), desc=(desc or "train") + " refit",
        enabled=show_progress, total=n_epochs,
    )
    for epoch in bar:
        sampler = _sampler(len(ds), info, seed, epoch, shuffle=True)
        loader = DataLoader(ds, batch_size=settings.batch_size, sampler=sampler, drop_last=False, num_workers=0)
        model.train()
        running = 0.0
        seen = 0
        diag_sums: dict[str, float] = {}
        y_sc_epoch = None
        if settings.mode == "pgcbm" and settings.shuffle_supcon_labels and ytr is not None:
            g = torch.Generator().manual_seed(int(seed) * 100003 + epoch)
            y_sc_epoch = ytr[torch.randperm(len(ytr), generator=g)]
        for xb, yb, cb, bidx in loader:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            comp_b = None if comp_t is None else comp_t[bidx].to(device)
            sc_b = None if y_sc_epoch is None else y_sc_epoch[bidx].to(device)
            optimizer.zero_grad(set_to_none=True)
            diag = {} if settings.mode == "pgcbm" else None
            with autocast(device, enabled=settings.amp):
                loss = _forward_loss(model, xb, yb, cb, settings, ce, mse, comp_b, sc_b, diag=diag)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if settings.grad_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(_unwrap(model).parameters(), settings.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if settings.grad_clip:
                    nn.utils.clip_grad_norm_(_unwrap(model).parameters(), settings.grad_clip)
                optimizer.step()
            running += float(loss.item()) * len(xb)
            seen += len(xb)
            if diag:
                for name, val in diag.items():
                    diag_sums[name] = diag_sums.get(name, 0.0) + float(val) * len(xb)
        rec = {"epoch": epoch, "train_loss": running / max(seen, 1)}
        for name, total in diag_sums.items():
            rec[name] = total / max(seen, 1)
        trace.append(rec)
        if log_fn is not None:
            log_fn(epoch, rec)
        if hasattr(bar, "set_postfix"):
            pf = {"loss": f"{rec['train_loss']:.4f}"}
            if "train_ld_penalty" in rec:
                pf["ld"] = f"{rec['train_ld_penalty']:.4f}"
            if "train_sc_loss" in rec:
                pf["sc"] = f"{rec['train_sc_loss']:.4f}"
            bar.set_postfix(pf, refresh=False)
    if hasattr(bar, "close"):
        bar.close()
    return TrainResult(best_epoch=int(epochs), best_metric=float("nan"), trace=trace)


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    X: np.ndarray,
    mode: str,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (probabilities, concept outputs) for a trained profile model."""
    net = _unwrap(model)
    net.eval()
    X_t = _tensor(X)
    probs_out: list[np.ndarray] = []
    chat_out: list[np.ndarray] = []
    for start in range(0, len(X_t), batch_size):
        xb = X_t[start : start + batch_size].to(device)
        if mode == "bb":
            logits = net(xb)
            probs_out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        elif mode in ("vcbm", "mcbm", "pgcbm"):
            logits, c_hat = net(xb)
            probs_out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            chat_out.append(c_hat.float().cpu().numpy())
        elif mode == "encoder":
            chat_out.append(net.concepts(xb).float().cpu().numpy())
        elif mode == "ibcbm":
            logits, z, mu, _ = net(xb, sample=False)
            probs_out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            chat_out.append(mu.float().cpu().numpy())
        else:
            raise ValueError(mode)
    probs = np.concatenate(probs_out, axis=0) if probs_out else None
    chats = np.concatenate(chat_out, axis=0) if chat_out else None
    return probs, chats
