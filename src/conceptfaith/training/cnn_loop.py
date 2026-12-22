"""DDP-compatible training/evaluation loop for the image-level BB-CNN.

One fold/seed is trained in two phases, matching the protocol:

1. *Phase 1*: train on the inner-training wells of the outer training set and
   early-stop on the compound-disjoint inner-validation wells using well-level
   macro-F1 (mean of the four field logits per well).
2. *Phase 2*: refit on all outer-training wells for the best Phase-1 epoch.

Phase 2's final weights are evaluated on the outer test fields (sharded across
ranks, logits gathered, averaged per well).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler

from ..data.image_cache import FieldDataset, NormalizationStats
from ..dist import DistInfo, all_gather_object, all_reduce_sum, autocast, broadcast_object, make_grad_scaler
from ..eval.metrics import macro_f1_from_probs
from ..seeding import seed_worker, set_seed
from .checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from .loop import _load_state_dict, _maybe_ddp, _state_dict, _unwrap


@dataclass
class CNNConfig:
    max_epochs: int = 30
    patience: int = 6
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    amp: bool = True
    augment: bool = True
    grad_clip: float | None = 5.0
    class_weight: np.ndarray | None = None
    dmso_index: int | None = 12
    eval_labels: list[int] | None = None
    deterministic: bool = True
    size: int = 224


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def aggregate_well_logits_np(logits: np.ndarray, well_ids: np.ndarray, n_wells: int) -> np.ndarray:
    out = np.zeros((n_wells, logits.shape[1]), dtype=np.float64)
    cnt = np.zeros(n_wells, dtype=np.float64)
    np.add.at(out, well_ids, logits)
    np.add.at(cnt, well_ids, 1.0)
    return out / np.maximum(cnt, 1.0)[:, None]


def _collect_logits(
    model: nn.Module,
    cache_path: str | Path,
    indices: np.ndarray,
    stats: NormalizationStats,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    size: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    ds = FieldDataset(cache_path, indices, labels=None, stats=stats, augment=False, size=size)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
    )
    net = _unwrap(model)
    net.eval()
    out_idx, out_logits = [], []
    with torch.no_grad():
        for x, _, ci in loader:
            x = x.to(device, non_blocking=True)
            with autocast(device, enabled=True):
                logits = net(x)
            out_logits.append(logits.float().cpu().numpy())
            out_idx.append(ci.numpy())
    return np.concatenate(out_idx), np.concatenate(out_logits)


def evaluate_sharded(
    model: nn.Module,
    cache_path: str | Path,
    indices: np.ndarray,
    stats: NormalizationStats,
    device: torch.device,
    info: DistInfo,
    batch_size: int = 64,
    num_workers: int = 4,
    size: int = 224,
) -> np.ndarray:
    """Return logits aligned to ``indices`` for all ranks."""
    indices = np.asarray(indices, dtype=np.int64)
    mine = indices[info.rank :: info.world_size]
    ci, lg = _collect_logits(model, cache_path, mine, stats, device, batch_size, num_workers, size)
    gathered = all_gather_object((ci, lg), info)
    lookup = {}
    for c_arr, l_arr in gathered:
        for c, row in zip(c_arr, l_arr):
            lookup[int(c)] = row
    missing = [int(c) for c in indices if int(c) not in lookup]
    if missing:
        raise RuntimeError(f"{len(missing)} cache indices missing from gathered logits")
    return np.stack([lookup[int(c)] for c in indices], axis=0)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    grad_clip: float | None,
    info: DistInfo,
    sampler: DistributedSampler | None,
    epoch: int,
) -> float:
    if sampler is not None:
        sampler.set_epoch(epoch)
    model.train()
    running, seen = 0.0, 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(_unwrap(model).parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(_unwrap(model).parameters(), grad_clip)
            optimizer.step()
        running += float(loss.item()) * len(x)
        seen += len(x)
    stats = torch.tensor([running, float(seen)], dtype=torch.float64, device=device)
    all_reduce_sum(stats, info)
    return float(stats[0].item() / max(stats[1].item(), 1.0))


def build_loader(
    cache_path: str | Path,
    indices: np.ndarray,
    labels: np.ndarray | None,
    stats: NormalizationStats,
    device: torch.device,
    info: DistInfo,
    seed: int,
    epoch: int | None,
    batch_size: int,
    num_workers: int,
    augment: bool,
    size: int = 224,
) -> tuple[DataLoader, DistributedSampler | None]:
    ds = FieldDataset(cache_path, indices, labels=labels, stats=stats, augment=augment, size=size, seed=seed * 1000)
    if epoch is not None:
        sampler = DistributedSampler(
            ds, num_replicas=info.world_size, rank=info.rank, shuffle=True,
            drop_last=(info.world_size > 1), seed=seed,
        )
        sampler.set_epoch(epoch)
        loader = DataLoader(
            ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
            pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker, drop_last=False,
            persistent_workers=(num_workers > 0),
        )
        return loader, sampler
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
    )
    return loader, None


def _val_metric_rank0(
    model: nn.Module,
    cache_path: str | Path,
    val_fields: np.ndarray,
    val_field_well: np.ndarray,
    val_well_labels: np.ndarray,
    stats: NormalizationStats,
    cfg: CNNConfig,
    device: torch.device,
) -> float:
    logits = evaluate_sharded(
        model, cache_path, val_fields, stats, device, DistInfo(), cfg.batch_size, cfg.num_workers, cfg.size
    )
    well_logits = aggregate_well_logits_np(logits, val_field_well, len(val_well_labels))
    probs = _softmax(well_logits)
    return macro_f1_from_probs(probs, val_well_labels, cfg.dmso_index, cfg.eval_labels)


def train_cnn_fold_seed(
    model_builder,
    cache_path: str | Path,
    p1_train_fields: np.ndarray,
    p1_train_labels: np.ndarray,
    p2_train_fields: np.ndarray,
    p2_train_labels: np.ndarray,
    val_fields: np.ndarray,
    val_field_well: np.ndarray,
    val_well_labels: np.ndarray,
    stats: NormalizationStats,
    cfg: CNNConfig,
    seed: int,
    device: torch.device,
    info: DistInfo,
    ckpt_path: str | Path,
    log_fn=None,
) -> tuple[nn.Module, dict]:
    """Train one (fold, seed) with checkpoint/resume; returns (model, info)."""
    set_seed(seed, deterministic=cfg.deterministic)
    ckpt = CheckpointManager(Path(ckpt_path))

    model = model_builder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = make_grad_scaler(cfg.amp and device.type == "cuda")
    cw = None if cfg.class_weight is None else torch.tensor(np.asarray(cfg.class_weight, dtype=np.float32), device=device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    model = _maybe_ddp(model, device, info)

    best_metric = -math.inf
    best_epoch = 0
    bad = 0
    phase = "p1"
    ep1, ep2 = 1, 1
    cached_best_state = None

    payload = ckpt.load(map_location=device) if ckpt.exists() else None
    if payload is not None:
        _load_state_dict(model, payload["model_state"])
        optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        restore_rng_state(payload.get("rng"))
        best_metric = float(payload.get("best_metric", -math.inf))
        best_epoch = int(payload.get("best_epoch", 0))
        bad = int(payload.get("bad", 0))
        cached_best_state = payload.get("best_state")
        if payload["phase"] == "p1":
            phase = "p1"
            ep1 = int(payload.get("epoch", 0)) + 1
        else:
            phase = "p2"
            ep2 = int(payload.get("epoch", 0)) + 1

    if phase == "p1":
        loader, sampler = build_loader(
            cache_path, p1_train_fields, p1_train_labels, stats, device, info, seed, 0,
            cfg.batch_size, cfg.num_workers, cfg.augment, cfg.size,
        )
        for epoch in range(ep1, cfg.max_epochs + 1):
            train_loss = _train_epoch(
                model, loader, optimizer, scaler, criterion, device, cfg.amp, cfg.grad_clip,
                info, sampler, epoch,
            )
            metric = 0.0
            if info.is_main:
                metric = _val_metric_rank0(model, cache_path, val_fields, val_field_well, val_well_labels, stats, cfg, device)
            improved = False
            if info.is_main:
                improved = metric > best_metric + 1e-8
                if improved:
                    best_metric = metric
                    best_epoch = epoch
                    cached_best_state = _state_dict(model)
                    bad = 0
                else:
                    bad += 1
                stop = bool(cfg.patience and bad >= cfg.patience)
                ckpt.save(
                    {
                        "phase": "p1", "epoch": epoch, "best_metric": best_metric, "best_epoch": best_epoch,
                        "best_state": cached_best_state, "bad": bad, "model_state": _state_dict(model),
                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                        "rng": capture_rng_state(),
                    }
                )
            else:
                stop = False
            sig = broadcast_object({"improved": improved, "stop": stop}, info, src=0)
            if info.is_main and log_fn is not None:
                log_fn(epoch, {"p1_train_loss": train_loss, "p1_val_macro_f1": metric, "p1_best_epoch": best_epoch})
            if sig["stop"]:
                break
        if info.is_main:
            if cached_best_state is None:
                cached_best_state = _state_dict(model)
            if best_epoch == 0:
                best_epoch = 1
            ckpt.save(
                {
                    "phase": "p2", "epoch": 0, "best_metric": best_metric, "best_epoch": best_epoch,
                    "best_state": cached_best_state, "bad": 0, "model_state": cached_best_state,
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "rng": capture_rng_state(),
                }
            )
        if info.is_distributed:
            torch.distributed.barrier()
        payload = ckpt.load(map_location=device)
        assert payload is not None and payload["best_state"] is not None
        best_epoch = int(payload["best_epoch"])
        _load_state_dict(model, payload["best_state"])
        # fresh optimizer for the refit phase
        optimizer = torch.optim.AdamW(_unwrap(model).parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scaler = make_grad_scaler(cfg.amp and device.type == "cuda")
        ep2 = 1
        phase = "p2"

    if phase == "p2":
        if ep2 <= best_epoch:
            loader2, sampler2 = build_loader(
                cache_path, p2_train_fields, p2_train_labels, stats, device, info, seed, 0,
                cfg.batch_size, cfg.num_workers, cfg.augment, cfg.size,
            )
            for epoch in range(ep2, best_epoch + 1):
                train_loss = _train_epoch(
                    model, loader2, optimizer, scaler, criterion, device, cfg.amp, cfg.grad_clip,
                    info, sampler2, epoch,
                )
                if info.is_main:
                    ckpt.save(
                        {
                            "phase": "p2", "epoch": epoch, "best_metric": best_metric, "best_epoch": best_epoch,
                            "best_state": None, "bad": 0, "model_state": _state_dict(model),
                            "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                            "rng": capture_rng_state(),
                        }
                    )
                    if log_fn is not None:
                        log_fn(best_epoch + epoch, {"p2_train_loss": train_loss, "p2_epoch": epoch, "best_epoch": best_epoch})
        if info.is_distributed:
            torch.distributed.barrier()

    return model, {"best_epoch": best_epoch, "best_val_macro_f1": best_metric, "phase2_epochs": best_epoch}


def save_final_cnn_checkpoint(model: nn.Module, path: str | Path, payload_extra: dict) -> None:
    from .checkpoint import atomic_torch_save

    payload = {"model_state": _state_dict(model)}
    payload.update(payload_extra)
    atomic_torch_save(payload, path)


def load_final_cnn_checkpoint(path: str | Path, model_builder, device: torch.device) -> tuple[nn.Module, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    model = model_builder().to(device)
    _load_state_dict(model, payload["model_state"])
    model.eval()
    return model, payload


def stochastic_augment_seed(seed: int, rank: int) -> int:
    return int(seed) * 1000 + int(rank)
