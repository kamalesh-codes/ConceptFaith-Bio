"""Distributed-training and device helpers.

Training is written so that the same code path runs on:

* one CPU (default on this workstation),
* one CUDA GPU,
* two T4 GPUs launched with
  ``torchrun --standalone --nproc_per_node=2 -m conceptfaith.cli.train_bbcnn ...``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    initialized: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.initialized and self.world_size > 1


def resolve_device(preference: str = "auto", local_rank: int = 0) -> torch.device:
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1 and pref in ("auto", "cuda"):
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cuda:0")
    return torch.device("cpu")


def init_distributed(device_preference: str = "auto") -> DistInfo:
    """Initialise torch.distributed when launched by torchrun, else no-op."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        if not dist.is_available():
            raise RuntimeError("WORLD_SIZE>1 but torch.distributed is unavailable")
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank))
        device = resolve_device(device_preference, local)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return DistInfo(rank=rank, world_size=world, local_rank=local, initialized=True)
    return DistInfo()


def cleanup() -> None:
    """Destroy the process group without a trailing barrier (safe if a peer exited)."""
    if dist.is_available() and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:  # pragma: no cover - already destroyed
            pass


def barrier(info: DistInfo | None = None) -> None:
    if info is not None and info.is_distributed:
        dist.barrier()


def all_reduce_sum(value: torch.Tensor, info: DistInfo) -> torch.Tensor:
    if info.is_distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def broadcast_object(obj: Any, info: DistInfo, src: int = 0) -> Any:
    if not info.is_distributed:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def all_gather_object(obj: Any, info: DistInfo) -> list:
    if not info.is_distributed:
        return [obj]
    out = [None] * info.world_size
    dist.all_gather_object(out, obj)
    return out


def shard_indices(n: int, rank: int, world_size: int) -> list[int]:
    return list(range(rank, n, world_size))


def make_grad_scaler(enabled: bool):
    """Return an AMP GradScaler compatible with old and new torch versions."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):  # pragma: no cover - torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


class autocast:
    """Context manager wrapping torch.amp.autocast with a CPU-safe fallback."""

    def __init__(self, device: torch.device, enabled: bool = True, dtype: torch.dtype = torch.float16):
        self.enabled = bool(enabled and device.type == "cuda")
        self._ctx = None
        if self.enabled:
            try:
                self._ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)
            except (TypeError, AttributeError):  # pragma: no cover
                self._ctx = torch.cuda.amp.autocast(dtype=dtype)

    def __enter__(self):
        if self._ctx is not None:
            return self._ctx.__enter__()
        return None

    def __exit__(self, exc_type, exc, tb):
        if self._ctx is not None:
            return self._ctx.__exit__(exc_type, exc, tb)
        return False
