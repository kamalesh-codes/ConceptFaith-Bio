"""Checkpointing, resume state and per-fold artifact storage."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def atomic_write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_torch(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    return torch.load(str(path), map_location=map_location, weights_only=False)


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass
class CheckpointManager:
    path: Path

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, payload: dict) -> None:
        atomic_torch_save(payload, self.path)

    def load(self, map_location: str | torch.device = "cpu") -> dict | None:
        if not self.path.exists():
            return None
        return load_torch(self.path, map_location=map_location)


class PartStore:
    """Resumable storage for one (fold, seed) model result.

    Arrays are written to a compressed ``.npz`` and metadata to a sidecar JSON.
    A part counts as complete only when both files exist, which makes resume
    safe against interrupted writes.
    """

    def __init__(self, root: str | Path, force: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.force = bool(force)

    def _npz(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def _json(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def exists(self, key: str) -> bool:
        return self._npz(key).exists() and self._json(key).exists()

    def save(self, key: str, arrays: dict[str, np.ndarray], meta: dict) -> None:
        npz = self._npz(key)
        tmp = npz.with_name(npz.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **{k: np.asarray(v) for k, v in arrays.items() if v is not None})
        os.replace(tmp, npz)
        atomic_write_json(meta, self._json(key))

    def load(self, key: str) -> tuple[dict[str, np.ndarray], dict]:
        with np.load(self._npz(key)) as data:
            arrays = {k: data[k] for k in data.files}
        meta = json.loads(self._json(key).read_text())
        return arrays, meta

    def keys(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.npz") if self._json(p.stem).exists())
