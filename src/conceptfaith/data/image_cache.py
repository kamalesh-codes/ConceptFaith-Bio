"""Memory-mapped 224x224 field cache and torch Dataset for BB-CNN training.

Cache layout (created by ``conceptfaith.cli.prepare_bbbc021``):

* ``fields_224_uint16.npy`` -- ``(N, 3, 224, 224)`` uint16, channels
  ``[DAPI, Tubulin, Actin]``,
* ``fields_manifest.csv``   -- one row per field (labels + fold columns),
* ``preprocessing_metadata.json`` -- resize/channel/dtype recipe and counts.

Images are kept as uint16 on disk and converted to float32 ``[0, 1]`` at load
time. Normalisation statistics are always computed on training-fold fields.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CHANNEL_NAMES = ["DAPI", "Tubulin", "Actin"]
UINT16_MAX = 65535.0


@dataclass
class CacheInfo:
    cache_path: Path
    manifest: pd.DataFrame
    meta: dict

    @property
    def n_fields(self) -> int:
        return int(len(self.manifest))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.meta.get("shape", (self.n_fields, 3, 224, 224)))


def open_cache(cache_dir: str | Path, cache_file: str = "fields_224_uint16.npy",
               manifest_file: str = "fields_manifest.csv",
               meta_file: str = "preprocessing_metadata.json") -> CacheInfo:
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / cache_file
    manifest_path = cache_dir / manifest_file
    meta_path = cache_dir / meta_file
    for p in (cache_path, manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"image cache file missing: {p}. Run prepare_bbbc021 first.")
    manifest = pd.read_csv(manifest_path)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return CacheInfo(cache_path=cache_path, manifest=manifest, meta=meta)


def open_memmap(cache_path: str | Path, mode: str = "r") -> np.memmap:
    return np.load(str(cache_path), mmap_mode=mode)


def create_cache(cache_path: str | Path, n_fields: int, size: int = 224, n_channels: int = 3) -> np.memmap:
    """Create a zero-filled memmap that can be written field by field."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        str(cache_path), mode="w+", dtype=np.uint16, shape=(int(n_fields), int(n_channels), int(size), int(size))
    )
    return mm


@dataclass
class NormalizationStats:
    mean: list[float]
    std: list[float]
    p01: list[float]
    p99: list[float]
    n_fields: int = 0

    def to_dict(self) -> dict:
        return {
            "mean": list(self.mean),
            "std": list(self.std),
            "p01": list(self.p01),
            "p99": list(self.p99),
            "n_fields": int(self.n_fields),
            "channel_order": CHANNEL_NAMES,
            "scale": "uint16 / 65535",
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormalizationStats":
        return cls(
            mean=[float(x) for x in d["mean"]],
            std=[float(x) for x in d["std"]],
            p01=[float(x) for x in d.get("p01", [0.0] * len(d["mean"]))],
            p99=[float(x) for x in d.get("p99", [1.0] * len(d["mean"]))],
            n_fields=int(d.get("n_fields", 0)),
        )

    @property
    def dynamic_range(self) -> list[float]:
        return [max(1e-6, hi - lo) for lo, hi in zip(self.p01, self.p99)]


def compute_channel_stats(
    memmap: np.memmap,
    indices: Sequence[int],
    sample_fields: int = 200,
    seed: int = 0,
    chunk: int = 32,
) -> NormalizationStats:
    """Per-channel mean/SD and 1st/99th percentile range over ``indices``."""
    indices = [int(i) for i in indices]
    if not indices:
        raise ValueError("cannot compute channel stats on zero fields")
    n_ch = int(memmap.shape[1])
    total = 0
    s = np.zeros(n_ch, dtype=np.float64)
    ss = np.zeros(n_ch, dtype=np.float64)
    for start in range(0, len(indices), chunk):
        block = np.asarray(memmap[indices[start : start + chunk]], dtype=np.float32) / UINT16_MAX
        s += block.sum(axis=(0, 2, 3), dtype=np.float64)
        ss += np.square(block, dtype=np.float64).sum(axis=(0, 2, 3))
        total += block.shape[0] * block.shape[2] * block.shape[3]
    mean = s / max(total, 1)
    var = np.maximum(ss / max(total, 1) - mean**2, 0.0)
    std = np.sqrt(var)
    std = np.where(std < 1e-8, 1.0, std)

    rng = np.random.default_rng(seed)
    pick = indices if len(indices) <= sample_fields else [indices[i] for i in rng.choice(len(indices), sample_fields, replace=False)]
    sample = np.asarray(memmap[pick], dtype=np.float32) / UINT16_MAX
    p01 = np.percentile(sample, 1, axis=(0, 2, 3))
    p99 = np.percentile(sample, 99, axis=(0, 2, 3))
    return NormalizationStats(
        mean=mean.tolist(), std=std.tolist(), p01=p01.tolist(), p99=p99.tolist(), n_fields=len(indices)
    )


def normalize_tensor(x: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    """Normalise a ``(..., 3, H, W)`` float tensor in [0, 1]."""
    mean = torch.tensor(stats.mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(stats.std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


class FieldDataset(Dataset):
    """Fields selected from the memmap cache.

    Returns ``(image, label, cache_index)``. ``label`` is -1 when labels are not
    provided. With ``return_raw=True`` the image is returned unnormalised in
    ``[0, 1]`` so test-time perturbations can be applied before normalisation.
    """

    def __init__(
        self,
        cache_path: str | Path,
        indices: Sequence[int],
        labels: Sequence[int] | None = None,
        stats: NormalizationStats | None = None,
        augment: bool = False,
        return_raw: bool = False,
        size: int = 224,
        seed: int = 0,
    ):
        self.cache_path = str(cache_path)
        self.indices = np.asarray(list(indices), dtype=np.int64)
        self.labels = None if labels is None else np.asarray(list(labels), dtype=np.int64)
        if self.labels is not None and len(self.labels) != len(self.indices):
            raise ValueError("indices and labels must have the same length")
        self.stats = stats
        self.augment = bool(augment)
        self.return_raw = bool(return_raw)
        self.size = int(size)
        self.seed = int(seed)
        self._mm = None

    def __len__(self) -> int:
        return int(len(self.indices))

    def _memmap(self) -> np.memmap:
        if self._mm is None:
            self._mm = open_memmap(self.cache_path)
        return self._mm

    def __getitem__(self, i: int):
        cache_index = int(self.indices[i])
        arr = np.asarray(self._memmap()[cache_index], dtype=np.float32) / UINT16_MAX
        x = torch.from_numpy(arr)
        if self.augment:
            gen = torch.Generator()
            gen.manual_seed(self.seed + int(torch.initial_seed() % (2**31)) + i)
            x = augment_fields(x.unsqueeze(0), gen).squeeze(0)
        if not self.return_raw:
            if self.stats is None:
                raise ValueError("normalization stats are required unless return_raw=True")
            x = normalize_tensor(x.unsqueeze(0), self.stats).squeeze(0)
        label = -1 if self.labels is None else int(self.labels[i])
        return x, label, cache_index


def augment_fields(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random flips and 90-degree rotations applied identically to all channels."""
    if x.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
    gen = generator

    def rand() -> float:
        return float(torch.rand(1, generator=gen).item())

    if rand() < 0.5:
        x = torch.flip(x, dims=[3])
    if rand() < 0.5:
        x = torch.flip(x, dims=[2])
    k = int(torch.randint(0, 4, (1,), generator=gen).item())
    if k:
        x = torch.rot90(x, k=k, dims=[2, 3])
    return x.contiguous()


# --------------------------------------------------------------------------- #
# Cache path resolution (config/env/Kaggle-attached dataset)
# --------------------------------------------------------------------------- #
KAGGLE_INPUT_ROOT = "/kaggle/input"


def _cache_files_exist(d: Path, cache_file: str, manifest_file: str) -> bool:
    return (d / cache_file).exists() and (d / manifest_file).exists()


def resolve_cache_dir(
    data_cfg: dict | None,
    paths,
    cache_file: str | None = None,
    manifest_file: str | None = None,
    for_write: bool = False,
) -> tuple[Path, dict]:
    """Resolve the image-cache directory without hardcoded assumptions.

    Order for reading:
      1. ``CONCEPTFAITH_IMAGE_CACHE`` environment variable,
      2. ``data.cache_dir`` from config (relative to ``paths.root``),
      3. default ``<data_root>/image_cache``,
      4. if none of the above contain the cache files, auto-discover an
         attached Kaggle dataset: ``/kaggle/input/**/fields_224_uint16.npy``
         with a sibling ``fields_manifest.csv``.

    ``for_write=True`` (used by the prepare CLI) never returns ``/kaggle/input``
    because that filesystem is read-only; it returns the configured location so
    the caller can write there or fail with a clear message.
    """
    import os

    cfg = data_cfg or {}
    cache_file = cache_file or cfg.get("cache_file") or "fields_224_uint16.npy"
    manifest_file = manifest_file or cfg.get("manifest_file") or "fields_manifest.csv"

    candidates: list[tuple[Path, str]] = []
    env_dir = os.environ.get("CONCEPTFAITH_IMAGE_CACHE")
    if env_dir:
        candidates.append((Path(env_dir).expanduser(), "env:CONCEPTFAITH_IMAGE_CACHE"))
    cfg_dir = cfg.get("cache_dir")
    if cfg_dir:
        p = Path(cfg_dir).expanduser()
        if not p.is_absolute():
            p = (paths.root / p).resolve()
        candidates.append((p, "config:data.cache_dir"))
    default_dir = (paths.data_root / "image_cache").resolve()
    candidates.append((default_dir, "default:<data_root>/image_cache"))

    if for_write:
        chosen, source = candidates[0]
        _guard_not_kaggle_input(chosen)
        return chosen, {"source": source, "cache_file": cache_file, "manifest_file": manifest_file}

    for cand, source in candidates:
        if _cache_files_exist(cand, cache_file, manifest_file):
            return cand, {"source": source, "cache_file": cache_file, "manifest_file": manifest_file}

    roots = []
    if cfg.get("kaggle_input_root"):
        roots.append(Path(str(cfg["kaggle_input_root"])).expanduser())
    env_root = os.environ.get("CONCEPTFAITH_KAGGLE_INPUT")
    if env_root:
        roots.append(Path(env_root).expanduser())
    roots.append(Path(KAGGLE_INPUT_ROOT))
    for root in roots:
        if not root.is_dir():
            continue
        try:
            hits = sorted(root.rglob(cache_file))
        except OSError:
            continue
        for hit in hits:
            d = hit.parent
            if (d / manifest_file).exists():
                return d, {
                    "source": f"kaggle_autodiscovery:{root}",
                    "cache_file": cache_file,
                    "manifest_file": manifest_file,
                }
    looked = ", ".join(f"{p} ({s})" for p, s in candidates)
    raise FileNotFoundError(
        "image cache not found. Looked in: "
        f"{looked}; and under Kaggle input roots {[str(r) for r in roots]}. "
        "Run `python -m conceptfaith.cli.prepare_bbbc021` or attach a private Kaggle "
        "dataset containing fields_224_uint16.npy + fields_manifest.csv."
    )


def _guard_not_kaggle_input(d: Path) -> None:
    resolved = d.resolve()
    root = Path(KAGGLE_INPUT_ROOT).resolve()
    if resolved == root or root in resolved.parents:
        raise PermissionError(
            f"refusing to write image cache under read-only {root}: {resolved}. "
            "Set data.image.cache_dir to a writable path (e.g. /kaggle/working/image_cache)."
        )


def open_cache_resolved(data_cfg: dict | None, paths, require_complete: bool = True) -> tuple[CacheInfo, dict]:
    """Resolve (incl. Kaggle auto-discovery), open and validate the cache for reading."""
    cfg = data_cfg or {}
    cache_dir, info = resolve_cache_dir(cfg, paths, for_write=False)
    cache_file = info["cache_file"]
    manifest_file = info["manifest_file"]
    meta_file = cfg.get("preprocessing_meta") or "preprocessing_metadata.json"
    cache = open_cache(cache_dir, cache_file, manifest_file, meta_file)
    _validate_cache_for_reading(cache, require_complete=require_complete)
    info = {**info, "cache_dir": str(cache_dir), "cache_path": str(cache.cache_path)}
    return cache, info


def _validate_cache_for_reading(cache: CacheInfo, require_complete: bool = True) -> None:
    meta = cache.meta or {}
    n_expected = int(meta.get("n_fields", len(cache.manifest))) if meta else int(len(cache.manifest))
    shape_path = cache.cache_path
    mm = np.load(str(shape_path), mmap_mode="r")
    if mm.shape[0] != len(cache.manifest):
        raise RuntimeError(
            f"cache has {mm.shape[0]} fields but manifest has {len(cache.manifest)} rows ({shape_path})"
        )
    if require_complete:
        if meta and meta.get("complete") is False:
            missing = meta.get("missing_plates", [])
            raise RuntimeError(
                f"image cache is incomplete: {len(missing)} plate(s) missing (e.g. {missing[:5]}). "
                "Run prepare_bbbc021 again (it resumes from completed_plates.json) before training."
            )
        if n_expected and int(meta.get("n_fields_completed", n_expected)) < n_expected:
            raise RuntimeError("image cache metadata reports incomplete fields; re-run prepare_bbbc021")
