"""Build the 224x224 field cache for the 632 labelled BBBC021 wells.

Only the 2,528 fields (632 wells x 4 sites) that belong to the labelled wells
are extracted from the 55 plate sources. Sources are processed one plate at a
time and ZIP archives can be deleted afterwards, so peak disk usage stays near
one archive plus the ~0.76 GB uint16 cache (never all ~41 GB of ZIPs). A plate
source is either a ZIP archive (downloaded or attached) or an already-extracted
TIFF directory such as the public Kaggle mirror ``stanleyhua/bbbc021``.

The builder is resumable and supports partial sessions (Kaggle 12 h limit):

* completed plates are recorded in ``completed_plates.json``; re-running skips
  them (unless ``force=true``),
* ``plates`` restricts work to a subset, ``max_plates`` caps how many plates are
  processed in one invocation,
* ``data.image.cache_dir`` must point to writable storage; an attached Kaggle
  input dataset containing the ZIPs is searched read-only,
* a partially built cache is explicitly marked ``complete: false`` in
  ``preprocessing_metadata.json`` and training refuses to start until all
  plates are present.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import Paths, as_dict, ensure_dir
from .image_cache import KAGGLE_INPUT_ROOT, resolve_cache_dir

CHANNELS = ["DAPI", "Tubulin", "Actin"]
SITE_RE = re.compile(r"_s(\d+)_")


@dataclass
class FieldPlan:
    manifest: pd.DataFrame
    n_wells: int
    n_fields: int

    @property
    def plates(self) -> list[str]:
        return sorted(self.manifest["plate"].unique().tolist())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_field_plan(image_csv: str | Path, wells_csv: str | Path, image_size: int = 224) -> FieldPlan:
    """Map the 632 labelled wells to their fields and assign cache indices."""
    image_csv = Path(image_csv)
    wells_csv = Path(wells_csv)
    for p in (image_csv, wells_csv):
        if not p.exists():
            raise FileNotFoundError(f"required metadata file missing: {p}")

    img = pd.read_csv(image_csv)
    wells = pd.read_csv(wells_csv)
    wells = wells.rename(columns={"Image_Metadata_Plate": "plate", "Image_Metadata_Well": "well"})
    keys = set(zip(wells["plate"].astype(str), wells["well"].astype(str)))

    img["_plate"] = img["Image_Metadata_Plate_DAPI"].astype(str)
    img["_well"] = img["Image_Metadata_Well_DAPI"].astype(str)
    sub = img[[(p, w) in keys for p, w in zip(img["_plate"], img["_well"])]].copy()
    sub["_site"] = [
        int(SITE_RE.search(str(fn)).group(1)) if SITE_RE.search(str(fn)) else -1
        for fn in sub["Image_FileName_DAPI"]
    ]
    sub = sub.sort_values(["_plate", "_well", "_site"], kind="mergesort").reset_index(drop=True)
    sub["cache_index"] = np.arange(len(sub), dtype=int)

    keep = wells[
        [
            "plate",
            "well",
            "compound",
            "compound_n",
            "concentration",
            "treatment_id",
            "moa",
            "label",
            "is_dmso",
            "primary_fold",
            "random_fold",
            "plate_fold",
        ]
    ]
    sub = sub.merge(keep, left_on=["_plate", "_well"], right_on=["plate", "well"], how="left", validate="many_to_one")
    if sub["label"].isna().any():
        missing = sub.loc[sub["label"].isna(), ["_plate", "_well"]].drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"fields without labels after merge, e.g. {missing}")

    rows = []
    for _, r in sub.iterrows():
        site = int(r["_site"])
        rows.append(
            {
                "field_id": f"{r['_plate']}__{r['_well']}__s{site}",
                "plate": str(r["_plate"]),
                "well": str(r["_well"]),
                "site": site,
                "cache_index": int(r["cache_index"]),
                "compound": r["compound"],
                "compound_n": r["compound_n"],
                "concentration": r["concentration"],
                "treatment_id": r["treatment_id"],
                "moa": r["moa"],
                "label": r["label"],
                "is_dmso": bool(r["is_dmso"]),
                "primary_fold": int(r["primary_fold"]),
                "random_fold": int(r["random_fold"]),
                "plate_fold": int(r["plate_fold"]),
                "dapi_file": Path(str(r["Image_FileName_DAPI"])).name,
                "tubulin_file": Path(str(r["Image_FileName_Tubulin"])).name,
                "actin_file": Path(str(r["Image_FileName_Actin"])).name,
            }
        )
    manifest = pd.DataFrame(rows)
    expected = len(keys) * 4
    if len(manifest) != expected:
        raise ValueError(f"expected {expected} fields for {len(keys)} wells, found {len(manifest)}")
    if manifest["cache_index"].nunique() != len(manifest):
        raise ValueError("cache_index is not unique")
    return FieldPlan(manifest=manifest, n_wells=len(keys), n_fields=len(manifest))


def _resize_uint16(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize of a single grayscale channel, preserving uint16 range."""
    import torch
    import torch.nn.functional as F

    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"expected 2-D grayscale channel, got shape {a.shape}")
    if a.dtype == np.uint8:
        a = a.astype(np.float32) * 257.0
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    out = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return np.clip(np.rint(out[0, 0].numpy()), 0, 65535).astype(np.uint16)


def _read_tiff_bytes(data: bytes) -> np.ndarray:
    import tifffile  # lazy: not needed for profile-only runs or unit tests

    return tifffile.imread(io.BytesIO(data))


def _url_for_plate(plate: str, urls_file: Path | None) -> str | None:
    if urls_file is None or not urls_file.exists():
        return None
    for line in urls_file.read_text().splitlines():
        line = line.strip()
        if line and f"_{plate}.zip" in line:
            return line
    for line in urls_file.read_text().splitlines():
        line = line.strip()
        if line and plate in line:
            return line
    return None


def _download(url: str, dest: Path, timeout: int = 300) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "conceptfaith-bio/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)
    tmp.replace(dest)


def _search_roots(cfg: dict) -> list[Path]:
    roots = []
    for key in ("zips_search_roots", "kaggle_input_root"):
        val = cfg.get(key)
        if isinstance(val, str):
            val = [val]
        for v in val or []:
            p = Path(str(v)).expanduser()
            if p.is_dir():
                roots.append(p)
    env = os.environ.get("CONCEPTFAITH_KAGGLE_INPUT")
    if env and Path(env).is_dir():
        roots.append(Path(env))
    if Path(KAGGLE_INPUT_ROOT).is_dir():
        roots.append(Path(KAGGLE_INPUT_ROOT))
    return roots


def _locate_zip(plate: str, zips_dir: Path, extra_roots: list[Path] | None = None) -> Path | None:
    name = f"BBBC021_v1_images_{plate}.zip"
    exact = zips_dir / name
    if exact.exists():
        return exact
    matches = sorted(zips_dir.glob(f"*{plate}*.zip"))
    if matches:
        return matches[0]
    for root in extra_roots or []:
        try:
            hits = sorted(root.rglob(name))
        except OSError:
            continue
        if hits:
            return hits[0]
    return None


def _locate_tiff_dir(plate: str, extra_roots: list[Path] | None = None) -> Path | None:
    """Locate an already-extracted plate directory (e.g. a public Kaggle mirror).

    Accepts ``<root>/BBBC021_v1_images_<plate>/`` (optionally with a nested
    ``<plate>/`` level, as in the Kaggle dataset ``stanleyhua/bbbc021``) or
    ``<root>/<plate>/`` holding the plate's TIFFs.
    """
    names = (f"BBBC021_v1_images_{plate}", plate)
    for root in extra_roots or []:
        for nm in names:
            d = root / nm
            if d.is_dir():
                try:
                    if any(d.iterdir()):
                        return d
                except OSError:
                    continue
        for nm in names:
            try:
                hits = sorted(p for p in root.rglob(nm) if p.is_dir())
            except OSError:
                continue
            if hits:
                return hits[0]
    return None


def _load_completed(cache_dir: Path) -> dict:
    p = cache_dir / "completed_plates.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            # A previous process died while writing; treat the file as empty.
            # Completed plate rows can be recomputed because completed entries
            # are written atomically through a temporary file.
            pass
    return {}


def _save_completed(cache_dir: Path, completed: dict) -> None:
    target = cache_dir / "completed_plates.json"
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(completed, indent=2, sort_keys=True))
    os.replace(tmp, target)


def prepare_cache(
    paths: Paths,
    data_cfg: Any,
    plates: list[str] | None = None,
    max_plates: int | None = None,
    force: bool | None = None,
) -> dict:
    """Extract, resize and store labelled fields. Returns the metadata dict.

    Returns with ``complete: false`` when plates remain; safe to re-run.
    """
    cfg = as_dict(data_cfg)
    cache_dir, _src = resolve_cache_dir(cfg, paths, for_write=True)
    cache_dir = ensure_dir(cache_dir)
    image_size = int(cfg.get("image_size", 224))
    cache_file = cfg.get("cache_file", "fields_224_uint16.npy")
    manifest_file = cfg.get("manifest_file", "fields_manifest.csv")
    meta_file = cfg.get("preprocessing_meta", "preprocessing_metadata.json")

    image_csv = Path(cfg.get("image_csv") or (paths.data_root / "BBBC021_v1_image.csv"))
    wells_csv = Path(cfg.get("wells_csv") or (paths.experiments_dir / "splits" / "wells_632_metadata.csv"))
    urls_file = cfg.get("urls_file")
    urls_file = Path(urls_file) if urls_file else (paths.root / "scripts" / "bbbc021_image_urls.txt")
    zips_dir = Path(cfg.get("zips_dir") or (paths.data_root / "bbbc021_zips"))
    ensure_dir(zips_dir)
    extra_roots = _search_roots(cfg)

    plan = build_field_plan(image_csv, wells_csv, image_size=image_size)
    manifest_path = cache_dir / manifest_file
    cache_path = cache_dir / cache_file
    meta_path = cache_dir / meta_file

    # Manifest is deterministic; rewrite only when missing or incomplete.
    if not manifest_path.exists() or len(pd.read_csv(manifest_path)) != plan.n_fields:
        tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        plan.manifest.to_csv(tmp, index=False)
        os.replace(tmp, manifest_path)

    n = plan.n_fields
    if cache_path.exists():
        mm = np.load(str(cache_path), mmap_mode="r+")
        expected_shape = (n, len(CHANNELS), image_size, image_size)
        if tuple(mm.shape) != expected_shape:
            raise ValueError(f"existing cache shape {mm.shape} does not match expected {expected_shape}")
    else:
        mm = np.lib.format.open_memmap(
            str(cache_path), mode="w+", dtype=np.uint16, shape=(n, len(CHANNELS), image_size, image_size)
        )

    completed = _load_completed(cache_dir)
    all_plates = plan.plates
    completed = {p: v for p, v in completed.items() if p in set(all_plates)}
    force = bool(cfg.get("force", False) if force is None else force)
    download = bool(cfg.get("download", True))
    delete_zips = bool(cfg.get("delete_zips", False))
    timeout = int(cfg.get("timeout", 300))
    by_plate = {plate: grp for plate, grp in plan.manifest.groupby("plate", sort=True)}

    if plates:
        requested = [str(p).strip() for p in plates if str(p).strip()]
        unknown = [p for p in requested if p not in by_plate]
        if unknown:
            raise ValueError(f"unknown plate id(s): {unknown[:5]}; expected e.g. {all_plates[:3]}")
        selected = requested
    else:
        selected = list(all_plates)

    todo = [p for p in selected if force or p not in completed]
    if max_plates is not None:
        todo = todo[: max(0, int(max_plates))]
    processed: list[str] = []
    for plate in todo:
        grp = by_plate[plate]
        zpath = _locate_zip(plate, zips_dir, extra_roots)
        tdir = None if zpath is not None else _locate_tiff_dir(plate, extra_roots)
        downloaded = False
        if zpath is None and tdir is None:
            if not download:
                raise FileNotFoundError(
                    f"no source for plate {plate}: no ZIP named BBBC021_v1_images_{plate}.zip in {zips_dir}, "
                    f"no extracted TIFF directory under {[str(r) for r in extra_roots]}, and download=false. "
                    "Place the ZIP in data.image.zips_dir, attach a dataset with the ZIPs or the extracted "
                    "plate directories (e.g. Kaggle 'stanleyhua/bbbc021'), or enable data.image.download."
                )
            url = _url_for_plate(plate, urls_file)
            if url is None:
                raise FileNotFoundError(f"no download URL for plate {plate} in {urls_file}")
            zpath = zips_dir / f"BBBC021_v1_images_{plate}.zip"
            print(f"[prepare] downloading {plate} -> {zpath.name}", flush=True)
            _download(url, zpath, timeout=timeout)
            downloaded = True

        if tdir is not None:
            _fill_plate_dir(mm, tdir, grp, image_size)
        else:
            _fill_plate(mm, zpath, grp, image_size)
        mm.flush()
        completed[plate] = {
            "n_fields": int(len(grp)),
            "zip": str(zpath.name) if zpath is not None else None,
            "tiff_dir": str(tdir) if tdir is not None else None,
            "downloaded": downloaded,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_completed(cache_dir, completed)
        processed.append(plate)
        print(
            f"[prepare] plate {plate}: {len(grp)} fields cached "
            f"({sum(1 for p in all_plates if p in completed)}/{len(all_plates)} plates total)",
            flush=True,
        )
        if delete_zips and zpath is not None and zpath.exists():
            try:
                resolved = zpath.resolve()
                if not (resolved == Path(KAGGLE_INPUT_ROOT) or Path(KAGGLE_INPUT_ROOT) in resolved.parents):
                    zpath.unlink()
            except OSError as exc:
                print(f"[prepare] could not delete {zpath}: {exc}", flush=True)

    missing = sorted(set(all_plates) - set(completed))
    complete = not missing
    meta = {
        "shape": [n, len(CHANNELS), image_size, image_size],
        "dtype": "uint16",
        "channels": CHANNELS,
        "image_size": image_size,
        "resize": "bilinear, align_corners=False, per-channel grayscale, rounded to uint16",
        "intensity_scale": "uint16 / 65535 at load time",
        "n_wells": plan.n_wells,
        "n_fields": n,
        "n_fields_completed": int(sum(len(by_plate[p]) for p in all_plates if p in completed)),
        "n_plates": len(all_plates),
        "n_plates_completed": int(sum(1 for p in all_plates if p in completed)),
        "complete": complete,
        "missing_plates": missing,
        "completed_plates": sorted(completed),
        "processed_this_session": processed,
        "source_image_csv": str(image_csv),
        "source_wells_csv": str(wells_csv),
        "manifest_sha256": _sha256_file(manifest_path),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
    os.replace(tmp, meta_path)
    _verify_cache(cache_path, plan, completed)
    if not complete:
        print(
            f"[prepare] PARTIAL cache: {len(all_plates) - len(missing)}/{len(all_plates)} plates complete; "
            f"{len(missing)} remaining. Re-run (optionally with --max-plates N) to resume.",
            flush=True,
        )
    else:
        print(f"[prepare] cache complete: {n} fields at {cache_path}", flush=True)
    return meta


def _fill_plate(mm: np.memmap, zpath: Path, grp: pd.DataFrame, image_size: int) -> None:
    with zipfile.ZipFile(zpath) as zf:
        members = {Path(info.filename).name: info for info in zf.infolist() if not info.is_dir()}
        for _, row in grp.iterrows():
            channels = []
            for key in ("dapi_file", "tubulin_file", "actin_file"):
                name = str(row[key])
                info = members.get(name)
                if info is None:
                    raise FileNotFoundError(f"{name} not found inside {zpath.name}")
                channels.append(_resize_uint16(_read_tiff_bytes(zf.read(info)), image_size))
            mm[int(row["cache_index"])] = np.stack(channels, axis=0)


def _fill_plate_dir(mm: np.memmap, plate_dir: Path, grp: pd.DataFrame, image_size: int) -> None:
    """Fill one plate from an already-extracted directory of TIFFs."""
    files: dict[str, Path] = {}
    for pat in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        for p in plate_dir.rglob(pat):
            files.setdefault(p.name, p)
    if not files:
        raise FileNotFoundError(f"no TIFF files found under {plate_dir}")
    for _, row in grp.iterrows():
        channels = []
        for key in ("dapi_file", "tubulin_file", "actin_file"):
            name = str(row[key])
            path = files.get(name)
            if path is None:
                raise FileNotFoundError(f"{name} not found under {plate_dir}")
            channels.append(_resize_uint16(_read_tiff_bytes(path.read_bytes()), image_size))
        mm[int(row["cache_index"])] = np.stack(channels, axis=0)


def _verify_cache(cache_path: Path, plan: FieldPlan, completed: dict) -> None:
    """Check shape and that every field of completed plates was written."""
    mm = np.load(str(cache_path), mmap_mode="r")
    if mm.shape[0] != plan.n_fields or mm.shape[1] != len(CHANNELS):
        raise RuntimeError(f"cache verification failed: shape {mm.shape}")
    done = set(completed)
    indices = plan.manifest.loc[plan.manifest["plate"].isin(done), "cache_index"].tolist()
    zeros = 0
    for i in indices:
        if not np.asarray(mm[int(i)]).any():
            zeros += 1
    if zeros:
        raise RuntimeError(
            f"cache verification failed: {zeros} empty fields in completed plates "
            f"(delete completed_plates.json entries for affected plates and rerun)"
        )
