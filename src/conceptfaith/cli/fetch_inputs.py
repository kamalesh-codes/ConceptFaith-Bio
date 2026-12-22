"""Download the public BBBC021 / profile inputs needed by the profile and image pipelines.

Fetches into ``paths.data_root`` (default ``sources/downloads/data``):

* ``BBBC021_v1_image.csv``   -- 13,200 field metadata rows (BBBC021, Broad).
* ``BBBC021_v1_moa.csv``     -- 103 treatments + DMSO mechanism-of-action labels.
* ``bbbc021_per_well_mean.csv.gz`` -- 632-well x 516-feature CellProfiler mean
  profiles (Ljosa 2013 table distributed via the cytominergallery repository).

The two *derived project tables* are not public downloads and must ship with the
repository (or be copied next to this package):

* ``experiments/splits/wells_632_metadata.csv``
* ``experiments/concept-features.csv``

This command only reads the network; it never overwrites a file that is already
present unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import as_dict
from .common import add_common_args, compose_config, print_config, resolve_run_paths

#: (filename, url, expected data rows, expected columns or None)
SOURCES: list[tuple[str, str, int, int | None]] = [
    (
        "BBBC021_v1_image.csv",
        "https://data.broadinstitute.org/bbbc/BBBC021/BBBC021_v1_image.csv",
        13200,
        None,
    ),
    (
        "BBBC021_v1_moa.csv",
        "https://data.broadinstitute.org/bbbc/BBBC021/BBBC021_v1_moa.csv",
        None,
        None,
    ),
    (
        "bbbc021_per_well_mean.csv.gz",
        "https://raw.githubusercontent.com/cytomining/cytominergallery/master/inst/extdata/ljosa_jbiomolscreen_2013_per_well_mean.csv.gz",
        632,
        518,
    ),
]

#: Local row counts used as a structural sanity check when known.
MOA_ROWS = 104

DERIVED_FILES = [
    ("wells_632_metadata.csv", "experiments/splits/wells_632_metadata.csv"),
    ("concept-features.csv", "experiments/concept-features.csv"),
]

USER_AGENT = "conceptfaith-bio/0.1 (+https://bbbc.broadinstitute.org/BBBC021)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, timeout: int = 300) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def _check(path: Path, expected_rows: int | None, expected_cols: int | None, name: str) -> dict:
    try:
        df = pd.read_csv(path, nrows=5)
        n_rows = sum(len(chunk) for chunk in pd.read_csv(path, usecols=[0], chunksize=20000))
        n_cols = len(df.columns)
    except Exception as exc:  # pragma: no cover - corrupt download
        raise SystemExit(f"[fetch] {name} could not be parsed as CSV: {exc}")
    if expected_rows is not None and n_rows != expected_rows:
        raise SystemExit(f"[fetch] {name}: expected {expected_rows} data rows, found {n_rows}")
    if expected_cols is not None and n_cols != expected_cols:
        raise SystemExit(f"[fetch] {name}: expected {expected_cols} columns, found {n_cols}")
    if name == "BBBC021_v1_moa.csv" and n_rows != MOA_ROWS:
        raise SystemExit(f"[fetch] {name}: expected {MOA_ROWS} data rows, found {n_rows}")
    return {"rows": int(n_rows), "cols": int(n_cols), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/train_profile_primary")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--timeout", type=int, default=300, help="per-request timeout in seconds")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    paths = resolve_run_paths(cfg)
    data_root = paths.data_root
    data_root.mkdir(parents=True, exist_ok=True)

    report: dict = {"data_root": str(data_root), "files": {}, "missing_derived": []}
    for name, url, expected_rows, expected_cols in SOURCES:
        dest = data_root / name
        if dest.exists() and not args.force:
            print(f"[fetch] exists, skipping: {dest}", flush=True)
        else:
            print(f"[fetch] downloading {url} -> {dest}", flush=True)
            _download(url, dest, timeout=args.timeout)
        report["files"][name] = _check(dest, expected_rows, expected_cols, name)
        report["files"][name]["source_url"] = url
        print(
            f"[fetch] {name}: {report['files'][name]['rows']} rows, "
            f"{report['files'][name]['bytes']} bytes",
            flush=True,
        )

    for name, rel in DERIVED_FILES:
        target = paths.root / rel
        if not target.exists():
            report["missing_derived"].append(rel)
    out = data_root / "fetch_inputs_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"[fetch] wrote {out}")
    if report["missing_derived"]:
        print(
            "[fetch] MISSING derived project tables (required by the profile pipeline, "
            "not downloadable — copy them from the project or commit them to the repo):\n  "
            + "\n  ".join(report["missing_derived"]),
            flush=True,
        )
        return 1
    print("[fetch] all inputs present", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
