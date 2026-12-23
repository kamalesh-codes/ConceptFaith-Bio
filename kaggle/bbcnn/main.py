"""ConceptFaith-Bio — image-level BB-CNN audit on Kaggle (2x T4).

Stages (each isolated; outputs persist in /kaggle/working for the session and
are downloaded with `kaggle kernels output`):

1. clone public repo
2. pip install requirements
3. fetch_inputs (BBBC021 metadata + 632-well CellProfiler profiles)
4. prepare_bbbc021 from the public Kaggle dataset `stanleyhua/bbbc021`
   (extracted TIFF tree; no download) into /kaggle/working/image_cache
5. train BB-CNN, fold 0 seed 0 (DDP smoke; completed runs are skipped)
6. train BB-CNN full grid (4 folds x 5 seeds)
7. aggregate + evaluate pooled OOF metrics
8. eval_bbcnn_robustness (fold 0,1 seed 0; n_boot 2000)
9. gradcam_bbcnn (fold 0 seed 0)
10. stage summary JSON
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = "https://github.com/kamalesh-codes/ConceptFaith-Bio.git"
ROOT = WORK / "ConceptFaith-Bio"
PY = sys.executable
CACHE = WORK / "image_cache"
DATA = WORK / "data"
OUTPUTS = WORK / "outputs"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(DATA)
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(OUTPUTS)
os.environ["PYTHONUNBUFFERED"] = "1"


def sh(cmd: str) -> int:
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, shell=True, executable="/bin/bash")
    print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
    return r.returncode


def stage(name: str, cmd: str, results: dict) -> int:
    try:
        rc = sh(cmd)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        rc = -1
    results[name] = {"command": cmd, "exit": rc}
    if rc != 0:
        print(f"[stage {name}] FAILED exit={rc}; continuing", flush=True)
    return rc


def n_gpus() -> int:
    try:
        import torch  # noqa: WPS433

        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 0


def main() -> int:
    results: dict = {}
    print("python", sys.version, flush=True)
    gpus = n_gpus()
    print(f"CUDA device count: {gpus}", flush=True)
    if gpus:
        try:
            import torch

            for i in range(gpus):
                print(f"  gpu {i}: {torch.cuda.get_device_name(i)}", flush=True)
        except Exception:  # noqa: BLE001
            pass

    if not ROOT.is_dir():
        if stage("clone", f"git clone --depth 1 {REPO} {ROOT}", results) != 0:
            (WORK / "stage_summary.json").write_text(json.dumps({"stages": results}, indent=2))
            return 1
    else:
        results["clone"] = {"exit": 0, "note": "already present"}
    sh(f"git -C {ROOT} log --oneline -1")

    stage("pip", f'"{PY}" -m pip install -q -r {ROOT}/requirements.txt', results)
    stage(
        "fetch_inputs",
        f'"{PY}" -m conceptfaith.cli.fetch_inputs --config-name experiment/train_profile_primary',
        results,
    )

    prepare_cmd = (
        f'"{PY}" -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 '
        f'--cache-dir {CACHE} '
        "--set data.download=false "
        "--set data.zips_search_roots=[/kaggle/input/bbbc021]"
    )
    stage("prepare_bbbc021", prepare_cmd, results)

    cache_files = {
        p.name: p.stat().st_size
        for p in sorted(CACHE.glob("*"))
        if p.is_file()
    } if CACHE.is_dir() else {}
    results["cache"] = {"dir": str(CACHE), "files": cache_files}
    print("[cache]", json.dumps(cache_files, indent=2), flush=True)

    nproc = min(gpus, 2) if gpus >= 2 else 1
    train_prefix = (
        f'"{PY}" -m torch.distributed.run --standalone --nproc_per_node={nproc} '
        f'-m conceptfaith.cli.train_bbcnn --config-name experiment/train_bbcnn_primary '
        f'--set data.cache_dir={CACHE} '
    ) if nproc >= 2 else (
        f'"{PY}" -m conceptfaith.cli.train_bbcnn --config-name experiment/train_bbcnn_primary '
        f'--set data.cache_dir={CACHE} '
    )

    stage("train_smoke", f"{train_prefix}--fold 0 --seed 0", results)
    stage("train_full", train_prefix, results)

    stage(
        "aggregate",
        f'"{PY}" -m conceptfaith.cli.aggregate --config-name experiment/train_bbcnn_primary '
        f'--set paths.output_root={OUTPUTS} --evaluate --n-boot 2000',
        results,
    )

    stage(
        "robustness",
        f'"{PY}" -m conceptfaith.cli.eval_bbcnn_robustness '
        f'--config-name experiment/eval_bbcnn_robustness '
        f'--set data.cache_dir={CACHE} --fold 0,1 --seed 0 --n-boot 2000',
        results,
    )
    stage(
        "gradcam",
        f'"{PY}" -m conceptfaith.cli.gradcam_bbcnn '
        f'--config-name experiment/gradcam_bbcnn '
        f'--set data.cache_dir={CACHE} --fold 0 --seed 0 --n-per-class 2',
        results,
    )

    run_dir = OUTPUTS / "primary"
    summary: dict = {
        "stages": results,
        "run_dir": str(run_dir),
        "cache": collection_summary(run_dir),
    }
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("STAGE DONE", flush=True)
    return 0


def collection_summary(run_dir: Path) -> dict:
    out: dict = {}
    if not run_dir.is_dir():
        return out
    for name in (
        "aggregate_report.json",
        "model_metrics.json",
        "model_summary.csv",
        "robustness_metrics.json",
        "robustness_summary.csv",
        "gradcam/gradcam_index.csv",
    ):
        p = run_dir / name
        out[name] = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
    ck = run_dir / "checkpoints" / "BB-CNN"
    out["checkpoints"] = sorted(p.name for p in ck.glob("*.pt")) if ck.is_dir() else []
    st = run_dir / "oof_status"
    out["oof_status"] = sorted(p.name for p in st.glob("*.json")) if st.is_dir() else []
    return out


if __name__ == "__main__":
    raise SystemExit(main())
