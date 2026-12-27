"""ConceptFaith-Bio — protocol v3.0 image-embedding replication of Lambda (CPU kernel).

Backbone: dinov2_b_perchannel_pct_t256

Stages
1. clone the public repo (latest main)
2. pip install requirements.txt (preinstalled torch is kept)
3. copy the frozen well-mean embeddings from the private dataset
   kamaleshcodes/conceptfaith-bio-embedding-inputs into experiments/embeddings/
4. scripts/run_embedding_models.py --backbone dinov2_b_perchannel_pct_t256 (EB-LR, EB-CBM, EB-mCBM; 5 seeds)
5. scripts/run_lambda_metric.py --runs-dir experiments/runs/image_embedding/dinov2_b_perchannel_pct_t256
     --models EB-CBM,EB-mCBM --baseline EB-CBM --n-perm 1000 --n-boot 10000 --n-jobs 3
6. zip outputs to /kaggle/working/embedding_dinov2_b_perchannel_pct_t256_outputs.zip + stage_summary.json
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

BB = "dinov2_b_perchannel_pct_t256"
WORK = Path("/kaggle/working")
REPO = "https://github.com/kamalesh-codes/ConceptFaith-Bio.git"
ROOT = WORK / "ConceptFaith-Bio"
OUT = WORK / "out"
PY = sys.executable

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["PYTHONUNBUFFERED"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"


def sh(cmd, cwd=None, log_path=None):
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[exit {r.returncode} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return r.returncode


def find_inputs() -> Path:
    base = Path("/kaggle/input")
    hits = sorted(base.rglob(f"{BB}_well_means.npz"))
    if hits:
        return hits[0].parent
    for z in sorted(base.rglob("*.zip")):
        dst = WORK / "emb_inputs"  # /kaggle/input is read-only; /tmp is fine too
        if not any(dst.rglob(f"{BB}_well_means.npz")):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dst)
        hits = sorted(dst.rglob(f"{BB}_well_means.npz"))
        if hits:
            return hits[0].parent
    raise FileNotFoundError("well-mean npz not found under /kaggle/input")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"backbone": BB, "stages": {}}

    if not ROOT.exists():
        if sh(["git", "clone", "--depth", "1", REPO, str(ROOT)]) != 0:
            summary["stages"]["clone"] = "FAILED"
            (OUT / "stage_summary.json").write_text(json.dumps(summary, indent=2))
            return 1
    summary["stages"]["clone"] = sh(["git", "-C", str(ROOT), "log", "--oneline", "-1"], log_path=OUT / "clone.log")
    summary["stages"]["pip"] = sh([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=ROOT,
                                  log_path=OUT / "pip.log")

    src = find_inputs()
    emb = ROOT / "experiments/embeddings"
    emb.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.npz"):
        shutil.copy2(f, emb / f.name)
    for f in ("embedding_data_checks.json", "PROVENANCE.txt"):
        if (src / f).exists():
            shutil.copy2(src / f, emb / f)
    summary["inputs"] = sorted(p.name for p in emb.glob("*.npz"))

    t0 = time.time()
    summary["stages"]["train"] = sh(
        [PY, "scripts/run_embedding_models.py", "--backbone", BB],
        cwd=ROOT, log_path=OUT / f"train_{BB}.log")
    summary["elapsed_train_s"] = time.time() - t0

    t0 = time.time()
    summary["stages"]["lambda"] = sh(
        [PY, "scripts/run_lambda_metric.py",
         "--runs-dir", f"experiments/runs/image_embedding/{BB}",
         "--models", "EB-CBM,EB-mCBM", "--baseline", "EB-CBM",
         "--n-perm", "1000", "--n-boot", "10000", "--n-jobs", "3",
         "--out", str(OUT / BB / "h1_lambda.json"),
         "--cache-dir", str(OUT / BB / "lambda_cache")],
        cwd=ROOT, log_path=OUT / f"lambda_{BB}.log")
    summary["elapsed_lambda_s"] = time.time() - t0

    runs = ROOT / "experiments/runs/image_embedding" / BB
    dst = OUT / BB / "runs"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("EB-CBM_oof_concepts.csv", "EB-mCBM_oof_concepts.csv",
                 "EB-CBM_oof_probs.csv", "EB-mCBM_oof_probs.csv",
                 "EB-LR_oof_probs.csv", "model_training_meta.json"):
        if (runs / name).exists():
            shutil.copy2(runs / name, dst / name)

    zp = WORK / f"embedding_{BB}_outputs.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))
    summary["zip"] = str(zp)
    (OUT / "stage_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.copy2(OUT / "stage_summary.json", WORK / f"stage_summary_{BB}.json")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
