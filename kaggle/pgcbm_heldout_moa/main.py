"""ConceptFaith-Bio — PG-CBM row 8 held-out-MoA audit (protocol v2.0 §5 row 8 / §2.4).

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 BEFORE any run:
12 held-out-MoA folds (one MoA class excluded from training per fold), models vCBM
and PG-CBM (inner-CV-selected weights frozen at lambda_ld = 1.0, lambda_supcon = 0.1,
tau = 0.1), seeds 0-4, two training-set conditions (primary ``include`` = other 11 MoA
classes + all 330 DMSO wells; sensitivity ``exclude`` = 11 MoA classes only, matching
the recorded v1.0 held-out-MoA deviation). Endpoint = 22 pre-registered directional
links (oriented AUROC separating held-out MoA wells from other treated wells / DMSO),
class mean over links then macro over the 8 classes with >= 1 link; primary contrast
Delta = PG-CBM - vCBM (paired by class, 8 units), non-inferior iff 95% class-level
bootstrap CI lower bound >= -0.03; exact two-sided sign-flip permutation p.

Stages (all outputs under /kaggle/working/heldout_moa):
1. clone public repo (latest main)
2. install requirements
3. copy private ``runs`` inputs if present (so the frozen-screen regression tests run
   without skips)
4. fetch public profile inputs (BBBC021 metadata + 632-well mean profiles)
5. full unit test suite (zero skips)
6. row 8 fit grid (12 folds x 5 seeds x 2 models x 2 dmso modes; resumable per fit)
7. stage_summary.json + zip of heldout_moa outputs
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = "https://github.com/kamalesh-codes/ConceptFaith-Bio.git"
ROOT = WORK / "ConceptFaith-Bio"
PY = sys.executable
OUT = WORK / "heldout_moa"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(ROOT / "sources/downloads/data")
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(WORK / "outputs")
os.environ["PYTHONUNBUFFERED"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                           stdout=fh, stderr=subprocess.STDOUT)
    print(f"[exit {r.returncode} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return r.returncode


def find_inputs() -> Path | None:
    base = Path("/kaggle/input")
    cands = sorted(p for p in base.rglob("audit_inputs") if p.is_dir())
    if cands:
        return cands[0]
    zips = sorted(base.rglob("audit_inputs.zip"))
    if zips:
        dst = Path("/tmp/opencode") / "audit_inputs_unzipped"
        if not (dst / "audit_inputs").is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zips[0]) as zf:
                print(f"extracting {zips[0]} -> {dst}", flush=True)
                zf.extractall(dst)
        return dst / "audit_inputs"
    return None


def copy_runs(inputs: Path | None) -> dict:
    """Copy the frozen ``experiments/runs`` tree (needed by regression tests only)."""
    if inputs is None or not (inputs / "runs").is_dir():
        print("WARNING: private runs inputs not found; frozen-screen tests may skip", flush=True)
        return {"runs": 0}
    src_root = inputs / "runs"
    dst_root = ROOT / "experiments" / "runs"
    dst_root.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src_root.rglob("*")):
        if p.is_file():
            dst = dst_root / p.relative_to(src_root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            n += 1
    print(f"copied runs files: {n}", flush=True)
    return {"runs": n}


def zip_out() -> Path:
    zpath = WORK / "pgcbm_heldout_moa_outputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK))
    return zpath


def main() -> int:
    stage: dict = {}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    os.makedirs("/tmp/opencode", exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. clone
    if not ROOT.is_dir():
        rc = sh(["git", "clone", "--depth", "1", REPO, str(ROOT)])
        stage["clone"] = {"exit": rc}
        if rc != 0:
            return 1
    else:
        stage["clone"] = {"exit": 0}
    sh(["git", "-C", str(ROOT), "log", "--oneline", "-1"])

    # 2. requirements
    rc = sh([PY, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
    stage["pip"] = {"exit": rc}

    # 3. private inputs (runs for tests)
    try:
        inputs = find_inputs()
        print("audit inputs:", inputs, flush=True)
        stage["copy_inputs"] = copy_runs(inputs)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        stage["copy_inputs"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 4. public inputs
    rc = sh([PY, "-m", "conceptfaith.cli.fetch_inputs",
             "--config-name", "experiment/train_profile_pgcbm"], cwd=ROOT)
    stage["fetch_inputs"] = {"exit": rc}

    # 5. tests (zero skips)
    testlog = WORK / "tests.log"
    rc = sh([PY, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT, log_path=testlog)
    text = testlog.read_text(errors="replace")
    skipped = "skipped=" in text
    tests_ok = (rc == 0) and not skipped
    stage["tests"] = {"exit": rc, "skipped_present": skipped, "ok": tests_ok,
                      "log": str(testlog)}
    print("\n---- tests tail ----\n" + "\n".join(text.splitlines()[-20:]) +
          "\n-------------------", flush=True)
    if not tests_ok:
        print("ERROR: tests failed or skipped", flush=True)

    # 6. row 8 held-out-MoA grid
    rc = sh([
        PY, str(ROOT / "scripts" / "run_heldout_moa_pgcbm.py"),
        "--models", "vCBM,PG-CBM",
        "--seeds", "0,1,2,3,4",
        "--folds", "all",
        "--dmso-modes", "include,exclude",
        "--out-dir", str(OUT),
    ], cwd=ROOT)
    stage["row8_heldout_moa"] = {"exit": rc, "out_dir": str(OUT)}

    # 7. summary + zip
    summary: dict = {"stages": stage, "out_dir": str(OUT)}
    try:
        sp = OUT / "heldout_moa_pgcbm_summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            summary["config"] = s.get("config")
            summary["by_dmso_mode"] = s.get("by_dmso_mode")
            summary["n_fit_groups"] = s.get("n_fit_groups")
            summary["n_fits_logged"] = s.get("n_fits_logged")
            summary["elapsed_sec"] = s.get("elapsed_sec")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        zp = zip_out()
        summary["zip"] = str(zp)
        summary["zip_bytes"] = zp.stat().st_size
        (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("STAGE DONE", flush=True)
    return 0 if tests_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
