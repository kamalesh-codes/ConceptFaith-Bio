"""ConceptFaith-Bio — diagnostic D1: fixed-probe compound-cluster bootstrap for Λ.

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 (descriptive diagnostic;
no decision rule changes).  Inputs: the private dataset
``kamaleshcodes/conceptfaith-bio-pgcbm-audit-inputs`` (PG-CBM OOF runs + frozen
comparator OOF runs).

Stages:
1. clone the public repo (latest main)
2. install requirements
3. copy private inputs (pgcbm_runs + frozen runs)
4. fetch public profile inputs
5. full unit test suite (zero skips)
6. D1 diagnostic (n_boot = 10,000, frozen draw matrix seed 20261225) for the 7 models:
   vCBM, mCBM, PG-CBM primary, λ_ld=0, λ_sc=0, HSIC surrogate, shuffled-SC
7. stage_summary.json + zip under /kaggle/working/audit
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
AUDIT = WORK / "audit"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(WORK / "data")
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(WORK / "outputs")
os.environ["PYTHONUNBUFFERED"] = "1"


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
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
    cands = sorted(p for p in base.rglob("audit_inputs") if p.is_dir())
    if cands:
        return cands[0]
    zips = sorted(base.rglob("audit_inputs.zip"))
    if zips:
        import zipfile as _zip
        dst = Path("/tmp/opencode") / "audit_inputs_unzipped"
        if not (dst / "audit_inputs").is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            with _zip.ZipFile(zips[0]) as zf:
                print(f"extracting {zips[0]} -> {dst}", flush=True)
                zf.extractall(dst)
        return dst / "audit_inputs"
    listing = [str(p) for p in base.rglob("*")][:40]
    raise FileNotFoundError(f"audit_inputs not found under /kaggle/input; listing={listing}")


def copy_concepts(inputs: Path) -> dict:
    """Copy only the OOF-concept CSVs the diagnostic needs."""
    copied = []
    dst_runs = ROOT / "experiments/runs/primary"
    dst_runs.mkdir(parents=True, exist_ok=True)
    for m in ("vCBM", "mCBM"):
        src = inputs / "runs/primary" / f"{m}_oof_concepts.csv"
        if src.exists():
            shutil.copy2(src, dst_runs / f"{m}_oof_concepts.csv")
            copied.append(str(src))
    for stage in ("primary", "ablate_ld0", "ablate_sc0", "ablate_hsic", "ablate_shuffle_sc"):
        src = inputs / "pgcbm_runs" / stage / "PG-CBM_oof_concepts.csv"
        if src.exists():
            d = ROOT / "experiments/pgcbm_runs" / stage
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / "PG-CBM_oof_concepts.csv")
            copied.append(str(src))
    print(f"copied {len(copied)} concept CSVs", flush=True)
    return {"n_copied": len(copied)}


def zip_audit() -> Path:
    zpath = WORK / "lambda_fixedprobe_outputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(AUDIT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK))
    return zpath


def main() -> int:
    stage: dict = {}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    os.makedirs("/tmp/opencode", exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)

    if not ROOT.is_dir():
        rc = sh(["git", "clone", "--depth", "1", REPO, str(ROOT)])
        stage["clone"] = {"exit": rc}
        if rc != 0:
            return 1
    else:
        stage["clone"] = {"exit": 0}
    sh(["git", "-C", str(ROOT), "log", "--oneline", "-1"])

    rc = sh([PY, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
    stage["pip"] = {"exit": rc}

    try:
        inputs = find_inputs()
        print("audit inputs:", inputs, flush=True)
        stage["copy_inputs"] = copy_concepts(inputs)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        stage["copy_inputs"] = {"error": f"{type(exc).__name__}: {exc}"}
        return 1

    rc = sh([PY, "-m", "conceptfaith.cli.fetch_inputs",
             "--config-name", "experiment/train_profile_pgcbm"], cwd=ROOT)
    stage["fetch_inputs"] = {"exit": rc}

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

    out_dir = AUDIT / "lambda_bootstrap_diagnostic"
    if tests_ok:
        rc = sh([
            PY, str(ROOT / "scripts" / "run_lambda_fixedprobe_diagnostic.py"),
            "--runs-dir", str(ROOT / "experiments/runs/primary"),
            "--pgcbm-runs-dir", str(ROOT / "experiments/pgcbm_runs"),
            "--out-dir", str(out_dir),
            "--n-boot", "10000",
            "--boot-seed", "20261225",
        ], cwd=ROOT)
        stage["diagnostic"] = {"exit": rc, "out_dir": str(out_dir)}
    else:
        stage["diagnostic"] = {"exit": None, "skipped": "tests failed"}

    summary: dict = {"stages": stage, "audit_dir": str(AUDIT)}
    try:
        p = out_dir / "lambda_fixedprobe_diagnostic.json"
        if p.exists():
            d = json.loads(p.read_text())
            summary["config"] = d.get("config")
            summary["models"] = {
                m: {
                    "lambda_point_mean": e.get("lambda_point_mean"),
                    "repro_abs_diff_mean": e.get("repro_abs_diff_mean"),
                    "fixed_bootstrap": e.get("fixed_bootstrap"),
                    "refit_bootstrap_stored": e.get("refit_bootstrap_stored"),
                    "paired_vs_baseline": e.get("paired_vs_baseline"),
                } for m, e in d.get("models", {}).items()
            }
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        zp = zip_audit()
        summary["zip"] = str(zp)
        summary["zip_bytes"] = zp.stat().st_size
        (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2, default=str)[:6000], flush=True)
    print("STAGE DONE", flush=True)
    ok = tests_ok and stage.get("diagnostic", {}).get("exit") == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
