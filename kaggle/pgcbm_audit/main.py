"""ConceptFaith-Bio — PG-CBM frozen audit core (protocol v2.0 §4) on Kaggle CPU.

Inputs: private dataset ``kamaleshcodes/conceptfaith-bio-pgcbm-audit-inputs``
containing the frozen PG-CBM outer OOF outputs (7 stages), comparator OOF
artifacts (primary/random/plate), primary checkpoints for the jitter diagnostic,
and cached frozen Λ parts for vCBM/mCBM.

Stages (all outputs under /kaggle/working/audit):
1. clone public repo (latest main)
2. install requirements
3. copy audit dataset into the repo layout (no overwrite of git-tracked files)
4. fetch public profile inputs (BBBC021 metadata + 632-well mean profiles)
5. full unit test suite (zero skips)
6. H1–H4 primary audit for CO-TRUE/vCBM/mCBM/PG-CBM (frozen scripts + PG-CBM support)
7. H3 secondary attribution concordance (primary)
8. H5 jitter robustness (BB-LR/BB-MLP/vCBM/mCBM/PG-CBM)
9. H5 split-regime comparison (random/plate vs primary; PG-CBM included)
10. pre-registered M2 / S1 / variant performance summary
11. primary Λ (residual-probe leakage) for vCBM/mCBM/PG-CBM:
    1,000 permutations, 10,000 compound-cluster bootstrap draws, cached vCBM/mCBM parts
12. stage_summary.json + zip of audit outputs
"""
from __future__ import annotations

import glob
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
PRIMARY = AUDIT / "primary"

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


def find_inputs() -> Path:
    base = Path("/kaggle/input")
    # Kaggle script-kernel datasets mount under
    # /kaggle/input/datasets/<owner>/<slug>/...; be layout-agnostic.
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


def copy_inputs(inputs: Path) -> dict:
    copied = {"pgcbm_runs": 0, "runs": 0, "lambda_cache": 0}
    # PG-CBM outputs
    src_pg = inputs / "pgcbm_runs"
    dst_pg = ROOT / "experiments" / "pgcbm_runs"
    dst_pg.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_pg.rglob("*")):
        if p.is_file():
            dst = dst_pg / p.relative_to(src_pg)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied["pgcbm_runs"] += 1
    # comparator frozen run artifacts
    src_runs = inputs / "runs"
    dst_runs = ROOT / "experiments" / "runs"
    dst_runs.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_runs.rglob("*")):
        if p.is_file():
            dst = dst_runs / p.relative_to(src_runs)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied["runs"] += 1
    # cached Lambda parts (vCBM/mCBM)
    cache = WORK / "lambda_cache_primary"
    cache.mkdir(parents=True, exist_ok=True)
    for p in sorted((inputs / "lambda_cache").glob("*.json")):
        shutil.copy2(p, cache / p.name)
        copied["lambda_cache"] += 1
    print("copied inputs:", copied, flush=True)
    return copied


def build_lambda_runs_dir() -> Path:
    d = WORK / "lambda_primary"
    d.mkdir(parents=True, exist_ok=True)
    for m in ["vCBM", "mCBM"]:
        shutil.copy2(ROOT / f"experiments/runs/primary/{m}_oof_concepts.csv",
                     d / f"{m}_oof_concepts.csv")
    shutil.copy2(ROOT / "experiments/pgcbm_runs/primary/PG-CBM_oof_concepts.csv",
                 d / "PG-CBM_oof_concepts.csv")
    return d


def zip_audit() -> Path:
    zpath = WORK / "pgcbm_audit_outputs.zip"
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
    PRIMARY.mkdir(parents=True, exist_ok=True)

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

    # 3. audit dataset
    try:
        inputs = find_inputs()
        print("audit inputs:", inputs, flush=True)
        stage["copy_inputs"] = copy_inputs(inputs)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        stage["copy_inputs"] = {"error": f"{type(exc).__name__}: {exc}"}
        return 1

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

    # 6. H1–H4 primary audit
    rc = sh([
        PY, str(ROOT / "scripts" / "compute_faithfulness_metrics.py"),
        "--mode", "primary", "--only", "h1,h2,h3,h4",
        "--models", "CO-TRUE,vCBM,mCBM,PG-CBM",
        "--out-dir", str(PRIMARY),
    ], cwd=ROOT)
    stage["h1_h4_primary"] = {"exit": rc, "out_dir": str(PRIMARY)}

    # 7. H3 secondary attribution concordance
    rc = sh([
        PY, str(ROOT / "scripts" / "compute_h3_secondary.py"),
        "--models", "CO-TRUE,vCBM,mCBM,PG-CBM",
        "--out-dir", str(PRIMARY),
    ], cwd=ROOT)
    stage["h3_secondary"] = {"exit": rc}

    # 8. H5 jitter robustness
    rc = sh([
        PY, str(ROOT / "scripts" / "run_robustness_jitter.py"),
        "--models", "BB-LR,BB-MLP,vCBM,mCBM,PG-CBM",
        "--out-dir", str(PRIMARY),
    ], cwd=ROOT)
    stage["h5_jitter"] = {"exit": rc}

    # 9. H5 split-regime comparison
    rc = sh([
        PY, str(ROOT / "scripts" / "compare_modes.py"),
        "--models", "vCBM,mCBM,PG-CBM,CO-TRUE",
        "--out-dir", str(AUDIT),
    ], cwd=ROOT)
    stage["h5_compare_modes"] = {"exit": rc}

    # 10. M2 / S1 / variant performance summary
    rc = sh([
        PY, str(ROOT / "scripts" / "run_pgcbm_audit_summary.py"),
        "--n-boot", "10000",
        "--out", str(AUDIT / "pgcbm_audit_summary.json"),
    ], cwd=ROOT)
    stage["summary_m2_s1"] = {"exit": rc,
                              "out": str(AUDIT / "pgcbm_audit_summary.json")}

    # 11. Primary Lambda metric (vCBM, mCBM, PG-CBM; cached vCBM/mCBM parts)
    runs_dir = build_lambda_runs_dir()
    lam_out = PRIMARY / "h1_lambda.json"
    n_jobs = max(1, min(4, os.cpu_count() or 1))
    rc = sh([
        PY, str(ROOT / "scripts" / "run_lambda_metric.py"),
        "--runs-dir", str(runs_dir),
        "--models", "vCBM,mCBM,PG-CBM",
        "--baseline", "vCBM",
        "--n-perm", "1000",
        "--n-boot", "10000",
        "--n-jobs", str(n_jobs),
        "--out", str(lam_out),
        "--cache-dir", str(WORK / "lambda_cache_primary"),
    ], cwd=ROOT)
    stage["lambda_primary"] = {"exit": rc, "out": str(lam_out),
                               "n_jobs": n_jobs}

    # 11b. S2 quadratic permutation-null backfill (cheap; same fixed perms)
    rc = sh([
        PY, str(ROOT / "scripts" / "backfill_lambda_s2_null.py"),
        "--json", str(lam_out),
        "--runs-dir", str(runs_dir),
    ], cwd=ROOT)
    stage["s2_null_backfill"] = {"exit": rc}

    # 12. key summary + zip
    summary: dict = {"stages": stage, "audit_dir": str(AUDIT)}
    try:
        if lam_out.exists():
            lam = json.loads(lam_out.read_text())
            summary["lambda"] = {
                "config": lam.get("config"),
                "models": {m: {
                    "lambda_mean": q.get("lambda_mean"),
                    "lambda_sd": q.get("lambda_sd"),
                    "null_q95": q.get("null", {}).get("lambda_q95"),
                    "p_perm": q.get("p_perm"),
                    "ci95": q.get("bootstrap", {}).get("ci95"),
                    "leakage_present": q.get("leakage_present"),
                } for m, q in lam.get("models", {}).items()},
                "paired": {m: {
                    "delta_lambda": p.get("delta_lambda"),
                    "ci95": p.get("bootstrap_ci95"),
                    "reduces_leakage": p.get("reduces_leakage"),
                } for m, p in lam.get("paired", {}).items()},
                "s2_quadratic": {m: q.get("quadratic")
                                 for m, q in lam.get("models", {}).items()},
            }
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        sp = AUDIT / "pgcbm_audit_summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            summary["m2"] = s.get("m2_non_inferiority")
            summary["s1"] = {m: v.get("point") for m, v in s.get("s1_delta_leak", {}).items()}
            summary["perf"] = {m: {"macro_f1_mean": v.get("macro_f1_12_mean"),
                                   "macro_f1_sd": v.get("macro_f1_12_sd")}
                               for m, v in s.get("model_performance", {}).items()}
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        hp = PRIMARY / "h1_concept_leakage.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            summary["h1_gap_PG_minus_CO_TRUE"] = h.get("gaps", {}).get(
                "Delta_leak_PG-CBM_vs_CO-TRUE")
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
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("STAGE DONE", flush=True)
    return 0 if tests_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
