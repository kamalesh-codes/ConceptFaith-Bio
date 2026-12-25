"""ConceptFaith-Bio — pre-registered H1 leakage metric Λ on Kaggle (CPU kernel).

Runs the full pre-registered Λ computation (protocol v1.1 §5.1 / v2.0 §4.1) for the
available concept-layer models (vCBM, mCBM; 5 seeds, primary compound-grouped
split) and the complete unit test suite with zero skips.

Inputs: private dataset ``kamaleshcodes/conceptfaith-bio-oof-concepts`` with
``vCBM_oof_concepts.csv`` and ``mCBM_oof_concepts.csv`` (5 seeds × 302 treated
wells; copied into ``experiments/runs/primary/`` of the cloned repo).

Stages
1. clone public repo ``https://github.com/kamalesh-codes/ConceptFaith-Bio`` (latest)
2. pip install requirements
3. copy dataset OOF concept CSVs into ``experiments/runs/primary/`` so the
   frozen-reference regression tests run (no skips) and the Λ script finds inputs
4. ``python -m unittest discover -s tests -v`` — all tests, fail if any skip
5. ``scripts/run_lambda_metric.py --models vCBM,mCBM --n-perm 1000 --n-boot 10000``
   (per (model, seed) part cached under /kaggle/working/lambda_cache; parts run in
   parallel processes, BLAS threads pinned to 1)
6. write ``/kaggle/working/h1_lambda.json`` + ``stage_summary.json``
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
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = "https://github.com/kamalesh-codes/ConceptFaith-Bio.git"
ROOT = WORK / "ConceptFaith-Bio"
PY = sys.executable

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["PYTHONUNBUFFERED"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None,
       env: dict | None = None) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    e = dict(os.environ)
    if env:
        e.update(env)
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=e)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
    with open(log_path, "w") as fh:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=e,
                           stdout=fh, stderr=subprocess.STDOUT)
    print(f"[exit {r.returncode} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return r.returncode


def main() -> int:
    results: dict = {"stages": {}}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    # tests use /tmp/opencode for temp dirs on the local machine; create it on Kaggle
    os.makedirs("/tmp/opencode", exist_ok=True)

    # 1. clone repo
    if not ROOT.is_dir():
        rc = sh(["git", "clone", "--depth", "1", REPO, str(ROOT)])
        results["stages"]["clone"] = {"exit": rc}
        if rc != 0:
            return 1
    else:
        results["stages"]["clone"] = {"exit": 0, "note": "already present"}
    sh(["git", "-C", str(ROOT), "log", "--oneline", "-1"])

    # 2. install requirements (torch etc. preinstalled on Kaggle; keep it)
    rc = sh([PY, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
    results["stages"]["pip"] = {"exit": rc}

    # 3. copy dataset OOF concepts into the repo's experiments/runs/primary
    runs = ROOT / "experiments" / "runs" / "primary"
    runs.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in sorted(glob.glob("/kaggle/input/**/*_oof_concepts.csv", recursive=True)):
        dst = runs / Path(p).name
        if not dst.exists():
            shutil.copy2(p, dst)
        copied.append(Path(p).name)
    results["oof_inputs"] = copied
    print("oof inputs copied:", copied, flush=True)
    if not copied:
        print("ERROR: no *_oof_concepts.csv found under /kaggle/input", flush=True)
        return 1

    # 4. full test suite, zero skips
    testlog = WORK / "tests.log"
    rc = sh([PY, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT, log_path=testlog)
    text = testlog.read_text(errors="replace")
    tail = "\n".join(text.splitlines()[-25:])
    print("\n---- tests tail ----\n" + tail + "\n-------------------", flush=True)
    skipped = "skipped=" in text
    tests_ok = (rc == 0) and not skipped
    results["stages"]["tests"] = {
        "exit": rc, "skipped_present": skipped, "ok": tests_ok,
        "log": str(testlog),
    }
    if not tests_ok:
        print("ERROR: test stage failed or had skipped tests", flush=True)

    # 5. Lambda metric (vCBM, mCBM, 5 seeds; 1000 perms, 10,000 bootstraps)
    out_json = WORK / "h1_lambda.json"
    cache = WORK / "lambda_cache"
    n_jobs = max(1, min(8, os.cpu_count() or 1))
    cmd = [
        PY, str(ROOT / "scripts" / "run_lambda_metric.py"),
        "--runs-dir", str(runs),
        "--models", "vCBM,mCBM",
        "--n-perm", "1000",
        "--n-boot", "10000",
        "--n-jobs", str(n_jobs),
        "--out", str(out_json),
        "--cache-dir", str(cache),
    ]
    rc2 = sh(cmd, cwd=ROOT)
    results["stages"]["lambda_metric"] = {"exit": rc2, "n_jobs": n_jobs,
                                         "out": str(out_json)}

    summary: dict = {"stages": results["stages"], "oof_inputs": copied,
                     "lambda": None, "tests_tail": tail}
    if out_json.exists():
        try:
            lam = json.loads(out_json.read_text())
            summary["lambda"] = {
                "models": {m: {
                    "lambda_mean": q["lambda_mean"], "lambda_sd": q["lambda_sd"],
                    "null_q95": q["null"]["lambda_q95"], "p_perm": q["p_perm"],
                    "ci95": q["bootstrap"]["ci95"],
                    "leakage_present": q["leakage_present"],
                } for m, q in lam["models"].items()},
                "paired": {m: {
                    "delta_lambda": p["delta_lambda"],
                    "ci95": p["bootstrap_ci95"],
                    "reduces_leakage": p["reduces_leakage"],
                } for m, p in lam["paired"].items()},
            }
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE DONE", flush=True)
    return 0 if (tests_ok and rc2 == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
