"""ConceptFaith-Bio — pre-registered PG-CBM inner-CV weight pilot on Kaggle (CPU kernel).

Runs the protocol v2.0 §3.4/§6 inner-CV pilot inside the outer training folds only:
* 4 outer folds x 3 inner compound-disjoint folds x 5 seeds
* 4 pre-registered weight combos (lambda_ld, lambda_supcon in {0.1, 1}) + vCBM reference
* selects weights by mean inner-validation macro-F1 (tie-break smaller weights)
* computes inner-fold Lambda (residual-probe macro-AUROC) per variant and applies the
  pre-registered kill criteria; outer test wells are never used.

Sequence:
1. clone the public repo (latest commit)
2. install requirements
3. copy the private OOF-concepts dataset into experiments/runs/primary so the frozen
   reference regression tests run (zero skips)
4. fetch_inputs (public BBBC021 metadata + 632-well mean profiles)
5. full unit test suite (fail-on-skip)
6. scripts/run_pgcbm_pilot.py --config-name experiment/train_profile_pgcbm
   --folds 0,1,2,3 --seeds 0,1,2,3,4 --n-boot 2000
7. write /kaggle/working/pgcbm_pilot.json + stage_summary.json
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
os.environ["CONCEPTFAITH_DATA"] = str(WORK / "data")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(WORK / "outputs")
os.environ["PYTHONUNBUFFERED"] = "1"


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
    with open(log_path, "w") as fh:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                           stdout=fh, stderr=subprocess.STDOUT)
    print(f"[exit {r.returncode} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return r.returncode


def main() -> int:
    stages: dict = {}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    os.makedirs("/tmp/opencode", exist_ok=True)

    # 1. clone repo
    if not ROOT.is_dir():
        rc = sh(["git", "clone", "--depth", "1", REPO, str(ROOT)])
        stages["clone"] = {"exit": rc}
        if rc != 0:
            return 1
    else:
        stages["clone"] = {"exit": 0, "note": "already present"}
    sh(["git", "-C", str(ROOT), "log", "--oneline", "-1"])

    # 2. install requirements (keeps the preinstalled torch build)
    stages["pip"] = {"exit": sh([PY, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])}

    # 3. copy private OOF concepts into the repo so frozen-reference tests run (no skips)
    runs = ROOT / "experiments" / "runs" / "primary"
    runs.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in sorted(glob.glob("/kaggle/input/**/*_oof_concepts.csv", recursive=True)):
        dst = runs / Path(p).name
        if not dst.exists():
            shutil.copy2(p, dst)
        copied.append(Path(p).name)
    stages["oof_inputs"] = copied
    print("oof inputs copied:", copied, flush=True)

    # 4. fetch public profile inputs
    stages["fetch_inputs"] = {
        "exit": sh([PY, "-m", "conceptfaith.cli.fetch_inputs",
                    "--config-name", "experiment/train_profile_pgcbm"],
                   cwd=ROOT)
    }

    # 5. full unit test suite, zero skips
    testlog = WORK / "tests.log"
    rc = sh([PY, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT, log_path=testlog)
    text = testlog.read_text(errors="replace")
    tail = "\n".join(text.splitlines()[-25:])
    skipped = "skipped=" in text
    tests_ok = (rc == 0) and not skipped
    stages["tests"] = {"exit": rc, "skipped_present": skipped, "ok": tests_ok, "log": str(testlog)}
    print("\n---- tests tail ----\n" + tail + "\n-------------------", flush=True)
    if not tests_ok:
        print("ERROR: test stage failed or had skipped tests; stopping before pilot", flush=True)

    # 6. pre-registered inner-CV pilot (only if tests passed)
    out_json = WORK / "pgcbm_pilot.json"
    pilot_rc = None
    if tests_ok:
        pilot_rc = sh([
            PY, str(ROOT / "scripts" / "run_pgcbm_pilot.py"),
            "--config-name", "experiment/train_profile_pgcbm",
            "--folds", "0,1,2,3",
            "--seeds", "0,1,2,3,4",
            "--cache-dir", str(WORK / "pgcbm_pilot_cache"),
            "--out", str(out_json),
            "--n-boot", "2000",
        ], cwd=ROOT)
    stages["pilot"] = {"exit": pilot_rc, "out": str(out_json)}

    summary: dict = {"stages": stages, "tests_tail": tail, "selection": None, "kill_criteria": None}
    if out_json.exists():
        try:
            s = json.loads(out_json.read_text())
            summary["selection"] = s.get("selection")
            summary["kill_criteria"] = s.get("kill_criteria")
            summary["inner_lambda"] = {
                k: {"lambda_mean": v.get("lambda_mean"), "lambda_sd_seeds": v.get("lambda_sd_seeds")}
                for k, v in s.get("inner_lambda", {}).items()
            }
            summary["inner_lambda_delta"] = s.get("inner_lambda_delta")
            summary["inner_macro_f1_delta"] = s.get("inner_macro_f1_delta")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE DONE", flush=True)
    return 0 if (tests_ok and pilot_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
