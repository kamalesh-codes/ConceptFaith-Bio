"""ConceptFaith-Bio — profile-level extras on Kaggle (CPU kernel).

Full six-model profile grid on the primary compound-grouped split, the
pre-registered section-8 ablations and the H1 audit (per-seed Delta_leak and
the early-stopped multi-seed residual probe).

Notes
-----
v1 of this kernel trained only vCBM/mCBM/IB-CBM and ran the ablations, then
stopped at the audit: ``audit_h1`` needs ``CO-TRUE_oof_probs.csv`` in the same
run dir (for Delta_leak) plus vCBM/mCBM checkpoints (residual probe). Training
all six models in the same session fixes that; every stage is resumable through
the package's part caches, so re-running skips completed (fold, seed) parts.

Sequence:
1. clone the public repository `https://github.com/kamalesh-codes/ConceptFaith-Bio`
2. install requirements (keeps the preinstalled torch build)
3. `fetch_inputs` — public BBBC021 metadata + profile table
4. `train_profile` — BB-LR, BB-MLP, CO-TRUE, vCBM, mCBM, IB-CBM (4 folds x 5 seeds)
5. `run_ablations` — section-8 variants on CO-TRUE
6. `audit_h1` — Delta_leak by seed + residual probe (vCBM, mCBM)
7. compact `stage_summary.json`
"""
from __future__ import annotations

import json
import os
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
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(WORK / "outputs")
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


def main() -> int:
    results: dict = {}
    print("python", sys.version, flush=True)

    if not ROOT.is_dir():
        stage("clone", f"git clone --depth 1 {REPO} {ROOT}", results)
    else:
        results["clone"] = {"exit": 0, "note": "already present"}
    sh(f"git -C {ROOT} log --oneline -1")

    stage("pip", f'"{PY}" -m pip install -q -r {ROOT}/requirements.txt', results)
    stage(
        "fetch_inputs",
        f'"{PY}" -m conceptfaith.cli.fetch_inputs --config-name experiment/train_profile_primary',
        results,
    )

    models = "BB-LR,BB-MLP,CO-TRUE,vCBM,mCBM,IB-CBM"
    stage(
        "train_all",
        f'"{PY}" -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary --models {models}',
        results,
    )
    stage(
        "ablations",
        f'"{PY}" -m conceptfaith.cli.run_ablations --config-name experiment/ablations --variants all --models CO-TRUE',
        results,
    )
    stage(
        "audit_h1",
        f'"{PY}" -m conceptfaith.cli.audit_h1 --config-name experiment/audit_h1 --models vCBM,mCBM --seeds 0,1,2',
        results,
    )

    out_root = WORK / "outputs"
    summary: dict = {"stages": results, "output_root": str(out_root), "runs": {}}
    for run_dir in sorted(p for p in out_root.iterdir() if p.is_dir()) if out_root.is_dir() else []:
        entry: dict = {}
        for f in sorted(run_dir.glob("oof_status/*.json")):
            try:
                d = json.loads(f.read_text())
                entry[f.stem] = {
                    "n_parts_completed": d.get("n_parts_completed"),
                    "n_parts_expected": d.get("n_parts_expected"),
                    "complete": d.get("complete"),
                }
            except Exception as exc:  # noqa: BLE001
                entry[f.stem] = {"error": str(exc)}
        for extra in ("h1_delta_leak_by_seed.json", "h1_residual_probe.json"):
            if (run_dir / extra).exists():
                entry[extra] = {"bytes": (run_dir / extra).stat().st_size}
        summary["runs"][run_dir.name] = entry
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
