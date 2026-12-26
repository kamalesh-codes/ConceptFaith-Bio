"""ConceptFaith-Bio — row 9 PG-CBM LOCO audit, PG-CBM arm (protocol v2.1, protocol.md §12).

Pre-registered 2026-12-26 BEFORE any run (protocol v2.1): leave-one-compound-out over the
38 treated compounds, frozen pipeline (`conceptfaith.cli.train_profile`, split=loco):
fold k test = all wells of held-out compound k, train = all other wells including all
330 DMSO wells. Model PG-CBM with the inner-CV-selected weights frozen at
lambda_ld = 1.0, lambda_supcon = 0.1 (tau = 0.1, class_mean LD surrogate, no shuffle),
seeds 0-4 (190 fits), frozen pipeline training protocol defaults (preprocess on fold
train rows, class weights from the full table, batch 64, lr 1e-3, wd 1e-4, max 200
epochs, patience 25, inner 3-fold seed 20261221 + 100*fold + 7, refit on all fold
training rows for the best epoch).

Stages: clone -> pip -> fetch_inputs -> full unit tests (zero skips) -> LOCO training
(resumable parts) -> stage_summary.json + essentials zip.
"""
from __future__ import annotations

import json
import os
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
OUT = WORK / "outputs"
MODEL = "PG-CBM"
RUN_NAME = "loco_pgcbm"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(WORK / "data")
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(OUT)
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["CONCEPTFAITH_PROGRESS"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None,
       stream: bool = False) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            fh.write(chunk)
            fh.flush()
            if stream:
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except Exception:  # noqa: BLE001
                    print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
        rc = proc.wait()
    print(f"[exit {rc} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return rc


def seed0_macro_f1(run_dir: Path) -> float | None:
    path = run_dir / f"{MODEL}_oof_probs.csv"
    if not path.exists():
        return None
    try:
        import numpy as np
        import pandas as pd
        from sklearn.metrics import f1_score

        df = pd.read_csv(path)
        pcols = [c for c in df.columns if c.startswith("p_")]
        sub = df[(df["seed"] == 0) & (df["moa"].astype(str) != "DMSO")]
        if not len(sub):
            return None
        probs = sub[pcols].to_numpy(dtype=float)
        dmso_idx = pcols.index("p_DMSO") if "p_DMSO" in pcols else None
        if dmso_idx is not None:
            probs[:, dmso_idx] = -np.inf
        pred = np.argmax(probs, axis=1)
        y = sub["y_true_idx"].to_numpy(dtype=int)
        labels = [i for i in range(probs.shape[1]) if i != dmso_idx] if dmso_idx is not None \
            else list(range(probs.shape[1]))
        return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return None


def zip_outputs(run_dir: Path) -> Path:
    zpath = WORK / f"{RUN_NAME}_essentials.zip"
    keep_names = (f"{MODEL}_oof_probs.csv", f"{MODEL}_oof_concepts.csv",
                  f"{MODEL}_head_weights.json", "model_training_meta.json")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in keep_names:
            p = run_dir / name
            if p.exists():
                zf.write(p, p.relative_to(WORK))
        for sub in ("oof_status", "completed"):
            d = run_dir / sub
            if d.is_dir():
                for p in sorted(d.rglob("*")):
                    if p.is_file():
                        zf.write(p, p.relative_to(WORK))
    return zpath


def copy_reference_inputs() -> dict:
    """Copy frozen vCBM/mCBM OOF concepts from the attached dataset (zero-skip tests)."""
    import shutil
    base = Path("/kaggle/input")
    dst = ROOT / "experiments/runs/primary"
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in sorted(base.rglob("*_oof_concepts.csv")):
        name = p.name
        if name not in ("vCBM_oof_concepts.csv", "mCBM_oof_concepts.csv"):
            continue
        target = dst / name
        if not target.exists():
            shutil.copy2(p, target)
        copied.append(name)
    print("reference oof concepts copied:", sorted(set(copied)), flush=True)
    return {"copied": sorted(set(copied))}


def main() -> int:
    stage: dict = {}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    os.makedirs("/tmp/opencode", exist_ok=True)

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
        stage["copy_reference_inputs"] = copy_reference_inputs()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        stage["copy_reference_inputs"] = {"error": f"{type(exc).__name__}: {exc}"}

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
        print("ERROR: tests failed or skipped; stopping before training", flush=True)

    train_log = WORK / f"train_{RUN_NAME}.log"
    if tests_ok:
        cmd = [
            PY, "-m", "conceptfaith.cli.train_profile",
            "--config-name", "experiment/train_profile_pgcbm",
            "--models", "PG-CBM",
            "--run-name", RUN_NAME,
            "--set", "split=loco",
            "--set", "model.lambda_ld=1.0",
            "--set", "model.lambda_supcon=0.1",
            "--set", "wandb.enabled=false",
        ]
        rc = sh(cmd, cwd=ROOT, log_path=train_log, stream=True)
        stage["train"] = {"exit": rc, "log": str(train_log)}
    else:
        stage["train"] = {"exit": None, "skipped": "tests failed"}

    run_dir = OUT / RUN_NAME
    entry: dict = {"run_dir": str(run_dir)}
    status_path = run_dir / "oof_status" / f"{MODEL}.json"
    if status_path.exists():
        try:
            st = json.loads(status_path.read_text())
            entry["status"] = {
                "n_parts_expected": st.get("n_parts_expected"),
                "n_parts_completed": st.get("n_parts_completed"),
                "complete": st.get("complete"),
                "n_missing": len(st.get("missing") or []),
                "missing": (st.get("missing") or [])[:8],
            }
        except Exception as exc:  # noqa: BLE001
            entry["status"] = {"error": str(exc)}
    entry["seed0_macro_f1_12"] = seed0_macro_f1(run_dir)
    summary = {"stages": stage, "run": entry}
    try:
        zp = zip_outputs(run_dir)
        summary["zip"] = str(zp)
        summary["zip_bytes"] = zp.stat().st_size
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2, default=str)[:4000], flush=True)
    print("STAGE DONE", flush=True)
    ok = tests_ok and stage.get("train", {}).get("exit") == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
