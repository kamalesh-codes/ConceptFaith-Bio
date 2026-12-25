"""ConceptFaith-Bio — PG-CBM outer training (primary + pre-registered ablations) on Kaggle GPU (T4 x2).

Protocol v2.0 (``experiments/protocol_v2_method_prep.md`` §5 ablation matrix). Weights were
selected on inner folds only by the completed pilot (``pgcbm_pilot.json``):
**lambda_ld = 1.0, lambda_supcon = 0.1**.

Sequence:
1. clone the public repo (latest commit)
2. install requirements
3. copy the private OOF-concepts dataset into experiments/runs/primary so the frozen
   reference regression tests run (zero skips)
4. fetch_inputs (public BBBC021 metadata + 632-well mean profiles)
5. full unit test suite (fail-on-skip)
6. seven training stages (4 outer folds x 5 seeds, resumable parts), each a separate
   run directory under /kaggle/working/outputs:
   * pgcbm_primary                 lambda_ld=1.0  lambda_supcon=0.1
   * pgcbm_ablate_ld0              lambda_ld=0.0  lambda_supcon=0.1
   * pgcbm_ablate_sc0              lambda_ld=1.0  lambda_supcon=0.0
   * pgcbm_ablate_hsic             lambda_ld=1.0  lambda_supcon=0.1  ld_surrogate=hsic
   * pgcbm_ablate_shuffle_sc       lambda_ld=1.0  lambda_supcon=0.1  shuffle_supcon_labels=true
   * pgcbm_random                  split=random    lambda_ld=1.0  lambda_supcon=0.1
   * pgcbm_plate                   split=plate     lambda_ld=1.0  lambda_supcon=0.1
7. /kaggle/working/stage_summary.json with per-run completion + seed-0 macro-F1 +
   the stored model config receipt (lambda values / surrogate / shuffle flag).

Live monitoring (non-fatal, not used for any analysis decision):
* tqdm bars are forced on in the subprocess logs via ``CONCEPTFAITH_PROGRESS=1``
  (outer fit loop + per-epoch bar); training subprocess output is streamed to the
  kernel log as well as saved in ``/kaggle/working/train_<run>.log``.
* W&B: when the Kaggle secret ``WANDB_API_KEY`` is readable from
  ``kaggle_secrets.UserSecretsClient`` (UI-attached secret), the key is exported to
  the training subprocesses (never printed, never written to disk) and each stage
  logs to project ``conceptfaith-bio``, group ``pgcbm-outer``, tags
  ``[pgcbm-outer, <stage>, split-<split>]``. One W&B run per stage (7 per launch);
  the custom x-axis is ``epoch``. If the secret is unavailable, training still runs
  with ``wandb.enabled=false``.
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
OUT = WORK / "outputs"
WANDB_PROJECT = "conceptfaith-bio"
WANDB_GROUP = "pgcbm-outer"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(WORK / "data")
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(OUT)
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["CONCEPTFAITH_PROGRESS"] = "1"

# (stage, run_name, overrides)
RUNS = [
    ("primary", "pgcbm_primary", ["model.lambda_ld=1.0", "model.lambda_supcon=0.1"]),
    ("ablate_ld0", "pgcbm_ablate_ld0", ["model.lambda_ld=0.0", "model.lambda_supcon=0.1"]),
    ("ablate_sc0", "pgcbm_ablate_sc0", ["model.lambda_ld=1.0", "model.lambda_supcon=0.0"]),
    ("ablate_hsic", "pgcbm_ablate_hsic",
     ["model.lambda_ld=1.0", "model.lambda_supcon=0.1", "model.ld_surrogate=hsic"]),
    ("ablate_shuffle_sc", "pgcbm_ablate_shuffle_sc",
     ["model.lambda_ld=1.0", "model.lambda_supcon=0.1", "model.shuffle_supcon_labels=true"]),
    ("random", "pgcbm_random", ["split=random", "model.lambda_ld=1.0", "model.lambda_supcon=0.1"]),
    ("plate", "pgcbm_plate", ["split=plate", "model.lambda_ld=1.0", "model.lambda_supcon=0.1"]),
]


def _setup_wandb() -> dict:
    """Export WANDB_API_KEY from the Kaggle user secret when available (never printed)."""
    info: dict = {"enabled": False, "key_source": None, "project": WANDB_PROJECT, "group": WANDB_GROUP}
    if os.environ.get("WANDB_API_KEY"):
        info.update(enabled=True, key_source="env")
    else:
        try:
            from kaggle_secrets import UserSecretsClient

            key = UserSecretsClient().get_secret("WANDB_API_KEY")
            if key:
                os.environ["WANDB_API_KEY"] = key
                info.update(enabled=True, key_source="kaggle_secret")
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    if not info["enabled"]:
        print("[wandb] WANDB_API_KEY unavailable; training runs use wandb.enabled=false", flush=True)
    else:
        print(f"[wandb] key loaded from {info['key_source']}; project={WANDB_PROJECT} group={WANDB_GROUP}",
              flush=True)
    return info


def _split_tag(overrides: list[str]) -> str:
    for o in overrides:
        if o.startswith("split="):
            return o.split("=", 1)[1]
    return "primary"


def sh(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None,
       stream: bool = False) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    if log_path is None:
        r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        print(f"[exit {r.returncode} in {time.time() - t0:.1f}s]", flush=True)
        return r.returncode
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
                # Forward chunks (including tqdm \r updates) to the Kaggle kernel log
                # while keeping the exact bytes in the per-stage log file.
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except Exception:  # noqa: BLE001
                    print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
        rc = proc.wait()
    print(f"[exit {rc} in {time.time() - t0:.1f}s] log={log_path}", flush=True)
    return rc


def _seed0_macro_f1(run_dir: Path) -> float | None:
    """Seed-0 pooled treated 12-class macro-F1 (same rule as ProfileRunner._assemble)."""
    path = run_dir / "PG-CBM_oof_probs.csv"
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


def _run_summary(run_dir: Path) -> dict:
    entry: dict = {"run_dir": str(run_dir)}
    status_path = run_dir / "oof_status" / "PG-CBM.json"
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
    entry["seed0_macro_f1_12"] = _seed0_macro_f1(run_dir)
    # config receipt: first completed-part marker meta (lambda values actually used)
    markers = sorted((run_dir / "completed").glob("PG-CBM_fold*_seed*.json"))
    if markers:
        try:
            m = json.loads(markers[0].read_text()).get("meta", {})
            entry["config_receipt"] = {
                k: m.get(k) for k in
                ("lambda_ld", "lambda_supcon", "supcon_temp", "ld_surrogate",
                 "shuffle_supcon_labels", "best_epoch")
            }
        except Exception as exc:  # noqa: BLE001
            entry["config_receipt"] = {"error": str(exc)}
    return entry


def main() -> int:
    stages: dict = {}
    print("python", sys.version, "cpu_count", os.cpu_count(), flush=True)
    os.makedirs("/tmp/opencode", exist_ok=True)
    wandb_info = _setup_wandb()
    stages["wandb"] = wandb_info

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

    # 3. copy private OOF concepts so frozen-reference tests run (no skips)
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
                    "--config-name", "experiment/train_profile_pgcbm"], cwd=ROOT)
    }

    # 5. full unit test suite, zero skips
    testlog = WORK / "tests.log"
    rc = sh([PY, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT, log_path=testlog)
    text = testlog.read_text(errors="replace")
    tail = "\n".join(text.splitlines()[-25:])
    skipped = "skipped=" in text
    tests_ok = (rc == 0) and not skipped
    stages["tests"] = {"exit": rc, "skipped_present": skipped, "ok": tests_ok, "log": str(testlog)}
    print("\n---- tests tail ----\n" + tail + "\n-------------------", flush=True)
    if not tests_ok:
        print("ERROR: test stage failed or had skipped tests; stopping before training", flush=True)

    # 6. training runs (only if tests passed)
    run_results: dict = {}
    if tests_ok:
        for stage_name, run_name, overrides in RUNS:
            cmd = [
                PY, "-m", "conceptfaith.cli.train_profile",
                "--config-name", "experiment/train_profile_pgcbm",
                "--models", "PG-CBM",
                "--run-name", run_name,
            ]
            for o in overrides:
                cmd += ["--set", o]
            if wandb_info["enabled"]:
                tags = [WANDB_GROUP, stage_name, f"split-{_split_tag(overrides)}"]
                for w in ("wandb=online", f"wandb.project={WANDB_PROJECT}",
                          f"wandb.group={WANDB_GROUP}", f"wandb.tags=[{','.join(tags)}]"):
                    cmd += ["--set", w]
            else:
                cmd += ["--set", "wandb.enabled=false"]
            log_path = WORK / f"train_{run_name}.log"
            rc = sh(cmd, cwd=ROOT, log_path=log_path, stream=True)
            entry = {"exit": rc, "log": str(log_path)}
            try:
                entry.update(_run_summary(OUT / run_name))
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                entry["summary_error"] = True
            run_results[stage_name] = entry
            print(f"[train {stage_name}] {json.dumps(entry, default=str)[:800]}", flush=True)

    summary = {"stages": stages, "tests_tail": tail, "runs": run_results}
    (WORK / "stage_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== stage summary ===", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("STAGE DONE", flush=True)
    all_ok = tests_ok and all(v.get("exit") == 0 for v in run_results.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
