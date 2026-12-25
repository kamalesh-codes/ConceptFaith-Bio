"""ConceptFaith-Bio — PG-CBM pre-registered ablation audit (protocol v2.0 §5 rows 1–5).

Inputs: private dataset ``kamaleshcodes/conceptfaith-bio-pgcbm-audit-inputs``
(7 PG-CBM outer stages, frozen comparator OOF artifacts, cached frozen Λ parts).

Outputs under /kaggle/working/audit:
* ``h1_lambda_ablations.json`` — Λ (1,000 label permutations, 10,000 compound-
  cluster bootstrap draws) for vCBM (reused cached parts) and the five
  primary-split PG-CBM variants (primary + λ_ld=0, λ_sc=0, HSIC surrogate,
  shuffled-SC), with paired ΔΛ vs vCBM; plus S2 quadratic null backfill.
* ``variant_h3/`` — H3 directional-link concordance for each variant
  (model_activation / true_concept / attribution), 2,000 bootstrap, 1,000 perm.
* ``stage_summary.json`` + ``pgcbm_ablation_audit_outputs.zip``.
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
STAGES = ["primary", "ablate_ld0", "ablate_sc0", "ablate_hsic", "ablate_shuffle_sc"]
VARIANT_MODELS = [f"PG-CBM_{s}" for s in STAGES]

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
    for sub, dst_root in [("pgcbm_runs", ROOT / "experiments/pgcbm_runs"),
                          ("runs", ROOT / "experiments/runs")]:
        src_root = inputs / sub
        dst_root.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_root.rglob("*")):
            if p.is_file():
                dst = dst_root / p.relative_to(src_root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                copied[sub] += 1
    cache = WORK / "lambda_ablation_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for p in sorted((inputs / "lambda_cache").glob("*.json")):
        shutil.copy2(p, cache / p.name)
        copied["lambda_cache"] += 1
    print("copied inputs:", copied, flush=True)
    return copied


def build_ablation_runs_dir() -> Path:
    """One runs dir with frozen vCBM concepts + one concepts file per variant."""
    d = WORK / "lambda_ablation_runs"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "experiments/runs/primary/vCBM_oof_concepts.csv",
                 d / "vCBM_oof_concepts.csv")
    for stage, model in zip(STAGES, VARIANT_MODELS):
        src = ROOT / f"experiments/pgcbm_runs/{stage}/PG-CBM_oof_concepts.csv"
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, d / f"{model}_oof_concepts.csv")
    return d


def zip_audit() -> Path:
    zpath = WORK / "pgcbm_ablation_audit_outputs.zip"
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

    # 5. full tests (zero skips)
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

    # 6. Λ for vCBM + five pre-registered primary-split PG-CBM variants
    runs_dir = build_ablation_runs_dir()
    lam_out = AUDIT / "h1_lambda_ablations.json"
    cache = WORK / "lambda_ablation_cache"
    n_jobs = max(1, min(4, os.cpu_count() or 1))
    rc = sh([
        PY, str(ROOT / "scripts" / "run_lambda_metric.py"),
        "--runs-dir", str(runs_dir),
        "--models", "vCBM," + ",".join(VARIANT_MODELS),
        "--baseline", "vCBM",
        "--n-perm", "1000",
        "--n-boot", "10000",
        "--n-jobs", str(n_jobs),
        "--out", str(lam_out),
        "--cache-dir", str(cache),
    ], cwd=ROOT)
    stage["lambda_ablations"] = {"exit": rc, "out": str(lam_out), "n_jobs": n_jobs}

    # 7. S2 quadratic permutation-null backfill
    rc = sh([
        PY, str(ROOT / "scripts" / "backfill_lambda_s2_null.py"),
        "--json", str(lam_out),
        "--runs-dir", str(runs_dir),
    ], cwd=ROOT)
    stage["s2_null_backfill"] = {"exit": rc}

    # 8. H3 biological-validity audit for every variant
    h3_dir = AUDIT / "variant_h3"
    rc = sh([
        PY, str(ROOT / "scripts" / "run_pgcbm_variant_audit.py"),
        "--stages", ",".join(STAGES),
        "--n-boot", "2000",
        "--n-perm", "1000",
        "--out-dir", str(h3_dir),
    ], cwd=ROOT)
    stage["variant_h3"] = {"exit": rc, "out_dir": str(h3_dir)}

    # 9. summary + zip
    summary: dict = {"stages": stage, "audit_dir": str(AUDIT),
                     "variant_models": VARIANT_MODELS}
    try:
        if lam_out.exists():
            lam = json.loads(lam_out.read_text())
            summary["config"] = lam.get("config")
            summary["models"] = {m: {
                "lambda_mean": q.get("lambda_mean"),
                "lambda_sd": q.get("lambda_sd"),
                "null_q95": q.get("null", {}).get("lambda_q95"),
                "p_perm": q.get("p_perm"),
                "leakage_present": q.get("leakage_present"),
                "ci95": q.get("bootstrap", {}).get("ci95"),
                "macro_f1_probe_mean": q.get("probe_macro_f1_mean"),
                "quadratic": q.get("quadratic"),
            } for m, q in lam.get("models", {}).items()}
            summary["paired_vs_vCBM"] = {
                m: {"delta_lambda": p.get("delta_lambda"),
                    "ci95": p.get("bootstrap_ci95"),
                    "reduces_leakage": p.get("reduces_leakage")}
                for m, p in lam.get("paired", {}).items()
            }
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        hp = h3_dir / "variant_h3_summary.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            summary["variant_h3"] = {
                s: {
                    k: {
                        "concordance": v[k].get("concordance_oriented_auc_gt_0.5"),
                        "mean_oriented_auc": v[k].get("mean_oriented_auc"),
                        "p_perm": v[k].get("permutation_null_mean_oriented", {}).get("p_perm_ge_observed"),
                    } for k in ("model_activation", "true_concept", "attribution")
                } for s, v in h.get("stages", {}).items()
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
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print("STAGE DONE", flush=True)
    return 0 if tests_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
