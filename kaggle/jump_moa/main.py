"""ConceptFaith-Bio — JUMP-MOA non-dose replication (protocol v2.2).

Pre-registered 2026-12-26 in ``experiments/protocol.md`` §12 BEFORE any run:
non-dose replication of the PG-CBM concept audit on JUMP-MOA (compound
perturbations at a single dose; no dose axis), using the pinned CellProfiler
concept table ``experiments/jump_concept-features.csv`` and CC0 JUMP profile
CSVs from the Cell Painting Gallery. The JUMP inputs are downloaded BEFORE the
test stage because the new JUMP tests read those files and must not skip.

Stages (all outputs under /kaggle/working/jump_moa):
1. clone public repo (latest main)
2. install requirements
3. copy private ``runs`` inputs if present (so the frozen-screen regression tests run
   without skips)
4. download JUMP-MOA profile inputs + ensure pinned concept table
5. fetch public BBBC021 profile inputs (BBBC021 metadata + 632-well mean profiles)
6. full unit test suite (zero skips)
7. run ``scripts/run_jump_moa_pgcbm.py --arm all --stage all``
8. stage_summary.json + zip of jump_moa outputs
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
OUT = WORK / "jump_moa"

os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["CONCEPTFAITH_ROOT"] = str(ROOT)
os.environ["CONCEPTFAITH_DATA"] = str(ROOT / "sources/downloads/data")
os.environ["CONCEPTFAITH_EXPERIMENTS"] = str(ROOT / "experiments")
os.environ["CONCEPTFAITH_OUTPUTS"] = str(WORK / "outputs")
os.environ["PYTHONUNBUFFERED"] = "1"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

JUMP_DIR = ROOT / "sources" / "downloads" / "data" / "jump_moa"
WANDB_PROJECT = "conceptfaith-bio"
WANDB_GROUP = "jump-moa"
WANDB_RUN_NAME = "jump-moa-v22-all"
JUMP_BASE = "https://cellpainting-gallery.s3.amazonaws.com/cpg0002-jump-scope/source_4/workspace/profiles"
JUMP_FILES: list[tuple[str, str]] = [
    ("Scope1_Yokogawa_Japan_20X_normalized.csv.gz",
     f"{JUMP_BASE}/Scope1_Yokogawa_Japan_20X/20201021T092317/20201021T092317_normalized.csv.gz"),
    ("Scope1_Yokogawa_Japan_20X_feature_select_batch.csv.gz",
     f"{JUMP_BASE}/Scope1_Yokogawa_Japan_20X/20201021T092317/20201021T092317_normalized_feature_select_batch.csv.gz"),
    ("secondary_Scope1_Nikon_20X_BR00117061a_normalized.csv.gz",
     f"{JUMP_BASE}/Scope1_Nikon_20X/BR00117061a/BR00117061a_normalized.csv.gz"),
    ("fs_BR00117061a_normalized_feature_select_batch.csv.gz",
     f"{JUMP_BASE}/Scope1_Nikon_20X/BR00117061a/BR00117061a_normalized_feature_select_batch.csv.gz"),
    ("secondary_Scope1_PE_Bin1_Confocal_3Plane_CP_Broad_Phenix_C_BIN1_P1_normalized.csv.gz",
     f"{JUMP_BASE}/Scope1_PE_Bin1_Confocal_3Plane/CP_Broad_Phenix_C_BIN1_P1/CP_Broad_Phenix_C_BIN1_P1_normalized.csv.gz"),
    ("fs_CP_Broad_Phenix_C_BIN1_P1_normalized_feature_select_batch.csv.gz",
     f"{JUMP_BASE}/Scope1_PE_Bin1_Confocal_3Plane/CP_Broad_Phenix_C_BIN1_P1/CP_Broad_Phenix_C_BIN1_P1_normalized_feature_select_batch.csv.gz"),
    ("secondary_Scope1_MolDev_20X_4site_Plate3_normalized.csv.gz",
     f"{JUMP_BASE}/Scope1_MolDev_20X_4site/Plate3_PCO_6ch_4site_20XPA_Crestz/Plate3_PCO_6ch_4site_20XPA_Crestz_normalized.csv.gz"),
    ("fs_Plate3_PCO_6ch_4site_20XPA_Crestz_normalized_feature_select_batch.csv.gz",
     f"{JUMP_BASE}/Scope1_MolDev_20X_4site/Plate3_PCO_6ch_4site_20XPA_Crestz/Plate3_PCO_6ch_4site_20XPA_Crestz_normalized_feature_select_batch.csv.gz"),
    ("secondary_Scope1_Yokogawa_US_20X_5Ch_BRO0117033_20xb_normalized.csv.gz",
     f"{JUMP_BASE}/Scope1_Yokogawa_US_20X_5Ch/BRO0117033_20xb/BRO0117033_20xb_normalized.csv.gz"),
    ("fs_BRO0117033_20xb_normalized_feature_select_batch.csv.gz",
     f"{JUMP_BASE}/Scope1_Yokogawa_US_20X_5Ch/BRO0117033_20xb/BRO0117033_20xb_normalized_feature_select_batch.csv.gz"),
]

JUMP_CONCEPTS_CSV = """concept,formula,source_columns,rationale
nuclear_area,Nuclei_AreaShape_Area,Nuclei_AreaShape_Area,Nuclear size (ratio-scale nuclear morphology; BBBC021 nuclear_area analogue)
nuclear_eccentricity,Nuclei_AreaShape_Eccentricity,Nuclei_AreaShape_Eccentricity,Nuclear shape elongation (BBBC021 nuclear_eccentricity analogue)
nuclear_to_cell_area_ratio,Nuclei_AreaShape_Area / Cells_AreaShape_Area,Nuclei_AreaShape_Area;Cells_AreaShape_Area,Nucleus-to-cell size ratio (BBBC021 concept of the same name)
dna_texture_contrast,Nuclei_Texture_Contrast_DNA_10_00_256,Nuclei_Texture_Contrast_DNA_10_00_256,DAPI/DNA chromatin texture contrast (analogue of BBBC021 chromatin_condensation texture)
dna_mean_intensity,Nuclei_Intensity_MeanIntensity_DNA,Nuclei_Intensity_MeanIntensity_DNA,Nuclear DNA content proxy (BBBC021 nuclear_dapi_content analogue)
er_mean_intensity,Cells_Intensity_MeanIntensity_ER,Cells_Intensity_MeanIntensity_ER,Cell-level ER channel mean intensity
er_texture_contrast,Cells_Texture_Contrast_ER_10_00_256,Cells_Texture_Contrast_ER_10_00_256,ER channel texture contrast
rna_mean_intensity,Nuclei_Intensity_MeanIntensity_RNA,Nuclei_Intensity_MeanIntensity_RNA,Nuclear RNA (nucleolar) channel mean intensity
rna_texture_contrast,Cells_Texture_Contrast_RNA_10_00_256,Cells_Texture_Contrast_RNA_10_00_256,RNA channel texture contrast
mito_mean_intensity,Cells_Intensity_MeanIntensity_Mito,Cells_Intensity_MeanIntensity_Mito,Mitochondrial channel mean intensity
mito_texture_contrast,Cells_Texture_Contrast_Mito_10_00_256,Cells_Texture_Contrast_Mito_10_00_256,Mitochondrial texture contrast
agp_mean_intensity,Cells_Intensity_MeanIntensity_AGP,Cells_Intensity_MeanIntensity_AGP,AGP (actin/Golgi/plasma-membrane) channel mean intensity
cortical_agp_index,Cells_Intensity_MeanIntensityEdge_AGP / Cells_Intensity_MeanIntensity_AGP,Cells_Intensity_MeanIntensityEdge_AGP;Cells_Intensity_MeanIntensity_AGP,Cell-edge vs whole-cell AGP intensity ratio (BBBC021 cortical_actin_index analogue)
cell_area,Cells_AreaShape_Area,Cells_AreaShape_Area,Cell size (BBBC021 cell_area analogue)
cell_eccentricity,Cells_AreaShape_Eccentricity,Cells_AreaShape_Eccentricity,Cell shape elongation (BBBC021 cell_eccentricity analogue)
cell_density,Metadata_Count_Cells,Metadata_Count_Cells,Cells per well (BBBC021 cell_density analogue; also a model input)
cell_cell_contact,Cells_Neighbors_PercentTouching_10,Cells_Neighbors_PercentTouching_10,Fraction of touching neighbours (BBBC021 cell_cell_contact analogue)
"""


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


def setup_wandb_env() -> dict:
    """Export WANDB_API_KEY from the Kaggle user secret for progress monitoring.

    Monitoring only: the JUMP run is numerically identical with or without it
    (the monitor falls back to a silent no-op when the key or wandb is absent).
    Never prints the key.
    """
    info: dict = {"enabled": False, "key_source": None, "project": WANDB_PROJECT,
                  "group": WANDB_GROUP, "name": WANDB_RUN_NAME}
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
    if info["enabled"]:
        os.environ["WANDB_PROJECT"] = WANDB_PROJECT
        os.environ["WANDB_GROUP"] = WANDB_GROUP
        os.environ["WANDB_RUN_NAME"] = WANDB_RUN_NAME
        os.environ["JUMP_MOA_WANDB"] = "1"
        print(f"[wandb] key loaded from {info['key_source']}; "
              f"project={WANDB_PROJECT} group={WANDB_GROUP} name={WANDB_RUN_NAME}",
              flush=True)
    else:
        os.environ["JUMP_MOA_WANDB"] = "0"
        print("[wandb] WANDB_API_KEY unavailable; JUMP run continues without monitoring",
              flush=True)
    return info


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


def download_jump_moa() -> dict:
    """Download the 10 pinned JUMP-MOA profile CSVs and verify sizes > 300 KB."""
    JUMP_DIR.mkdir(parents=True, exist_ok=True)
    bad: list[str] = []
    sizes: dict[str, int] = {}
    for name, url in JUMP_FILES:
        dst = JUMP_DIR / name
        rc = sh(["curl", "-fsSL", "--retry", "3", "-o", str(dst), url])
        size = dst.stat().st_size if dst.exists() else 0
        sizes[name] = size
        if rc != 0 or size <= 300 * 1024:
            bad.append(name)
            print(f"ERROR: JUMP file {name} rc={rc} size={size}", flush=True)
    concepts = ROOT / "experiments" / "jump_concept-features.csv"
    concepts_written = False
    if not concepts.exists():
        concepts.parent.mkdir(parents=True, exist_ok=True)
        concepts.write_text(JUMP_CONCEPTS_CSV)
        concepts_written = True
        print(f"wrote pinned concept table {concepts}", flush=True)
    return {"ok": not bad, "bad": bad, "sizes": sizes,
            "concepts_written": concepts_written}


def zip_out() -> Path:
    zpath = WORK / "jump_moa_outputs.zip"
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
    stage["wandb"] = setup_wandb_env()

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

    # 4. JUMP-MOA inputs (before tests so JUMP tests do not skip)
    try:
        stage["jump_moa_inputs"] = download_jump_moa()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        stage["jump_moa_inputs"] = {"ok": False, "bad": ["exception"],
                                    "error": f"{type(exc).__name__}: {exc}"}

    # 5. public inputs
    rc = sh([PY, "-m", "conceptfaith.cli.fetch_inputs",
             "--config-name", "experiment/train_profile_pgcbm"], cwd=ROOT)
    stage["fetch_inputs"] = {"exit": rc}

    # 6. tests (zero skips)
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

    # 7. JUMP-MOA non-dose replication
    run_log = WORK / "run_jump_moa.log"
    rc = sh([
        PY, str(ROOT / "scripts" / "run_jump_moa_pgcbm.py"),
        "--arm", "all",
        "--stage", "all",
        "--n-jobs", "4",
        "--num-threads", "4",
        "--out-dir", str(OUT),
    ], cwd=ROOT, log_path=run_log)
    stage["jump_moa"] = {"exit": rc, "out_dir": str(OUT), "log": str(run_log)}
    try:
        mp = OUT / "monitor_status.json"
        if mp.exists():
            stage["jump_moa"]["monitor"] = json.loads(mp.read_text())
    except Exception:  # noqa: BLE001
        traceback.print_exc()

    # 8. summary + zip
    summary: dict = {"stages": stage, "out_dir": str(OUT)}
    try:
        sp = OUT / "jump_moa_summary.json"
        if sp.exists():
            summary["jump_moa_summary"] = json.loads(sp.read_text())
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
