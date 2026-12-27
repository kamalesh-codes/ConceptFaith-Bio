#!/usr/bin/env python3
"""Wait for the five protocol v3.0 Kaggle kernels, fetch and unpack their outputs.

For each backbone kernel kamaleshcodes/conceptfaith-bio-emb-<slug>:
  - poll ``kaggle kernels status`` until COMPLETE / ERROR / CANCELED
  - ``kaggle kernels output -p <tmp>`` -> embedding_<backbone>_outputs.zip
  - unpack into:
      experiments/metrics/image_embedding/<backbone>/          (h1_lambda.json, logs, stage_summary)
      experiments/runs/image_embedding/<backbone>/             (OOF CSVs, model_training_meta.json)
  - keep the raw zip + full kernel stdout under experiments/metrics/image_embedding/<backbone>/kaggle/

Only files that the local run also produces are written; nothing is recomputed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "experiments/metrics/image_embedding"
RUNS = ROOT / "experiments/runs/image_embedding"
TMP = Path("/tmp/opencode/ko")
SLUGS = {
    "dinov2_b_perchannel_pct_t256": "emb-dinov2b-perchannel",
    "resnet50_in1k_rgb_pct_t256": "emb-resnet50-rgb",
    "dinov2_b_rgb_pct_t256": "emb-dinov2b-rgb",
    "celldino_cp_native_pct_t128": "emb-celldino-cp",
    "dinov3_b_perchannel_pct_t256": "emb-dinov3b-perchannel",
}
DONE = ("COMPLETE", "ERROR", "CANCELED", "CANCEL_ACKNOWLEDGED")
ENV = dict(os.environ, REQUESTS_CA_BUNDLE="/etc/ssl/certs/ca-certificates.crt")


def kaggle(*args, timeout=600):
    return subprocess.run(["kaggle", *args], capture_output=True, text=True,
                          timeout=timeout, env=ENV)


def status(ref: str) -> str:
    r = kaggle("kernels", "status", ref)
    return (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "UNKNOWN"


def wait(ref: str, poll: float = 20.0, max_hours: float = 3.0) -> str:
    t0 = time.time()
    while True:
        s = status(ref)
        last = s.rsplit(".", 1)[-1].strip('" ') if "." in s else s
        if any(d in s for d in DONE):
            return last
        if time.time() - t0 > max_hours * 3600:
            return "TIMEOUT"
        time.sleep(poll)


def fetch(bb: str, slug: str) -> dict:
    ref = f"kamaleshcodes/conceptfaith-bio-{slug}"
    st = wait(ref)
    info = {"backbone": bb, "kernel": ref, "status": st}
    if st not in ("COMPLETE",):
        # still try to pull whatever exists (logs on failure)
        pass
    out = TMP / bb
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    # The kernel's /kaggle/working also holds the cloned repo (thousands of files), so
    # pull only our own artifacts with --file-pattern instead of enumerating all output.
    r = kaggle("kernels", "output", ref, "-p", str(out),
               "--file-pattern", r"embedding_.*_outputs\.zip|stage_summary", timeout=900)
    info["output_rc"] = r.returncode
    logs = kaggle("kernels", "logs", ref, timeout=300)
    (MET / bb / "kaggle").mkdir(parents=True, exist_ok=True)
    (MET / bb / "kaggle" / "kernel_stdout.log").write_text(logs.stdout)
    (MET / bb / "kaggle" / "status.txt").write_text(st + "\n")
    zips = sorted(out.glob("*.zip"))
    info["zips"] = [z.name for z in zips]
    n_runs = n_met = 0
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                mp = Path(member)
                base, parts = mp.name, mp.parts
                if not base:
                    continue
                if base == "h1_lambda.json":
                    dst = MET / bb / base
                elif "runs" in parts and base.startswith(("EB-", "model_training_meta.json")):
                    dst = RUNS / bb / base
                elif "lambda_cache" in parts:
                    dst = MET / bb / "lambda_cache" / base
                elif base.endswith(".log") or base.startswith("stage_summary"):
                    dst = MET / bb / "kaggle" / base
                else:
                    dst = MET / bb / "kaggle" / "other" / base
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(dst, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                if base == "h1_lambda.json":
                    n_met += 1
                elif "runs" in parts and base.startswith("EB-"):
                    n_runs += 1
        shutil.copy2(z, MET / bb / "kaggle" / z.name)
    # the CLI also drops the kernel log and the stage-summary next to the zip
    for extra in list(out.glob("*.log")) + list(out.glob("stage_summary*.json")):
        shutil.copy2(extra, MET / bb / "kaggle" / extra.name)
    info["n_metric_files"] = n_met
    info["n_run_files"] = n_runs
    return info


def main() -> int:
    bbs = sys.argv[1:] or list(SLUGS)
    import json
    res = []
    for bb in bbs:
        info = fetch(bb, SLUGS[bb])
        res.append(info)
        print(json.dumps(info), flush=True)
        print(f"[fetch] {bb}: {info['status']} metric_files={info['n_metric_files']} "
              f"run_files={info['n_run_files']}", flush=True)
    (MET / "kaggle_fetch.json").write_text(json.dumps(res, indent=2))
    ok = all(i["status"] == "COMPLETE" and i["n_metric_files"] >= 1 for i in res)
    print("ALL OK" if ok else "SOME INCOMPLETE", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
