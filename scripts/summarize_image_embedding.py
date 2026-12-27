#!/usr/bin/env python3
"""Collect the protocol v3.0 (image-embedding) results into one summary.

Reads, per backbone:
  experiments/runs/image_embedding/<backbone>/model_training_meta.json   (learnability)
  experiments/metrics/image_embedding/<backbone>/h1_lambda.json          (Λ, null, S2, paired)
Writes:
  experiments/metrics/image_embedding/summary.json
  experiments/metrics/image_embedding/summary.md

Nothing here refits or re-derives a metric; it only formats the frozen JSONs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "experiments/metrics/image_embedding"
RUNS = ROOT / "experiments/runs/image_embedding"

PRIMARY = "dinov2_b_perchannel_pct_t256"
SECONDARY = [
    "resnet50_in1k_rgb_pct_t256",
    "dinov2_b_rgb_pct_t256",
    "celldino_cp_native_pct_t128",
    "dinov3_b_perchannel_pct_t256",
]
GATE = 0.50  # protocol v3.0 pre-registered learnability gate (5-seed OOF macro-F1)


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def s2_from_parts(met_dir: Path, model: str):
    """Per-seed S2 (T, null q95, p) from the part cache (aggregate keeps only T_mean)."""
    rows = []
    for f in sorted((met_dir / "lambda_cache").glob(f"{model}_seed*.json")):
        p = json.loads(f.read_text())
        q = p["quadratic"]
        rows.append({"seed": p["seed"], "T": q["T"], "null_T_q95": q["null_T_q95"],
                     "p_perm_T": q["p_perm_T"]})
    return rows


def main() -> int:
    rows = []
    for bb in [PRIMARY] + SECONDARY:
        lam = load(MET / bb / "h1_lambda.json")
        meta = load(RUNS / bb / "model_training_meta.json")
        if lam is None or meta is None:
            print(f"[skip] {bb}: missing lambda or training meta")
            continue
        learn = meta.get("learnability", {})
        for model in ("EB-CBM", "EB-mCBM", "EB-LR"):
            m = lam["models"].get(model)
            row = {
                "backbone": bb,
                "model": model,
                "macro_f1_12": learn.get(model, {}).get("macro_f1_12_mean_over_seeds"),
                "accuracy_12": learn.get(model, {}).get("accuracy_12_mean_over_seeds"),
                "n_seeds": learn.get(model, {}).get("n_seeds"),
                "lambda_mean": None, "lambda_sd": None,
                "null_q95": None, "p_perm": None, "ci95": None,
                "T_mean": None, "s2_parts": None,
                "leakage_present": None,
            }
            if m is not None:
                row.update({
                    "lambda_mean": m["lambda_mean"], "lambda_sd": m["lambda_sd"],
                    "null_q95": m["null"]["lambda_q95"], "p_perm": m["p_perm"],
                    "ci95": m["bootstrap"]["ci95"],
                    "T_mean": m["quadratic"]["T_mean"],
                    "s2_parts": s2_from_parts(MET / bb, model),
                    "leakage_present": m["leakage_present"],
                })
            rows.append(row)

    # learnability gate per backbone (EB-CBM 5-seed macro-F1 >= 0.50)
    gate = {}
    for bb in sorted({r["backbone"] for r in rows}):
        f1 = [r["macro_f1_12"] for r in rows if r["backbone"] == bb and r["model"] == "EB-CBM"]
        if f1 and f1[0] is not None:
            gate[bb] = {"EB-CBM_macro_f1_12": f1[0], "gate": GATE, "passed": bool(f1[0] >= GATE)}

    paired = {}
    for bb in sorted({r["backbone"] for r in rows}):
        lam = load(MET / bb / "h1_lambda.json")
        if lam and lam.get("paired"):
            paired[bb] = lam["paired"]

    # BH-FDR across the four secondary backbones (protocol v3.0: descriptive, BH-FDR)
    def bh(pvals: dict):
        items = [(k, float(v)) for k, v in pvals.items() if v is not None]
        items.sort(key=lambda kv: kv[1])
        m = len(items)
        q, prev = {}, 1.0
        for i in range(m - 1, -1, -1):
            k, p = items[i]
            prev = min(prev, p * m / (i + 1))
            q[k] = prev
        return q

    bh_fdr = {}
    for model in ("EB-CBM", "EB-mCBM"):
        pv = {r["backbone"]: r["p_perm"] for r in rows
              if r["model"] == model and r["backbone"] in SECONDARY}
        if pv:
            bh_fdr[model] = {"p_perm": pv, "q_BH_4_secondaries": bh(pv)}

    out = {"protocol": "v3.0 (image-embedding replication of Lambda)", "gate": gate,
           "rows": rows, "paired": paired, "bh_fdr_secondaries": bh_fdr}
    (MET / "summary.json").write_text(json.dumps(out, indent=2))

    lines = ["# Protocol v3.0 — image-embedding replication of Λ (summary)", "",
             "Gate: EB-CBM 5-seed pooled OOF 12-class macro-F1 >= 0.50.", "",
             "| backbone | model | macro-F1(12) | Λ | null q95 | p_perm | 95% CI | S2 T (mean) | S2 p per seed | leakage |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["model"] == "EB-LR":
            lines.append(f"| {r['backbone']} | {r['model']} | {r['macro_f1_12']:.4f} | — | — | — | — | — | — | "
                         f"black-box reference |")
            continue
        ps = ",".join(f"{s['p_perm_T']:.3g}" for s in (r["s2_parts"] or []))
        lines.append(
            f"| {r['backbone']} | {r['model']} | {r['macro_f1_12']:.4f} | {r['lambda_mean']:.4f} ± {r['lambda_sd']:.4f} | "
            f"{r['null_q95']:.4f} | {r['p_perm']:.4g} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | "
            f"{r['T_mean']:.4f} | {ps} | {r['leakage_present']} |")
    (MET / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
