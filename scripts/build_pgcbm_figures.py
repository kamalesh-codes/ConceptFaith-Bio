#!/usr/bin/env python3
"""Build Figures 7 and 8 for the PG-CBM / biology-arm results (protocol v2.0-v2.2).

Reads only computed outputs under experiments/metrics/{pgcbm,jump_moa}; writes
  experiments/figures/fig7_pgcbm_concept_leakage.png
  experiments/figures/fig8_biology_arms.png
and a manifest of every plotted value:
  experiments/metrics/pgcbm/figures_manifest.json

No existing (frozen) artifact is modified. Run with the project python.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/iris/paper")
MET = ROOT / "experiments/metrics"
PG = MET / "pgcbm"
JMP = MET / "jump_moa"
FIG = ROOT / "experiments/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.2, "axes.labelsize": 8.5})
COL = {"vCBM": "#DD8452", "PG-CBM": "#4C72B0", "mCBM": "#55A868"}
VAR_COL = ["#DD8452", "#4C72B0", "#7BA6D1", "#9C8FC4", "#6FB3A0", "#C44E52"]

# ------------------------------------------------------------------ inputs
lam_primary = json.loads((PG / "core/primary/h1_lambda.json").read_text())["models"]
abl = json.loads((PG / "ablations/h1_lambda_ablations.json").read_text())
audit = json.loads((PG / "core/pgcbm_audit_summary.json").read_text())
diag = json.loads((PG / "lambda_bootstrap_diagnostic/lambda_fixedprobe_diagnostic.json").read_text())
hm = json.loads((PG / "heldout_moa/heldout_moa_pgcbm_summary.json").read_text())
loco = json.loads((PG / "loco/loco_pgcbm_audit_summary.json").read_text())
jump = json.loads((JMP / "jump_moa_summary.json").read_text())

ABL_KEYS = ["vCBM", "PG-CBM_primary", "PG-CBM_ablate_ld0", "PG-CBM_ablate_sc0",
            "PG-CBM_ablate_hsic", "PG-CBM_ablate_shuffle_sc"]
ABL_LABELS = ["vCBM", "PG-CBM\n(primary)", "λ_ld=0\n(SC only)", "λ_sc=0\n(LD only)",
              "HSIC\n(surrogate)", "shuffled-SC\n(λ_ld=1)"]
PERF_KEYS = ["vCBM_primary", "pgcbm_primary", "pgcbm_ablate_ld0", "pgcbm_ablate_sc0",
             "pgcbm_ablate_hsic", "pgcbm_ablate_shuffle_sc"]
DIAG_KEYS = ["vCBM", "mCBM", "PG-CBM_primary", "PG-CBM_ablate_ld0",
             "PG-CBM_ablate_sc0", "PG-CBM_ablate_hsic", "PG-CBM_ablate_shuffle_sc"]
DIAG_LABELS = ["vCBM", "mCBM", "PG-CBM (primary)", "PG-CBM λ_ld=0", "PG-CBM λ_sc=0",
               "PG-CBM HSIC surrogate", "PG-CBM shuffled-SC"]
JMP_ARMS = ["primary", "random", "sec_nikon", "sec_pe", "sec_moldev", "sec_us"]
JMP_LABELS = ["primary LOCO\n(5 seeds)", "random 2-fold\n(5 seeds)", "sec_nikon\n(2 seeds)",
              "sec_pe\n(2 seeds)", "sec_moldev\n(2 seeds)", "sec_us\n(2 seeds)"]

manifest: dict = {}


def rec(section: str, key: str, val):
    manifest.setdefault(section, {})[key] = val


# ==================================================================== Figure 7
fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.8))

# --- A. Lambda by model vs permutation null (primary split) -----------------
ax = axes[0, 0]
ms = ["vCBM", "mCBM", "PG-CBM"]
x = np.arange(len(ms))
for i, m in enumerate(ms):
    d = lam_primary[m]
    ax.bar(i, d["lambda_mean"], 0.62, color=COL[m], alpha=0.85)
    ax.errorbar(i, d["lambda_mean"], yerr=d["lambda_sd"], fmt="none", ecolor="black", capsize=4, lw=1.3)
    ax.scatter(np.full(len(d["lambda_seed"]), i) + np.linspace(-0.12, 0.12, len(d["lambda_seed"])),
               d["lambda_seed"], s=14, color="black", zorder=5)
    ax.hlines(d["null"]["lambda_q95"], i - 0.31, i + 0.31, color="black", lw=1.7, ls=(0, (4, 2)))
    ax.text(i, d["lambda_mean"] + d["lambda_sd"] + 0.045, f"{d['lambda_mean']:.4f}",
            ha="center", fontsize=7.5)
    ax.text(i, 0.045, f"p$_{{perm}}$={d['p_perm']:.3g}".replace("0.000999", "0.001"),
            ha="center", fontsize=7)
    rec("fig7A_lambda_primary", m, {"lambda_mean": d["lambda_mean"], "lambda_sd": d["lambda_sd"],
                                    "null_q95": d["null"]["lambda_q95"], "p_perm": d["p_perm"],
                                    "leakage_present": d["leakage_present"]})
ax.set_xticks(x); ax.set_xticklabels(ms)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Λ (macro one-vs-rest AUROC)")
ax.set_title("A. Primary concept-leakage metric Λ vs. permutation null")
ax.plot([], [], color="black", ls=(0, (4, 2)), lw=1.7, label="label-permutation null q95")
ax.plot([], [], "o", color="black", ms=3.5, label="per-seed Λ")
ax.legend(fontsize=6.8, loc="upper right", framealpha=0.9)

# --- B. Ablation matrix: Lambda by variant ---------------------------------
ax = axes[0, 1]
x = np.arange(len(ABL_KEYS))
for i, k in enumerate(ABL_KEYS):
    d = abl["models"][k]
    ax.bar(i, d["lambda_mean"], 0.64, color=VAR_COL[i], alpha=0.88)
    ax.errorbar(i, d["lambda_mean"], yerr=d["lambda_sd"], fmt="none", ecolor="black", capsize=3, lw=1.2)
    ax.hlines(d["null"]["lambda_q95"], i - 0.32, i + 0.32, color="black", lw=1.6, ls=(0, (4, 2)))
    top = max(d["lambda_mean"] + d["lambda_sd"], d["null"]["lambda_q95"]) + 0.03
    ax.text(i, top, f"{d['lambda_mean']:.4f}", ha="center", fontsize=7)
    rec("fig7B_ablation_lambda", k, {"lambda_mean": d["lambda_mean"], "lambda_sd": d["lambda_sd"],
                                     "null_q95": d["null"]["lambda_q95"], "p_perm": d["p_perm"],
                                     "leakage_present": d["leakage_present"]})
ax.set_xticks(x); ax.set_xticklabels(ABL_LABELS, fontsize=6.3)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Λ (macro one-vs-rest AUROC)")
ax.set_title("B. Ablation matrix: Λ vs. permutation null (5 seeds)")
ax.plot([], [], color="black", ls=(0, (4, 2)), lw=1.6, label="null q95")
ax.legend(fontsize=6.8, loc="upper right")

# --- C. S2 quadratic residual label-structure -------------------------------
ax = axes[0, 2]
for i, k in enumerate(ABL_KEYS):
    q = abl["models"][k]["quadratic"]
    ax.bar(i, q["T_mean"], 0.64, color=VAR_COL[i], alpha=0.88)
    ax.scatter(np.full(len(q["T_seed"]), i) + np.linspace(-0.12, 0.12, len(q["T_seed"])),
               q["T_seed"], s=12, color="black", zorder=5)
    ax.hlines(q["null_T_q95"], i - 0.32, i + 0.32, color="black", lw=1.6, ls=(0, (4, 2)))
    top = max(max(q["T_seed"]), q["null_T_q95"], q["T_mean"]) + 0.02
    ax.text(i, top, f"{q['T_mean']:.4f}", ha="center", fontsize=7)
    rec("fig7C_s2_T", k, {"T_mean": q["T_mean"], "null_T_q95": q["null_T_q95"], "p_perm_T": q["p_perm_T"]})
ax.set_xticks(x); ax.set_xticklabels(ABL_LABELS, fontsize=6.3)
ax.set_ylim(0, 0.95)
ax.set_ylabel("S2 quadratic statistic T")
ax.set_title("C. Secondary S2 residual label-structure\n(all p$_{perm}$ = 0.000999)")
ax.plot([], [], color="black", ls=(0, (4, 2)), lw=1.6, label="null q95")
ax.legend(fontsize=6.8, loc="upper right")

# --- D. Accuracy: macro-F1 by variant ---------------------------------------
ax = axes[1, 0]
for i, k in enumerate(PERF_KEYS):
    d = audit["model_performance"][k]
    ax.errorbar(i, d["macro_f1_12_mean"], yerr=d["macro_f1_12_sd"], fmt="o",
                color=VAR_COL[i], ms=6, capsize=4, lw=1.6)
    last = i == len(PERF_KEYS) - 1
    ax.text(i + (0.06 if last else 0.0), d["macro_f1_12_mean"] + d["macro_f1_12_sd"] + 0.003,
            f"{d['macro_f1_12_mean']:.4f}", ha=("right" if last else "center"),
            va="bottom", fontsize=7)
    rec("fig7D_macro_f1", k, {"macro_f1_12_mean": d["macro_f1_12_mean"],
                              "macro_f1_12_sd": d["macro_f1_12_sd"],
                              "accuracy_12_mean": d["accuracy_12_mean"]})
ax.axhline(audit["model_performance"]["vCBM_primary"]["macro_f1_12_mean"], color=COL["vCBM"],
           ls=":", lw=1.2)
ax.set_xticks(np.arange(len(PERF_KEYS))); ax.set_xticklabels(ABL_LABELS, fontsize=6.3)
ax.set_ylim(0.74, 0.90)
ax.set_ylabel("macro-F1 (12 MoA classes)")
ax.set_title("D. Accuracy by variant (5 seeds, mean ± SD; axis from 0.74)")

# --- E. D1 fixed-probe vs stored re-fit CI ----------------------------------
ax = axes[1, 1]
for i, k in enumerate(DIAG_KEYS):
    d = diag["models"][k]
    pt = d["lambda_point_mean"]
    fci = d["fixed_bootstrap"]["ci95"]
    rci = d["refit_bootstrap_stored"]["ci95"]
    ax.plot([fci[0], fci[1]], [i - 0.14, i - 0.14], color="#2C6FBB", lw=1.8, solid_capstyle="butt")
    ax.plot([rci[0], rci[1]], [i + 0.14, i + 0.14], color="#C44E52", lw=1.8, solid_capstyle="butt")
    ax.plot(pt, i, "o", color="black", ms=4)
    rec("fig7E_d1_bootstrap", k, {"lambda_point_mean": pt, "fixed_ci95": fci, "refit_ci95": rci})
ax.set_yticks(np.arange(len(DIAG_KEYS))); ax.set_yticklabels(DIAG_LABELS, fontsize=7.2)
ax.invert_yaxis()
ax.set_xlabel("Λ (point and 95% compound-cluster bootstrap interval)")
ax.set_xlim(0.1, 0.9)
ax.set_title("E. D1 bootstrap diagnostic: fixed-probe (blue)\nvs. stored re-fit (red) CI")
ax.plot([], [], color="#2C6FBB", lw=1.8, label="fixed-probe CI")
ax.plot([], [], color="#C44E52", lw=1.8, label="stored re-fit CI")
ax.plot([], [], "o", color="black", ms=4, label="point Λ")
ax.legend(fontsize=6.8, loc="lower right")

# --- F. Paired Delta-Lambda vs vCBM ----------------------------------------
ax = axes[1, 2]
pk = [k for k in ABL_KEYS if k != "vCBM"]
for i, k in enumerate(pk):
    d = diag["models"][k]["paired_vs_baseline"]
    pt = d["delta_lambda_point"]
    fci = d["fixed_bootstrap"]["ci95"]
    rci = d["refit_bootstrap_stored"]["ci95"]
    ax.plot([fci[0], fci[1]], [i - 0.14, i - 0.14], color="#2C6FBB", lw=1.8)
    ax.plot([rci[0], rci[1]], [i + 0.14, i + 0.14], color="#C44E52", lw=1.8)
    ax.plot(pt, i, "D", color="black", ms=4.5)
    ax.text(pt - 0.012, i + (-0.28 if i > 0 else 0.28), f"{pt:.4f}", ha="right",
            va=("baseline" if i > 0 else "top"), fontsize=7)
    rec("fig7F_paired_delta_lambda", k, {"delta_lambda_point": pt, "fixed_ci95": fci,
                                         "refit_ci95": rci})
ax.axvline(0, color="grey", ls="--", lw=0.9)
ax.set_yticks(np.arange(len(pk)))
ax.set_yticklabels([ABL_LABELS[ABL_KEYS.index(k)].replace("\n", " ") for k in pk], fontsize=7.2)
ax.invert_yaxis()
ax.set_xlabel("ΔΛ (variant − vCBM)")
ax.set_xlim(-0.62, 0.10)
ax.set_title("F. Paired ΔΛ vs. vCBM\n(point, fixed-probe and stored re-fit CI)")

fig.tight_layout(h_pad=2.2, w_pad=1.4)
fig.savefig(FIG / "fig7_pgcbm_concept_leakage.png", dpi=220)
plt.close(fig)

# ==================================================================== Figure 8
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))

# --- A. Biology non-inferiority contrasts (oriented AUROC) -----------------
ax = axes[0, 0]
rows_a = []
for mode in ["include", "exclude"]:
    for comp in ["vs_other_treated", "vs_DMSO"]:
        c = hm["by_dmso_mode"][mode]["contrast"][comp]
        rows_a.append((f"Row 8 {mode}: {comp.replace('_', ' ')}", c["delta_macro"], c["bootstrap"]["ci95"]))
c = loco["primary_contrast_seed0"]
rows_a.append(("Row 9 LOCO: seed-0 primary", c["delta_macro"], c["bootstrap"]["ci95"]))
c = loco["secondary_contrast_seedavg"]
rows_a.append(("Row 9 LOCO: 5-seed secondary", c["delta_macro"], c["bootstrap"]["ci95"]))
for i, (lab, pt, ci) in enumerate(rows_a):
    ax.plot([ci[0], ci[1]], [i, i], color="#4C72B0", lw=1.8)
    ax.plot(pt, i, "o", color="black", ms=4.5)
    if i > 0:
        ax.text(pt, i - 0.30, f"{pt:+.4f}", ha="center", va="bottom", fontsize=6.8)
    else:
        ax.text(pt - 0.005, i + 0.30, f"{pt:+.4f}", ha="right", va="top", fontsize=6.8)
    rec("fig8A_oriented_auroc_contrasts", lab, {"delta_macro": pt, "ci95": ci})
ax.axvline(0, color="grey", ls=":", lw=1.0, label="Δ = 0")
ax.axvline(-0.03, color="#C44E52", ls="--", lw=1.2, label="pre-registered margin −0.03")
ax.legend(fontsize=6.8, loc="lower left", framealpha=0.9)
ax.set_yticks(np.arange(len(rows_a)))
ax.set_yticklabels([r[0] for r in rows_a], fontsize=7.2)
ax.invert_yaxis()
ax.set_xlim(-0.12, 0.055)
ax.set_xlabel("Δ macro mean-of-class oriented AUROC (PG-CBM − vCBM, 95% CI)")
ax.set_title("A. Pre-registered biology contrasts: non-inferiority not met")

# --- B. Accuracy contrasts --------------------------------------------------
ax = axes[0, 1]
m2 = audit["m2_non_inferiority"]
loco_p = loco["paired_performance_pgcbm_minus_vcbm"]
jp = jump["primary"]["paired_delta_macro_f1"]
jr = jump["random"]["paired_delta_macro_f1"]
rows_b = [
    ("M2 primary Δ macro-F1", m2["delta_macro_f1"], m2["delta_macro_f1_ci95"]),
    ("Row 9 LOCO Δ macro-F1 (pooled OOF)", loco_p["delta_macro_f1"], loco_p["delta_macro_f1_ci95"]),
    ("Row 10 JUMP primary LOCO Δ macro-F1", jp["delta_macro_f1_point"], jp["bootstrap"]["ci95"]),
    ("Row 10 JUMP random, descriptive", jr["delta_macro_f1_point"], jr["bootstrap"]["ci95"]),
]
for i, (lab, pt, ci) in enumerate(rows_b):
    ax.plot([ci[0], ci[1]], [i, i], color="#4C72B0", lw=1.8)
    ax.plot(pt, i, "o", color="black", ms=4.5)
    if i > 0:
        ax.text(pt, i - 0.30, f"{pt:+.4f}", ha="center", va="bottom", fontsize=6.8)
    else:
        ax.text(pt + 0.004, i + 0.30, f"{pt:+.4f}", ha="left", va="top", fontsize=6.8)
    rec("fig8B_accuracy_contrasts", lab, {"delta_macro_f1": pt, "ci95": ci})
ax.axvline(0, color="grey", ls=":", lw=1.0, label="Δ = 0")
ax.axvline(-0.03, color="#C44E52", ls="--", lw=1.2, label="pre-registered margin −0.03")
ax.legend(fontsize=6.8, loc="lower left", framealpha=0.9)
ax.set_yticks(np.arange(len(rows_b)))
ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.2)
ax.invert_yaxis()
ax.set_xlim(-0.075, 0.075)
ax.set_xlabel("Δ macro-F1 (PG-CBM − vCBM, 95% CI)")
ax.set_title("B. Accuracy contrasts vs. the −0.03 margin\n(CIs are the reported intervals)")

# --- C. JUMP-MOA Lambda by arm ---------------------------------------------
ax = axes[1, 0]
x = np.arange(len(JMP_ARMS))
w = 0.36
for j, m in enumerate(["vCBM", "PG-CBM"]):
    off = -w / 2 if j == 0 else w / 2
    vals = [jump[a]["per_model"][m]["lambda_mean"] for a in JMP_ARMS]
    sds = [jump[a]["per_model"][m]["lambda_sd"] for a in JMP_ARMS]
    ax.bar(x + off, vals, w, color=COL[m], alpha=0.88, label=m)
    ax.errorbar(x + off, vals, yerr=sds, fmt="none", ecolor="black", capsize=2.5, lw=1.0)
    for i, a in enumerate(JMP_ARMS):
        d = jump[a]["per_model"][m]
        ax.hlines(d["null_q95"], i + off - w / 2, i + off + w / 2, color="black", lw=1.4, ls=(0, (3, 2)))
        if d["leakage_present"]:
            ax.text(i + off, d["lambda_mean"] + d["lambda_sd"] + 0.025, "*", ha="center", fontsize=11,
                    color="black")
        rec("fig8C_jump_lambda", f"{a}:{m}", {"lambda_mean": d["lambda_mean"], "lambda_sd": d["lambda_sd"],
                                              "null_q95": d["null_q95"], "p_perm": d["p_perm"],
                                              "leakage_present": d["leakage_present"]})
ax.set_xticks(x); ax.set_xticklabels(JMP_LABELS, fontsize=6.6)
ax.set_ylim(0, 0.72)
ax.set_ylabel("Λ (macro one-vs-rest AUROC)")
ax.set_title("C. JUMP-MOA concept leakage Λ by arm\n(dashed = null q95; * p_perm < 0.05)")
ax.legend(fontsize=7, loc="upper right")

# --- D. JUMP-MOA accuracy vs chance ----------------------------------------
ax = axes[1, 1]
for j, m in enumerate(["vCBM", "PG-CBM"]):
    off = -w / 2 if j == 0 else w / 2
    vals = [jump[a]["per_model"][m]["accuracy_mean"] for a in JMP_ARMS]
    ax.bar(x + off, vals, w, color=COL[m], alpha=0.88, label=m)
    for i, a in enumerate(JMP_ARMS):
        rec("fig8D_jump_accuracy", f"{a}:{m}",
            {"accuracy_mean": jump[a]["per_model"][m]["accuracy_mean"],
             "macro_f1_mean": jump[a]["per_model"][m]["macro_f1_mean"]})
ax.axhline(1 / 43, color="grey", ls="--", lw=1.1, label="chance = 1/43 = 0.0233")
ax.set_xticks(x); ax.set_xticklabels(JMP_LABELS, fontsize=6.6)
ax.set_ylim(0, 0.46)
ax.set_ylabel("Accuracy (43 two-compound MoA classes)")
ax.set_title("D. JUMP-MOA accuracy: LOCO arms sit near chance")
ax.legend(fontsize=7, loc="upper center", ncol=3, framealpha=0.9)

fig.tight_layout(h_pad=2.0, w_pad=1.2)
fig.savefig(FIG / "fig8_biology_arms.png", dpi=220)
plt.close(fig)

manifest["_sources"] = {
    "fig7A": "experiments/metrics/pgcbm/core/primary/h1_lambda.json",
    "fig7B_C": "experiments/metrics/pgcbm/ablations/h1_lambda_ablations.json",
    "fig7D": "experiments/metrics/pgcbm/core/pgcbm_audit_summary.json",
    "fig7E_F": "experiments/metrics/pgcbm/lambda_bootstrap_diagnostic/lambda_fixedprobe_diagnostic.json",
    "fig8A": "experiments/metrics/pgcbm/heldout_moa/heldout_moa_pgcbm_summary.json + experiments/metrics/pgcbm/loco/loco_pgcbm_audit_summary.json",
    "fig8B": "pgcbm_audit_summary (M2) + loco (pooled) + experiments/metrics/jump_moa/jump_moa_summary.json",
    "fig8C_D": "experiments/metrics/jump_moa/jump_moa_summary.json",
}
manifest["_generated"] = "2026-12-26"
(PG / "figures_manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
print("wrote", FIG / "fig7_pgcbm_concept_leakage.png")
print("wrote", FIG / "fig8_biology_arms.png")
print("wrote", PG / "figures_manifest.json")
