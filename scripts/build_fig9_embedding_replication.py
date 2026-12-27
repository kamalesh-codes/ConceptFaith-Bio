#!/usr/bin/env python3
"""Build Figure 9 — protocol v3.0 image-embedding replication of Lambda.

Reads only computed outputs under experiments/metrics/image_embedding; writes
  experiments/figures/fig9_embedding_replication.png
  experiments/metrics/image_embedding/fig9_manifest.json   (every plotted value)

Panels
  A  Lambda per backbone, EB-CBM vs EB-mCBM (bars = mean, error bars = SD,
     dots = per-seed), dashed = per-model permutation null q95.
  B  paired Delta-Lambda (EB-mCBM - EB-CBM) with the 95% compound-bootstrap CI.
  C  learnability: pooled out-of-fold 12-class macro-F1 per backbone
     (EB-LR / EB-CBM / EB-mCBM) with the pre-registered 0.50 gate.
  D  S2 quadratic residual label-structure statistic T per backbone, both arms,
     against the per-seed permutation null q95 (mean of per-seed q95s).

No frozen artifact is modified. Run with the project python.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/iris/paper")
MET = ROOT / "experiments/metrics/image_embedding"
FIG = ROOT / "experiments/figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.2, "axes.labelsize": 8.5})

sys_ = json.loads((MET / "summary.json").read_text())
rows = sys_["rows"]
BBS = ["dinov2_b_perchannel_pct_t256", "dinov3_b_perchannel_pct_t256",
       "dinov2_b_rgb_pct_t256", "resnet50_in1k_rgb_pct_t256",
       "celldino_cp_native_pct_t128"]
LABEL = {
    "dinov2_b_perchannel_pct_t256": "DINOv2-B\nper-channel\n(4608, primary)",
    "dinov3_b_perchannel_pct_t256": "DINOv3-B\nper-channel\n(4608)",
    "dinov2_b_rgb_pct_t256": "DINOv2-B\nRGB\n(1536)",
    "resnet50_in1k_rgb_pct_t256": "ResNet-50\nRGB\n(2048)",
    "celldino_cp_native_pct_t128": "Cell-DINO\nCP\n(768)",
}
COL = {"EB-CBM": "#DD8452", "EB-mCBM": "#4C72B0", "EB-LR": "#55A868"}
r = {(x["backbone"], x["model"]): x for x in rows}


def lam(bb, model):
    return json.loads((MET / bb / "h1_lambda.json").read_text())["models"][model]


def s2_parts(bb, model):
    out = []
    for f in sorted((MET / bb / "lambda_cache").glob(f"{model}_seed*.json")):
        out.append(json.loads(f.read_text())["quadratic"])
    return out


manifest: dict = {"figure": "fig9_embedding_replication.png", "protocol": "v3.0"}


def rec(section, key, val):
    manifest.setdefault(section, {})[key] = val


x = np.arange(len(BBS))

# ------------------------------------------------------------------ panel A
fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
ax = axes[0, 0]
w = 0.36
for j, m in enumerate(("EB-CBM", "EB-mCBM")):
    means = [lam(bb, m)["lambda_mean"] for bb in BBS]
    sds = [lam(bb, m)["lambda_sd"] for bb in BBS]
    seeds = [lam(bb, m)["lambda_seed"] for bb in BBS]
    q95 = [lam(bb, m)["null"]["lambda_q95"] for bb in BBS]
    ax.bar(x + (j - 0.5) * w, means, w * 0.92, color=COL[m], alpha=0.85,
           label=f"{m} (mean ± SD, dots = seeds)", edgecolor="black", linewidth=0.4)
    ax.errorbar(x + (j - 0.5) * w, means, yerr=sds, fmt="none", ecolor="black",
                elinewidth=0.8, capsize=2)
    for i, s in enumerate(seeds):
        ax.plot(np.full(len(s), x[i] + (j - 0.5) * w), s, "o", ms=2.6,
                color="black", alpha=0.55, zorder=3)
    ax.hlines(q95, x + (j - 0.5) * w - 0.16, x + (j - 0.5) * w + 0.16,
              color="black", lw=1.2, linestyle=(0, (3, 2)))
    rec("A_lambda", f"{bb}|{m}", {"mean": means, "sd": sds, "seeds": seeds,
                                  "null_q95": q95}) if False else None
    for bb, mu, sd, q in zip(BBS, means, sds, q95):
        rec("A_lambda", f"{bb}|{m}", {"mean": mu, "sd": sd, "null_q95": q,
                                      "seeds": [float(v) for v in seeds[BBS.index(bb)]]})
ax.plot([], [], "k", lw=1.2, linestyle=(0, (3, 2)), label="permutation null q95")
ax.set_xticks(x)
ax.set_xticklabels([LABEL[b] for b in BBS], fontsize=7.4)
ax.set_ylabel("Λ (residual-probe macro-AUROC)")
ax.set_ylim(0.2, 0.82)
ax.set_title("A  Concept leakage Λ by backbone (5 seeds)")
ax.legend(fontsize=6.8, loc="upper right", frameon=False)
ax.axhline(0.5, color="gray", lw=0.6, ls=":")

# ------------------------------------------------------------------ panel B
ax = axes[0, 1]
cis = []
for i, bb in enumerate(BBS):
    p = sys_["paired"][bb]["EB-mCBM"]
    d_obs, d_mean = p["delta_lambda"], p["delta_boot_mean"]
    ci = p["bootstrap_ci95"]
    cis.append(ci)
    # CI is the compound-bootstrap distribution of ΔΛ (centred on its bootstrap
    # mean, which sits slightly above the observed plug-in ΔΛ) -> draw the span,
    # the bootstrap mean, and the observed ΔΛ as separate marks.
    ax.hlines(ci[0], x[i] - 0.16, x[i] + 0.16, color="black", lw=1.3, linestyle="--")
    ax.hlines(ci[1], x[i] - 0.16, x[i] + 0.16, color="black", lw=1.3, linestyle="--")
    ax.vlines(x[i], ci[0], ci[1], color="#4C72B0", lw=2.2, alpha=0.75)
    ax.plot(x[i], d_mean, "o", color="#4C72B0", ms=5, zorder=3)
    ax.plot(x[i] + 0.0, d_obs, "D", color="black", ms=4.5, zorder=4)
    rec("B_delta", bb, {"delta_lambda_observed": d_obs,
                        "delta_bootstrap_mean": d_mean,
                        "ci95_bootstrap": list(ci),
                        "reduces_leakage": p["reduces_leakage"]})
ax.plot([], [], color="#4C72B0", lw=2.2, label="95% CI of ΔΛ (10,000 draws)")
ax.plot([], [], "o", color="#4C72B0", ms=5, label="bootstrap mean of ΔΛ")
ax.plot([], [], "D", color="black", ms=4.5, label="observed ΔΛ (plug-in)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([LABEL[b] for b in BBS], fontsize=7.4)
ax.set_ylabel("ΔΛ (EB-mCBM − EB-CBM)")
ax.set_ylim(-0.45, 0.10)
ax.set_title("B  Paired concept-leakage reduction (CI upper < 0 in all five)")
ax.legend(fontsize=6.6, loc="upper right", frameon=False)

# ------------------------------------------------------------------ panel C
ax = axes[1, 0]
w = 0.26
models = ("EB-LR", "EB-CBM", "EB-mCBM")
for j, m in enumerate(models):
    vals = [r[(bb, m)]["macro_f1_12"] for bb in BBS]
    ax.bar(x + (j - 1) * w, vals, w * 0.92, color=COL[m], alpha=0.85, label=m,
           edgecolor="black", linewidth=0.4)
    for i, bb in enumerate(BBS):
        rec("C_macro_f1", f"{bb}|{m}", float(vals[i]))
ax.axhline(0.50, color="red", lw=1.0, ls="--")
ax.text(-0.42, 0.515, "pre-registered learnability gate 0.50", color="red", fontsize=6.8)
ax.set_xticks(x)
ax.set_xticklabels([LABEL[b] for b in BBS], fontsize=7.4)
ax.set_ylabel("pooled OOF macro-F1 (12 MoA classes)")
ax.set_ylim(0, 1.0)
ax.set_title("C  Learnability (EB-CBM 5-seed pooled OOF)")
ax.legend(fontsize=7, loc="lower right", frameon=False, ncol=3)

# ------------------------------------------------------------------ panel D
ax = axes[1, 1]
for j, m in enumerate(("EB-CBM", "EB-mCBM")):
    T = [r[(bb, m)]["T_mean"] for bb in BBS]
    qs = [float(np.mean([p["null_T_q95"] for p in s2_parts(bb, m)])) for bb in BBS]
    ax.bar(x + (j - 0.5) * w, T, w * 0.92, color=COL[m], alpha=0.85, label=m,
           edgecolor="black", linewidth=0.4)
    ax.hlines(qs, x + (j - 0.5) * w - 0.14, x + (j - 0.5) * w + 0.14,
              color="black", lw=1.2, linestyle=(0, (3, 2)))
    for i, bb in enumerate(BBS):
        rec("D_S2", f"{bb}|{m}", {"T_mean": float(T[i]),
                                  "null_T_q95_mean_over_seeds": qs[i],
                                  "p_perm_T_per_seed": [float(p["p_perm_T"]) for p in s2_parts(bb, m)]})
ax.plot([], [], "k", lw=1.2, linestyle=(0, (3, 2)), label="null q95 (mean per seed)")
ax.set_xticks(x)
ax.set_xticklabels([LABEL[b] for b in BBS], fontsize=7.4)
ax.set_ylabel("S2 T = tr(B)/tr(W)")
ax.set_ylim(0, 0.5)
ax.set_title("D  S2 residual label structure (both arms positive)")
ax.legend(fontsize=6.8, loc="upper right", frameon=False)
ax.axhline(0.5, color="gray", lw=0.6, ls=":")

fig.tight_layout(rect=(0, 0, 1, 1))
out = FIG / "fig9_embedding_replication.png"
fig.savefig(out, dpi=200)
plt.close(fig)
manifest["png"] = str(out)
(MET / "fig9_manifest.json").write_text(json.dumps(manifest, indent=2))
print("wrote", out, "and", MET / "fig9_manifest.json")
