#!/usr/bin/env python3
"""Render Day-3 concept sanity-check figures from experiments/day3/*.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/iris/paper")
DAY3 = ROOT / "experiments/day3"

# --- Panel A: class x concept z-score heatmap ---
z = pd.read_csv(DAY3 / "class_concept_zscores.csv").set_index("label")
# order: DMSO last
if "DMSO" in z.index:
    z = pd.concat([z.drop(index="DMSO"), z.loc[["DMSO"]]])
concepts = list(z.columns)
moas = list(z.index)

fig, ax = plt.subplots(figsize=(12.5, 6.2))
vmax = float(np.nanmax(np.abs(z.to_numpy())))
im = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(concepts)))
ax.set_xticklabels(concepts, rotation=55, ha="right", fontsize=8)
ax.set_yticks(range(len(moas)))
ax.set_yticklabels(moas, fontsize=8)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        val = z.iat[i, j]
        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.6,
                color="black" if abs(val) < 0.65 * vmax else "white")
ax.set_title("Day-3 sanity check: mean concept z-score (well level) relative to DMSO\n"
             "All labelled wells, descriptive only (not held-out evidence)", fontsize=10)
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cbar.set_label("Mean z relative to DMSO", fontsize=8)
fig.tight_layout()
fig.savefig(DAY3 / "fig_concept_moa_zscores.png", dpi=200)
plt.close(fig)

# --- Panel B: oriented AUROC for directional links ---
s = pd.read_csv(DAY3 / "link_sanity_checks.csv")
d = s[s["type"] == "directional"].copy()
d["link"] = d["concept"] + " → " + d["moa"] + " (" + d["direction"] + ")"
d = d.sort_values(["moa", "concept"]).reset_index(drop=True)
mat = d[["auc_other_oriented", "auc_dmso_oriented"]].to_numpy()

fig, ax = plt.subplots(figsize=(6.8, 7.8))
im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
ax.set_xticks([0, 1])
ax.set_xticklabels(["vs other treated MoAs", "vs DMSO"], fontsize=8)
ax.set_yticks(range(len(d)))
ax.set_yticklabels(d["link"], fontsize=7.5)
for i in range(len(d)):
    for j, qcol in enumerate(["q_other", "q_dmso"]):
        val = mat[i, j]
        star = "*" if d.loc[i, qcol] < 0.05 else ""
        ax.text(j, i, f"{val:.2f}{star}", ha="center", va="center", fontsize=7,
                color="black" if 0.2 < val < 0.8 else "white")
ax.axvline(0.5, color="k", lw=0.8, ls="--")
# draw separator line between columns to indicate 0.5 is inside the heatmap, not a divider
ax.set_title("Pre-registered directional links: oriented AUROC (>.5 = concordant)\n"
             "* BH-FDR q < 0.05; 22 links, 302 treated + 330 DMSO wells", fontsize=9.5)
cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label("Oriented AUROC", fontsize=8)
fig.tight_layout()
fig.savefig(DAY3 / "fig_link_oriented_auroc.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("saved figures to", DAY3)
