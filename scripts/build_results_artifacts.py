#!/usr/bin/env python3
"""Build consolidated result tables and figures for the ConceptFaith-Bio audit.

Reads only computed outputs under experiments/metrics, experiments/runs and
experiments/day3; writes tables/figures under experiments/tables and
experiments/figures plus experiments/results_summary.json.

Run with /home/iris/.pyenv/shims/python3.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/iris/paper")
MET = ROOT / "experiments/metrics"
DAY3 = ROOT / "experiments/day3"
RUNS = ROOT / "experiments/runs"
TAB = ROOT / "experiments/tables"
FIG = ROOT / "experiments/figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
MODES = ["primary", "random", "plate"]
MODELS = ["BB-LR", "BB-MLP", "CO-TRUE", "vCBM", "mCBM"]
COLORS = {"CO-TRUE": "#4C72B0", "vCBM": "#DD8452", "mCBM": "#55A868", "BB-LR": "#8172B3", "BB-MLP": "#937860"}


def read_json(p):
    return json.loads(Path(p).read_text())


def md_table(df, path):
    """Save DataFrame as markdown table (rounded floats)."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    lines = ["| " + " | ".join(map(str, out.columns)) + " |",
             "|" + "|".join(["---"] * len(out.columns)) + "|"]
    for _, r in out.iterrows():
        lines.append("| " + " | ".join(str(x) for x in r.tolist()) + " |")
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------- Table 1: model performance across splits ----------------
perf_rows = []
for mode in MODES:
    d = pd.read_csv(MET / mode / "model_summary.csv")
    for _, r in d.iterrows():
        perf_rows.append({
            "mode": mode, "model": r["model"], "n_wells_treated": int(r["n_wells_treated"]),
            "macro_f1_12": r["macro_f1_12"], "macro_f1_12_ci_low": r["macro_f1_12_ci_low"],
            "macro_f1_12_ci_high": r["macro_f1_12_ci_high"], "accuracy_12": r["accuracy_12"],
            "accuracy_12_ci_low": r["accuracy_12_ci_low"], "accuracy_12_ci_high": r["accuracy_12_ci_high"],
            "macro_f1_13_all": r["macro_f1_13_all"], "accuracy_13_all": r["accuracy_13_all"],
            "seed_macro_f1_12_mean": r.get("seed_macro_f1_12_mean"),
            "seed_macro_f1_12_sd": r.get("seed_macro_f1_12_sd"),
            "n_seeds": r.get("n_seeds"),
        })
perf = pd.DataFrame(perf_rows)
perf.to_csv(TAB / "table1_model_performance.csv", index=False)
md_table(perf, TAB / "table1_model_performance.md")

# ---------------- Table 2: H1 concept leakage & controls ----------------
h1_rows = []
for mode in MODES:
    h1 = read_json(MET / mode / "h1_concept_leakage.json")
    for gap, g in h1["gaps"].items():
        pair_key = [k for k in g["pairwise_diff"] if " - " in k][0]
        pair = g["pairwise_diff"][pair_key]
        h1_rows.append({
            "mode": mode, "gap": gap, "pair": pair_key, "point": pair["point"],
            "ci_low": pair["ci_low"], "ci_high": pair["ci_high"], "p_boot_two_sided": pair["p_two_sided_boot"],
            "left_model_f1": list(g["point"].values())[0], "right_model_f1": list(g["point"].values())[1],
        })
h1_tab = pd.DataFrame(h1_rows)
h1_tab.to_csv(TAB / "table2_h1_leakage_gaps.csv", index=False)
md_table(h1_tab, TAB / "table2_h1_leakage_gaps.md")

# H1 concept prediction error
cp_rows = []
for mode in ["primary", "random", "plate"]:
    d = pd.read_csv(MET / mode / "h1_concept_prediction_error.csv")
    for m, sub in d.groupby("model"):
        cp_rows.append({"mode": mode, "model": m, "mean_r2": sub["r2"].mean(), "min_r2": sub["r2"].min(),
                        "mean_mae": sub["mae"].mean(), "mean_pearson_r": sub["pearson_r"].mean()})
cp_tab = pd.DataFrame(cp_rows)
cp_tab.to_csv(TAB / "table2_h1_concept_prediction_error.csv", index=False)

# H1 shuffle summary boot
shuf_boot_path = MET / "primary" / "h1_shuffle_controls_summary_boot.json"
shuf_rows = []
if shuf_boot_path.exists():
    sb = read_json(shuf_boot_path)
    for m, v in sb["models"].items():
        s0 = v["seed0"]
        shuf_rows.append({
            "model": m, "n_seeds": v["n_seeds"], "clean_macro_f1_mean": v["clean_macro_f1_mean"],
            "shuffle_macro_f1_mean": v["shuffle_macro_f1_mean"], "shuffle_macro_f1_sd": v["shuffle_macro_f1_sd"],
            "clean_minus_shuffle_mean": v["clean_minus_shuffle_mean"],
            "seed0_clean": s0["clean_macro_f1"], "seed0_shuffle": s0["shuffle_macro_f1"],
            "seed0_diff_ci_low": s0["clean_minus_shuf_boot"]["ci_low"],
            "seed0_diff_ci_high": s0["clean_minus_shuf_boot"]["ci_high"],
            "seed0_shuffle_ci_low": s0["shuffle_boot"]["ci_low"],
            "seed0_shuffle_ci_high": s0["shuffle_boot"]["ci_high"],
        })
    for m, v in sb.get("task_permuted", {}).items():
        shuf_rows.append({"model": f"{m}_task_permuted", "n_seeds": 1, "shuffle_macro_f1_mean": v["macro_f1_12"]})
shuf_tab = pd.DataFrame(shuf_rows)
shuf_tab.to_csv(TAB / "table2_h1_shuffle_controls.csv", index=False)
md_table(shuf_tab, TAB / "table2_h1_shuffle_controls.md")

# H1 residual probe + BH
rp = read_json(MET / "primary" / "h1_residual_probe.json")
rp_bh = None
for bh_path in [MET / "corrections" / "h1_residual_probe_bh_corrected.json", MET / "primary" / "h1_residual_probe_bh.json"]:
    if bh_path.exists():
        rp_bh = read_json(bh_path)
        break
rp_rows = []
for m, v in rp.items():
    q_f1 = q_auc = None
    if rp_bh:
        for t in rp_bh["tests"]:
            if t["model"] == m and t["metric"] == "macro_f1": q_f1 = t["q_bh"]
            if t["model"] == m and t["metric"] == "macro_auroc": q_auc = t["q_bh"]
    rp_rows.append({"model": m, "observed_macro_f1": v["observed_macro_f1"], "null_macro_f1_mean": v["null_macro_f1_mean"],
                    "null_macro_f1_sd": v["null_macro_f1_sd"], "p_perm_macro_f1": v["p_perm_macro_f1"], "q_bh_macro_f1": q_f1,
                    "observed_macro_auroc": v["observed_macro_auroc"], "null_macro_auroc_mean": v["null_macro_auroc_mean"],
                    "null_macro_auroc_sd": v["null_macro_auroc_sd"], "p_perm_macro_auroc": v["p_perm_macro_auroc"],
                    "q_bh_macro_auroc": q_auc, "n_wells": v["n_wells"], "n_perm": v["n_perm"]})
rp_tab = pd.DataFrame(rp_rows)
rp_tab.to_csv(TAB / "table2_h1_residual_probe.csv", index=False)
md_table(rp_tab, TAB / "table2_h1_residual_probe.md")

# ---------------- Table 3: H2 necessity/sufficiency ----------------
h2_primary = pd.read_csv(MET / "primary" / "h2_necessity_sufficiency.csv")
h2_primary.to_csv(TAB / "table3_h2_necessity_sufficiency_primary.csv", index=False)
h2_cols = ["model", "k", "intact_macro_f1", "nec_drop_topk", "nec_drop_randomk_mean", "nec_drop_diff",
           "nec_drop_diff_ci_low", "nec_drop_diff_ci_high", "macro_f1_suff_topk", "macro_f1_suff_randomk_mean",
           "present_topk", "present_randomk_mean"]
h2_small = h2_primary[h2_primary["k"].isin([1, 3, 5])][h2_cols].copy()
h2_small.to_csv(TAB / "table3_h2_selected.csv", index=False)
md_table(h2_small, TAB / "table3_h2_selected.md")

# ---------------- Table 4: H3 link concordance ----------------
h3_rows = []
for mode in MODES:
    summ = read_json(MET / mode / "h3_link_concordance_summary.json")
    for key, v in summ.items():
        if "concordance_oriented_auc_gt_0.5" in v:
            model, kind = key.split(":", 1)
            h3_rows.append({
                "mode": mode, "model": model, "kind": kind, "n_links": v["n_links"],
                "concordance": v["concordance_oriented_auc_gt_0.5"],
                "conc_ci_low": v["bootstrap_concordance"]["ci_low"], "conc_ci_high": v["bootstrap_concordance"]["ci_high"],
                "mean_oriented_auc": v["mean_oriented_auc"],
                "mean_ci_low": v["bootstrap_mean_oriented"]["ci_low"], "mean_ci_high": v["bootstrap_mean_oriented"]["ci_high"],
                "perm_p": v["permutation_null_mean_oriented"]["p_perm_ge_observed"],
                "perm_null_mean": v["permutation_null_mean_oriented"]["null_mean"],
            })
        elif "top1_in_expected" in v:
            model = key.split(":", 1)[0]
            h3_rows.append({"mode": mode, "model": model, "kind": "attribution_validity",
                            "attribution_top1_in_expected": v["top1_in_expected"],
                            "attribution_top3_intersects_expected": v["top3_intersects_expected"],
                            "n_wells_with_expected_set": v["n_wells_with_expected_set"]})
h3_tab = pd.DataFrame(h3_rows)
h3_tab.to_csv(TAB / "table4_h3_link_concordance.csv", index=False)
md_table(h3_tab, TAB / "table4_h3_link_concordance.md")

# H3 attribution-based secondary
att_path = MET / "primary" / "h3_attribution_concordance_summary.json"
att_rows = []
if att_path.exists():
    att = read_json(att_path)
    for key, v in att.items():
        model = key.split(":", 1)[0]
        att_rows.append({"model": model, "kind": "attribution", "concordance": v["concordance_oriented_auc_gt_0.5"],
                         "mean_oriented_auc": v["mean_oriented_auc"],
                         "perm_p": v["permutation_null_mean_oriented"]["p_perm_ge_observed"]})
att_tab = pd.DataFrame(att_rows)
if len(att_tab):
    att_tab.to_csv(TAB / "table4_h3_attribution_concordance.csv", index=False)
    md_table(att_tab, TAB / "table4_h3_attribution_concordance.md")

# H3 heldout MoA
hm = pd.read_csv(MET / "heldout_moa" / "heldout_moa_summary.csv")
hm.to_csv(TAB / "table4_h3_heldout_moa.csv", index=False)
hm_json = read_json(MET / "heldout_moa" / "heldout_moa_summary.json")
hm_macro = pd.DataFrame([{"comparison": k, **v} for k, v in hm_json["macro"].items()])
hm_macro.to_csv(TAB / "table4_h3_heldout_moa_macro.csv", index=False)
md_table(hm_macro, TAB / "table4_h3_heldout_moa_macro.md")

# ---------------- Table 5: H4 intervention ----------------
h4_rows = []
for mode in MODES:
    h4 = read_json(MET / mode / "h4_intervention.json")
    for m in ["CO-TRUE", "vCBM", "mCBM"]:
        c = h4["clamping"][m]
        d = h4["donor_swap"][m]
        h4_rows.append({
            "mode": mode, "model": m, "clamp_mean_oriented_delta_p": c["mean_oriented_delta_p"],
            "clamp_ci_low": c["bootstrap_mean_ci_low"], "clamp_ci_high": c["bootstrap_mean_ci_high"],
            "clamp_sign_concordance": c["sign_concordance"], "clamp_perm_p": c["p_perm_ge_observed"],
            "swap_delta_diff": d["delta_difference_mean"], "swap_delta_ci_low": d["delta_difference_ci_low"],
            "swap_delta_ci_high": d["delta_difference_ci_high"], "swap_switch_diff": d["switch_difference"],
            "swap_switch_ci_low": d["switch_difference_ci_low"], "swap_switch_ci_high": d["switch_difference_ci_high"],
        })
h4_tab = pd.DataFrame(h4_rows)
h4_tab.to_csv(TAB / "table5_h4_intervention.csv", index=False)
md_table(h4_tab, TAB / "table5_h4_intervention.md")

# ---------------- Table 6: H5 cross-mode + jitter ----------------
cross = pd.read_csv(MET / "cross_mode_comparison.csv")
cross.to_csv(TAB / "table6_h5_cross_mode_comparison.csv", index=False)
md_table(cross, TAB / "table6_h5_cross_mode_comparison.md")
jit = read_json(MET / "primary" / "h5_robustness_jitter.json")
jit_rows = []
for m, v in jit["models"].items():
    jit_rows.append({
        "model": m, "clean_macro_f1_12": v["clean_macro_f1_12"],
        "jitter_macro_f1_12_mean": v["jitter_macro_f1_12_mean"], "jitter_macro_f1_12_sd": v["jitter_macro_f1_12_sd"],
        "macro_f1_drop_mean": v["macro_f1_drop_mean"],
        "clean_accuracy_12": v["clean_accuracy_12"], "jitter_accuracy_12_mean": v["jitter_accuracy_12_mean"],
        "jitter_accuracy_12_sd": v["jitter_accuracy_12_sd"], "accuracy_drop_mean": v["accuracy_drop_mean"],
        "link_concordance_jitter_mean": v.get("link_concordance_jitter_mean"),
        "link_mean_oriented_auc_jitter_mean": v.get("link_mean_oriented_auc_jitter_mean"),
        "n_draws": v["n_draws"],
    })
jit_tab = pd.DataFrame(jit_rows)
jit_tab.to_csv(TAB / "table6_h5_robustness_jitter.csv", index=False)
md_table(jit_tab, TAB / "table6_h5_robustness_jitter.md")

# ---------------- Table 7: H6 dose-response ----------------
dr = pd.read_csv(DAY3 / "dose_response_spearman.csv")
dr_link = pd.read_csv(DAY3 / "dose_response_link_summary.csv")
dr_concept = dr.groupby("concept")["rho"].agg(["median", "mean", "count"]).reset_index().sort_values("median")
dr_concept.to_csv(TAB / "table7_h6_dose_response_by_concept.csv", index=False)
dr_link.to_csv(TAB / "table7_h6_dose_response_links.csv", index=False)
md_table(dr_concept, TAB / "table7_h6_dose_response_by_concept.md")

# ---------------- results_summary.json ----------------
summary = {
    "model_performance": perf.to_dict(orient="records"),
    "h1_gaps": h1_tab.to_dict(orient="records"),
    "h1_concept_prediction_error": cp_tab.to_dict(orient="records"),
    "h1_shuffle_controls": shuf_tab.to_dict(orient="records"),
    "h1_residual_probe": rp_tab.to_dict(orient="records"),
    "h2_selected": h2_small.to_dict(orient="records"),
    "h3_primary_summary": h3_tab[h3_tab["mode"] == "primary"].to_dict(orient="records"),
    "h3_heldout_moa_macro": hm_macro.to_dict(orient="records"),
    "h4_intervention": h4_tab.to_dict(orient="records"),
    "h5_cross_mode": cross.to_dict(orient="records"),
    "h5_jitter": jit_tab.to_dict(orient="records"),
    "h6_day3": read_json(DAY3 / "day3_summary.json"),
}
(ROOT / "experiments/results_summary.json").write_text(json.dumps(summary, indent=2, default=float))

# ============================ FIGURES ============================
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})

# ---- Figure 1: H1 concept leakage ----
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
ax = axes[0]
h1p = read_json(MET / "primary" / "h1_concept_leakage.json")
labels, pts, lo, hi = [], [], [], []
for gap in ["G_suff_BB-LR_vs_CO-TRUE", "G_suff_BB-MLP_vs_CO-TRUE", "Delta_leak_vCBM_vs_CO-TRUE", "Delta_leak_mCBM_vs_CO-TRUE"]:
    g = h1p["gaps"][gap]; pair = list(g["pairwise_diff"].values())[0]
    labels.append(gap.replace("G_suff_", "full−true\n").replace("_vs_CO-TRUE", "").replace("Delta_leak_", "learned−true\n"))
    pts.append(pair["point"]); lo.append(pair["ci_low"]); hi.append(pair["ci_high"])
y = np.arange(len(labels))
ax.errorbar(pts, y, xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)], fmt="o", color="black", capsize=3)
ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel("Macro-F1 difference (95% compound bootstrap CI)")
ax.set_title("A. Primary split: concept-leakage / sufficiency gaps")
ax.invert_yaxis()

ax = axes[1]
if len(shuf_tab):
    ms = ["CO-TRUE", "vCBM", "mCBM"]
    x = np.arange(len(ms)); w = 0.36
    clean = [float(shuf_tab.loc[shuf_tab.model == m, "clean_macro_f1_mean"].iloc[0]) for m in ms]
    shufv = [float(shuf_tab.loc[shuf_tab.model == m, "shuffle_macro_f1_mean"].iloc[0]) for m in ms]
    sds = [float(shuf_tab.loc[shuf_tab.model == m, "shuffle_macro_f1_sd"].iloc[0]) if pd.notna(shuf_tab.loc[shuf_tab.model == m, "shuffle_macro_f1_sd"].iloc[0]) else 0 for m in ms]
    ax.bar(x - w/2, clean, w, label="clean concepts", color="#4C72B0")
    ax.bar(x + w/2, shufv, w, yerr=sds, label="shuffled concept targets", color="#C44E52", capsize=3)
    ax.axhline(1/12, color="grey", ls=":", lw=1, label="chance (1/12)")
    ax.set_xticks(x); ax.set_xticklabels(ms)
    ax.set_ylabel("macro-F1 (12 MoA classes)"); ax.set_ylim(0, 1.05)
    ax.set_title("B. Concept-shuffle control (5 seeds; mean±SD)")
    ax.legend(fontsize=6.8, loc="upper right")

ax = axes[2]
rp = read_json(MET / "primary" / "h1_residual_probe.json")
ms = ["vCBM", "mCBM"]
x = np.arange(len(ms)); w = 0.35
obs = [rp[m]["observed_macro_auroc"] for m in ms]
null = [rp[m]["null_macro_auroc_mean"] for m in ms]
nullsd = [rp[m]["null_macro_auroc_sd"] for m in ms]
ax.bar(x - w/2, obs, w, label="observed residual probe", color="#4C72B0")
ax.bar(x + w/2, null, w, yerr=nullsd, label="label-permutation null", color="#999999", capsize=3)
ax.axhline(0.5, color="grey", ls=":", lw=1)
ymax = 1.15 * max(max(obs), max(np.array(null) + np.array(nullsd)))
ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylim(0, ymax)
ax.set_ylabel("macro-AUROC")
for i, m in enumerate(ms):
    top = max(max(obs[i], null[i] + nullsd[i]) + 0.02, 0.53)
    ax.text(i, top, f"p={rp[m]['p_perm_macro_auroc']:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_title("C. Residual probe (H1)")
ax.legend(fontsize=6.8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig1_h1_concept_leakage.png", dpi=220)
plt.close(fig)

# ---- Figure 2: H2 necessity/sufficiency ----
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
for ax, metric, ylabel, title in [
    (axes[0], "nec_drop", "drop in p(true class)", "A. Necessity: ablation drop (top-k vs random-k)"),
    (axes[1], "macro_f1_suff", "macro-F1 with top-k retained", "B. Sufficiency: macro-F1 (top-k vs random-k)"),
    (axes[2], "present", "fraction predictions unchanged", "C. Prediction preservation (top-k vs random-k)"),
]:
    for m in ["CO-TRUE", "vCBM", "mCBM"]:
        sub = h2_primary[h2_primary.model == m].sort_values("k")
        top_col = {"nec_drop": "nec_drop_topk", "macro_f1_suff": "macro_f1_suff_topk", "present": "present_topk"}[metric]
        rand_col = {"nec_drop": "nec_drop_randomk_mean", "macro_f1_suff": "macro_f1_suff_randomk_mean", "present": "present_randomk_mean"}[metric]
        ax.plot(sub["k"], sub[top_col], marker="o", color=COLORS[m], label=f"{m} top-k")
        ax.plot(sub["k"], sub[rand_col], marker="x", ls="--", color=COLORS[m], alpha=0.6, label=f"{m} random-k")
    ax.set_xlabel("k concepts retained/ablated"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.set_xticks([1, 3, 5, 7]); ax.grid(alpha=0.25)
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=6, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(FIG / "fig2_h2_necessity_sufficiency.png", dpi=220)
plt.close(fig)

# ---- Figure 3: H3 biology ----
fig = plt.figure(figsize=(13.5, 9.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.38)
# A: class-concept heatmap (true concepts, all labelled wells - descriptive)
ax = fig.add_subplot(gs[0, 0])
z = pd.read_csv(DAY3 / "class_concept_zscores.csv").set_index("label")
if "DMSO" in z.index:
    z = pd.concat([z.drop(index="DMSO"), z.loc[["DMSO"]]])
im = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-5, vmax=5)
ax.set_xticks(range(len(z.columns))); ax.set_xticklabels(z.columns, rotation=55, ha="right", fontsize=6.5)
ax.set_yticks(range(len(z.index))); ax.set_yticklabels(z.index, fontsize=6.8)
ax.set_title("A. True concepts: class mean z-score (descriptive, Day 3)")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02).set_label("z vs DMSO", fontsize=7)
# B: heldout-compound model-activation oriented AUROC per MoA (vCBM)
ax = fig.add_subplot(gs[0, 1])
h3df = pd.read_csv(MET / "primary" / "h3_link_concordance.csv")
pv = h3df[(h3df.model == "vCBM") & (h3df.kind == "model_activation")]
moas = sorted(pv["moa"].unique())
vals = [pv[pv.moa == m]["auc_oriented_other"].mean() for m in moas]
cols = ["#55A868" if v > 0.5 else "#C44E52" for v in vals]
ax.barh(np.arange(len(moas)), vals, color=cols)
ax.axvline(0.5, color="black", ls="--", lw=0.8)
ax.set_yticks(np.arange(len(moas))); ax.set_yticklabels(moas, fontsize=7)
ax.set_xlim(0, 1); ax.set_xlabel("mean oriented AUROC (held-out compounds)")
ax.set_title("B. H3 model activations (vCBM, primary, held-out compounds)")
# C: heldout-MoA per-class oriented AUROC (model activation vs other / vs DMSO)
ax = fig.add_subplot(gs[1, 0])
hmj = hm_json["folds"]
classes = [c for c in hmj if hmj[c]["n_links"] > 0]
x = np.arange(len(classes)); w = 0.38
obs_other = [hmj[c]["observed_mean_oriented_model_vs_other"] for c in classes]
hmcsv = pd.read_csv(MET / "heldout_moa" / "heldout_moa_summary.csv")
vs_dmso = [float(hmcsv[(hmcsv.heldout_moa == c) & (hmcsv.kind == "model_activation") & (hmcsv.comparison == "vs_DMSO")]["mean_oriented_auc"].iloc[0]) for c in classes]
ax.bar(x - w/2, obs_other, w, label="vs other treated", color="#4C72B0")
ax.bar(x + w/2, vs_dmso, w, label="vs DMSO", color="#DD8452")
ax.axhline(0.5, color="black", ls="--", lw=0.8)
short = {"Actin disruptors": "Actin", "Aurora kinase inhibitors": "Aurora", "DNA damage": "DNA\ndamage",
         "DNA replication": "DNA\nrepl.", "Eg5 inhibitors": "Eg5", "Microtubule destabilizers": "MT\ndestab.",
         "Microtubule stabilizers": "MT\nstab.", "Protein synthesis": "Protein\nsyn."}
ax.set_xticks(x); ax.set_xticklabels([short.get(c, c) for c in classes], fontsize=7)
ax.set_ylim(0, 1); ax.set_ylabel("mean oriented AUROC")
ax.set_title("C. Held-out-MoA encoder (leave-one-MoA-out)")
ax.legend(fontsize=7)
# D: link concordance across models/modes
ax = fig.add_subplot(gs[1, 1])
h3t = h3_tab[(h3_tab["kind"] == "model_activation") & (h3_tab["mode"].isin(["primary", "random", "plate"]))]
mods = ["CO-TRUE", "vCBM", "mCBM"]
xx = np.arange(len(mods)); w = 0.25
for i, mode in enumerate(["primary", "random", "plate"]):
    vals = []
    for m in mods:
        sub = h3t[(h3t["mode"] == mode) & (h3t["model"] == m)]
        vals.append(float(sub["concordance"].iloc[0]) if len(sub) else np.nan)
    ax.bar(xx + (i - 1) * w, vals, w, label=mode)
ax.axhline(0.5, color="black", ls="--", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels(mods); ax.set_ylim(0, 1)
ax.set_ylabel("fraction of 22 links oriented AUROC > 0.5")
ax.set_title("D. Directional link concordance by split")
ax.legend(fontsize=7)
fig.savefig(FIG / "fig3_h3_biology.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---- Figure 4: H4 intervention ----
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
ax = axes[0]
h4p = read_json(MET / "primary" / "h4_intervention.json")
ms = ["CO-TRUE", "vCBM", "mCBM"]
x = np.arange(len(ms))
for mode, offset, alpha in [("primary", -0.25, 1.0), ("random", 0.0, 0.65), ("plate", 0.25, 0.4)]:
    h = read_json(MET / mode / "h4_intervention.json")
    pts = [h["clamping"][m]["mean_oriented_delta_p"] for m in ms]
    lo = [h["clamping"][m]["bootstrap_mean_ci_low"] for m in ms]
    hi = [h["clamping"][m]["bootstrap_mean_ci_high"] for m in ms]
    ax.errorbar(x + offset, pts, yerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)], fmt="o", capsize=3, alpha=alpha, label=mode)
ax.axhline(0, color="grey", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylabel("mean oriented Δp(MoA)")
ax.set_title("A. Concept clamping (high vs low, linked concepts)")
ax.legend(fontsize=7)

for ax, key, ylabel, title in [
    (axes[1], "delta", "Δp(donor class) top1 − random", "B. Donor swap: probability shift"),
    (axes[2], "switch", "switch-to-donor top1 − random", "C. Donor swap: prediction switch"),
]:
    for mode, offset, alpha in [("primary", -0.25, 1.0), ("random", 0.0, 0.65), ("plate", 0.25, 0.4)]:
        h = read_json(MET / mode / "h4_intervention.json")
        if key == "delta":
            pts = [h["donor_swap"][m]["delta_difference_mean"] for m in ms]
            lo = [h["donor_swap"][m]["delta_difference_ci_low"] for m in ms]
            hi = [h["donor_swap"][m]["delta_difference_ci_high"] for m in ms]
        else:
            pts = [h["donor_swap"][m]["switch_difference"] for m in ms]
            lo = [h["donor_swap"][m]["switch_difference_ci_low"] for m in ms]
            hi = [h["donor_swap"][m]["switch_difference_ci_high"] for m in ms]
        ax.errorbar(x + offset, pts, yerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)], fmt="o", capsize=3, alpha=alpha, label=mode)
    ax.axhline(0, color="grey", ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(ms); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig4_h4_intervention.png", dpi=220)
plt.close(fig)

# ---- Figure 5: H5 data leakage and jitter ----
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
ax = axes[0]
xx = np.arange(len(MODELS)); w = 0.26
for i, mode in enumerate(MODES):
    sub = perf[perf["mode"] == mode].set_index("model").loc[MODELS]
    ax.bar(xx + (i - 1) * w, sub["macro_f1_12"], w, label=mode)
ax.set_xticks(xx); ax.set_xticklabels(MODELS); ax.set_ylim(0, 1.05)
ax.set_ylabel("macro-F1 (12 MoA classes, seed 0)")
ax.set_title("A. Model performance by split regime")
ax.legend(fontsize=7)
ax = axes[1]
for i, (sec, lab) in enumerate([("random_minus_primary", "random − primary"), ("plate_minus_primary_treated12", "plate − primary")]):
    sub = cross[cross["section"] == sec].set_index("key").loc[MODELS]
    pts = sub["diff_a_minus_b"].to_numpy()
    lo = sub["diff_ci_low"].to_numpy(); hi = sub["diff_ci_high"].to_numpy()
    ax.errorbar(xx + (i - 0.5) * 0.3, pts, yerr=[pts - lo, hi - pts], fmt="o", capsize=3, label=lab)
ax.axhline(0, color="grey", ls="--", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels(MODELS); ax.set_ylabel("paired macro-F1 difference")
ax.set_title("B. Data-leakage inflation (paired compound bootstrap CI)")
ax.legend(fontsize=7)
ax = axes[2]
jit_df = jit_tab.set_index("model")
msj = ["BB-LR", "BB-MLP", "vCBM", "mCBM"]
xj = np.arange(len(msj)); wj = 0.36
ax.bar(xj - wj/2, [jit_df.loc[m, "clean_macro_f1_12"] for m in msj], wj, label="clean", color="#4C72B0")
ax.bar(xj + wj/2, [jit_df.loc[m, "jitter_macro_f1_12_mean"] for m in msj], wj, yerr=[jit_df.loc[m, "jitter_macro_f1_12_sd"] for m in msj], label="intensity jitter", color="#C44E52", capsize=3)
ax.set_xticks(xj); ax.set_xticklabels(msj); ax.set_ylim(0, 1.05)
ax.set_ylabel("macro-F1 (12 MoA classes)")
ax.set_title("C. Profile-level stain-intensity jitter (5 draws)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig5_h5_splits_robustness.png", dpi=220)
plt.close(fig)

# ---- Figure 6: H6 dose-response ----
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axes[0]
ax.hist(dr["rho"], bins=np.linspace(-1, 1, 21), color="#4C72B0", edgecolor="white")
ax.axvline(0, color="black", ls="--", lw=0.8)
ax.axvline(dr["rho"].median(), color="#C44E52", lw=1.2, label=f"median ρ={dr['rho'].median():.3f}")
ax.set_xlabel("Spearman ρ(log10 concentration, concept)"); ax.set_ylabel("number of compound×concept series")
ax.set_title("A. All dose-response series (19 compounds, 266 series)")
ax.legend(fontsize=7)
ax = axes[1]
dr_c = dr.groupby("concept")["rho"].median().sort_values()
ax.barh(np.arange(len(dr_c)), dr_c.values, color=["#55A868" if v > 0 else "#C44E52" for v in dr_c.values])
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(np.arange(len(dr_c))); ax.set_yticklabels(dr_c.index, fontsize=6.8)
ax.set_xlabel("median Spearman ρ across 19 compounds")
ax.set_title("B. Per-concept median dose-response ρ")
fig.tight_layout()
fig.savefig(FIG / "fig6_h6_dose_response.png", dpi=220)
plt.close(fig)

print("wrote tables to", TAB)
print("wrote figures to", FIG)
