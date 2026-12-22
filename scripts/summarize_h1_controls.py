#!/usr/bin/env python3
"""Summarize H1 shuffle-control and residual-probe results with CIs / BH q-values."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path("/home/iris/paper")
RUNS = ROOT / "experiments/runs/primary"
OUT = ROOT / "experiments/metrics/primary"
CLASSES = ["Actin disruptors", "Aurora kinase inhibitors", "Cholesterol-lowering", "DNA damage",
           "DNA replication", "Eg5 inhibitors", "Epithelial", "Kinase inhibitors",
           "Microtubule destabilizers", "Microtubule stabilizers", "Protein degradation",
           "Protein synthesis"]
DMSO = "DMSO"


def mf1(df):
    p = df[[f"p_{c}" for c in CLASSES + [DMSO]]].to_numpy(float)
    p12 = p.copy(); p12[:, -1] = -np.inf
    pred = np.argmax(p12, axis=1)
    y = df["moa"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return float(f1_score(y, pred, labels=list(range(12)), average="macro", zero_division=0)), float((pred == y).mean())


def confusion_by_compound(df):
    p = df[[f"p_{c}" for c in CLASSES + [DMSO]]].to_numpy(float)
    p12 = p.copy(); p12[:, -1] = -np.inf
    pred = np.argmax(p12, axis=1)
    y = df["moa"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    comps = df["compound"].to_numpy()
    uc = np.array(sorted(set(comps)))
    mats = np.zeros((len(uc), 12, 12), dtype=np.int32)
    for ci_, c in enumerate(uc):
        m = comps == c
        np.add.at(mats[ci_], (y[m], pred[m]), 1)
    return uc, mats


def macro_f1_from_confusion(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))), float(tp.sum() / cm.sum())


def compound_boot_diff(clean, shuf, seed=20261221, n_boot=10000):
    key_c = clean["plate"].astype(str) + "|" + clean["well"].astype(str)
    key_s = shuf["plate"].astype(str) + "|" + shuf["well"].astype(str)
    assert list(key_c) == list(key_s), "clean/shuffle keys must align"
    uc, mc = confusion_by_compound(clean)
    uc2, ms = confusion_by_compound(shuf)
    assert list(uc) == list(uc2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uc), size=(n_boot, len(uc)))
    cm_c = mc[idx].sum(axis=1)
    cm_s = ms[idx].sum(axis=1)
    def macro_vec(cms):
        tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
        fp = cms.sum(axis=1) - tp
        fn = cms.sum(axis=2) - tp
        den = 2 * tp + fp + fn
        vals = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
        return vals.mean(axis=1)
    m_clean = macro_vec(cm_c); m_shuf = macro_vec(cm_s); m_diff = m_clean - m_shuf
    def ci(a):
        return {"mean": float(np.mean(a)), "ci_low": float(np.percentile(a, 2.5)), "ci_high": float(np.percentile(a, 97.5))}
    return {"clean": ci(m_clean), "shuf": ci(m_shuf), "clean_minus_shuf": ci(m_diff)}


def main():
    res = {"description": "H1 shuffle controls summary; compound-cluster bootstrap 10,000 resamples; clean vs shuffled-concept OOF matched by plate/well.", "models": {}}
    for m in ["CO-TRUE", "vCBM", "mCBM"]:
        clean_all = pd.read_csv(RUNS / f"{m}_oof_probs.csv")
        shuf_all = pd.read_csv(RUNS / f"{m}_shuffle_oof_probs.csv")
        seeds = sorted(shuf_all["seed"].unique())
        seed_rows = []
        for s in seeds:
            clean = clean_all[clean_all["seed"] == s].reset_index(drop=True)
            shuf = shuf_all[shuf_all["seed"] == s].reset_index(drop=True)
            c_f1, c_acc = mf1(clean); s_f1, s_acc = mf1(shuf)
            boot = compound_boot_diff(clean, shuf, seed=20261221 + int(s))
            seed_rows.append({"seed": int(s), "clean_macro_f1": c_f1, "clean_accuracy": c_acc,
                              "shuffle_macro_f1": s_f1, "shuffle_accuracy": s_acc,
                              "diff_clean_minus_shuffle": c_f1 - s_f1,
                              "shuffle_boot": boot["shuf"],
                              "clean_minus_shuf_boot": boot["clean_minus_shuf"]})
        s0 = seed_rows[0]
        boot0 = compound_boot_diff(clean_all[clean_all.seed == 0].reset_index(drop=True),
                                   shuf_all[shuf_all.seed == 0].reset_index(drop=True))
        res["models"][m] = {
            "n_seeds": len(seeds),
            "shuffle_macro_f1_mean": float(np.mean([r["shuffle_macro_f1"] for r in seed_rows])),
            "shuffle_macro_f1_sd": float(np.std([r["shuffle_macro_f1"] for r in seed_rows], ddof=1)) if len(seed_rows) > 1 else None,
            "shuffle_accuracy_mean": float(np.mean([r["shuffle_accuracy"] for r in seed_rows])),
            "clean_macro_f1_mean": float(np.mean([r["clean_macro_f1"] for r in seed_rows])),
            "clean_minus_shuffle_mean": float(np.mean([r["diff_clean_minus_shuffle"] for r in seed_rows])),
            "seed0": seed_rows[0],
            "seed0_clean_vs_shuffle": boot0,
            "per_seed": seed_rows,
        }
        print(m, "shuffle F1 mean %.3f vs clean %.3f; seed0 diff %.3f CI [%.3f, %.3f]" % (
            res["models"][m]["shuffle_macro_f1_mean"], res["models"][m]["clean_macro_f1_mean"],
            s0["diff_clean_minus_shuffle"], s0["clean_minus_shuf_boot"]["ci_low"], s0["clean_minus_shuf_boot"]["ci_high"]))
    # task-permuted baselines
    res["task_permuted"] = {}
    for m in ["CO-TRUE", "vCBM"]:
        d = pd.read_csv(RUNS / f"{m}_taskperm_oof_probs.csv")
        f1, acc = mf1(d)
        res["task_permuted"][m] = {"macro_f1_12": f1, "accuracy_12": acc}
        print("task-perm", m, round(f1, 3), round(acc, 3))
    Path(OUT / "h1_shuffle_controls_summary_boot.json").write_text(json.dumps(res, indent=2))

    # residual probe BH q-values across the 4 tests
    rp = json.loads((OUT / "h1_residual_probe.json").read_text())
    tests = []
    for m in ["vCBM", "mCBM"]:
        for k in ["p_perm_macro_f1", "p_perm_macro_auroc"]:
            tests.append((m, k.replace("p_perm_", ""), float(rp[m][k])))
    ps = np.array([t[2] for t in tests])
    order = np.argsort(ps)
    q = np.empty_like(ps)
    n = len(ps); prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = min(prev, ps[i] * n / (rank + 1))
        q[i] = val; prev = val
    bh = [{"model": t[0], "metric": t[1], "p_perm": t[2], "q_bh": float(q[i])} for i, t in enumerate(tests)]
    (OUT / "h1_residual_probe_bh.json").write_text(json.dumps({"tests": bh, "note": "BH-FDR across 4 residual-probe tests (2 models x macro-F1/macro-AUROC)."}, indent=2))
    print("BH residual:", json.dumps(bh))


if __name__ == "__main__":
    main()
