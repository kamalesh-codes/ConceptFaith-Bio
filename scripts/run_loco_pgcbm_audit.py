#!/usr/bin/env python3
"""Row 9 — PG-CBM leave-one-compound-out (LOCO) audit (protocol v2.1, ``experiments/
protocol.md`` §12 dated 2026-12-26; pre-registered before any LOCO run).

Inputs: the LOCO training run directories produced by the frozen pipeline
(``conceptfaith.cli.train_profile --config-name experiment/train_profile_* split=loco``):

* vCBM run dir with ``vCBM_oof_probs.csv`` + ``vCBM_oof_concepts.csv`` (38 folds x 5 seeds)
* PG-CBM run dir with ``PG-CBM_oof_probs.csv`` + ``PG-CBM_oof_concepts.csv``
  (λ_ld = 1.0, λ_sc = 0.1, τ = 0.1, class_mean surrogate, no shuffle).

Endpoints (fixed by the v2.1 pre-registration):

* **Primary** — H3 directional-link concordance on the pooled LOCO OOF predicted concepts,
  frozen convention (seed-0 predicted concepts; 22 directional links; 2,000 compound
  bootstrap and 1,000 compound-label permutations as descriptive nulls). Class value =
  mean oriented AUROC of that class's links; macro = mean over the 8 classes with >= 1
  link. Contrast Δ = PG-CBM − vCBM paired by class; non-inferior iff the 95% class-level
  bootstrap CI lower bound >= −0.03; exact two-sided paired sign-flip p (2^8).
* **Secondary (descriptive)** — seed-averaged predicted-concept link concordance;
  pooled 12-class macro-F1 / accuracy per seed (5 seeds) + paired compound-cluster
  bootstrap Δ macro-F1; true-concept link reference.

Outputs (default ``experiments/metrics/pgcbm/loco``):
``loco_h3_links.csv``, ``loco_class_table.csv``, ``loco_pgcbm_audit_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compute_faithfulness_metrics import CONCEPTS, DMSO, link_metrics, load_links  # noqa: E402
from model_utils import ROOT, save_json  # noqa: E402
from run_heldout_moa_pgcbm import paired_contrast  # noqa: E402
from run_pgcbm_audit_summary import (  # noqa: E402
    _model_performance,
    _paired_bootstrap_primary,
)

DEFAULT_OUT = ROOT / "experiments/metrics/pgcbm/loco"
BOOT_SEED = 20261225
N_BOOT_CLASS = 10000
NI_MARGIN = -0.03
LINK_BOOT = 2000
LINK_PERM = 1000

# Frozen v1.0 primary-split H3 reference values (provenance:
# ``experiments/metrics/primary/h3_link_concordance_summary.json``) — context only.
FROZEN_PRIMARY_REFERENCE = {
    "vCBM:model_activation": {"concordance": 0.6363636363636364, "mean_oriented_auc": 0.5778996773044447},
    "vCBM:true_concept": {"concordance": 0.6363636363636364, "mean_oriented_auc": 0.5714457777830811},
    "PG-CBM:model_activation": {"concordance": 0.5909090909090909, "mean_oriented_auc": 0.5867768344136711},
    "PG-CBM:true_concept": {"concordance": 0.6363636363636364, "mean_oriented_auc": 0.5714457777830811},
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_concepts(path: Path, concepts=CONCEPTS) -> tuple[pd.DataFrame, dict[int, np.ndarray],
                                                          dict[int, np.ndarray]]:
    """Load a LOCO *oof_concepts.csv -> (meta, {seed: z_hat}, {seed: z_true})."""
    df = pd.read_csv(path)
    seeds = sorted(int(s) for s in df["seed"].unique())
    meta = None
    z_hat: dict[int, np.ndarray] = {}
    z_true: dict[int, np.ndarray] = {}
    for s in seeds:
        d = df[df["seed"] == s].sort_values(["plate", "well"], kind="stable").reset_index(drop=True)
        z_hat[s] = d[[f"z_hat_{c}" for c in concepts]].to_numpy(dtype=float)
        z_true[s] = d[[f"z_true_{c}" for c in concepts]].to_numpy(dtype=float)
        m = d[["plate", "well", "compound", "moa", "fold", "y_true_idx"]].copy()
        if meta is None:
            meta = m
        else:
            if not (m["plate"].tolist() == meta["plate"].tolist()
                    and m["well"].tolist() == meta["well"].tolist()):
                raise AssertionError(f"{path}: row order differs across seeds")
    assert meta is not None
    return meta, z_hat, z_true


def seed_average(z_by_seed: dict[int, np.ndarray]) -> np.ndarray:
    return np.mean(np.stack([z_by_seed[s] for s in sorted(z_by_seed)], axis=0), axis=0)


def class_table(link_df: pd.DataFrame) -> pd.DataFrame:
    """Per-MoA mean oriented AUROC + n links (one row per class with >=1 link)."""
    g = (link_df.groupby("moa", as_index=False)
         .agg(n_links=("concept", "size"),
              mean_oriented_auc=("auc_oriented_other", "mean"),
              concordance=("auc_oriented_other", lambda s: float((s > 0.5).mean()))))
    return g.sort_values("moa").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(vcbm_dir: Path, pgcbm_dir: Path, out_dir: Path, n_boot: int = N_BOOT_CLASS,
        boot_seed: int = BOOT_SEED, link_boot: int = LINK_BOOT, link_perm: int = LINK_PERM,
        perf_boot: int = 10000) -> dict:
    vdir, pdir = Path(vcbm_dir), Path(pgcbm_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    links = load_links()
    dir_links = links[links["type"] == "directional"].reset_index(drop=True)
    n_links = int(len(dir_links))
    n_classes = int(dir_links["moa"].nunique())

    meta_v, z_v, zt_v = load_concepts(vdir / "vCBM_oof_concepts.csv")
    meta_p, z_p, zt_p = load_concepts(pdir / "PG-CBM_oof_concepts.csv")
    if not (meta_v["plate"].tolist() == meta_p["plate"].tolist()
            and meta_v["well"].tolist() == meta_p["well"].tolist()):
        raise AssertionError("vCBM and PG-CBM LOCO OOF rows differ")
    for col in ("compound", "moa", "fold", "y_true_idx"):
        if not (meta_v[col].astype(str).tolist() == meta_p[col].astype(str).tolist()):
            raise AssertionError(f"vCBM and PG-CBM LOCO OOF '{col}' differs")
    seeds = sorted(z_p)
    if sorted(z_v) != seeds:
        raise AssertionError("seed sets differ between models")
    if len(seeds) != 5:
        raise AssertionError(f"expected 5 seeds, got {seeds}")
    if int(meta_v["fold"].nunique()) != 38:
        raise AssertionError(f"expected 38 LOCO folds, got {meta_v['fold'].nunique()}")
    n_wells = int(len(meta_v))
    cdf = meta_v[["plate", "well", "compound", "moa", "fold", "y_true_idx"]].copy()

    # ---- link concordance per model x variant
    link_rows: list[pd.DataFrame] = []
    link_summaries: dict[str, dict] = {}
    z_variants = {
        "model_activation_seed0": {"vCBM": z_v[0], "PG-CBM": z_p[0]},
        "model_activation_seedavg": {"vCBM": seed_average(z_v), "PG-CBM": seed_average(z_p)},
        "true_concept_seed0": {"vCBM": zt_v[0], "PG-CBM": zt_p[0]},
    }
    for variant, mats in z_variants.items():
        for model in ("vCBM", "PG-CBM"):
            ldf, summ = link_metrics(mats[model], cdf, links, n_boot=link_boot, n_perm=link_perm,
                                     seed=boot_seed)
            ldf = ldf.copy()
            ldf["model"] = model
            ldf["variant"] = variant
            link_rows.append(ldf)
            ct = class_table(ldf)
            link_summaries[f"{model}:{variant}"] = {
                "n_links": int(summ["n_links"]),
                "concordance_oriented_auc_gt_0.5": summ["concordance_oriented_auc_gt_0.5"],
                "mean_oriented_auc": summ["mean_oriented_auc"],
                "class_macro_mean_oriented_auc": float(ct["mean_oriented_auc"].mean()),
                "class_macro_concordance": float(ct["concordance"].mean()),
                "n_classes": int(len(ct)),
                "bootstrap_mean_oriented": summ["bootstrap_mean_oriented"],
                "permutation_null_mean_oriented": summ["permutation_null_mean_oriented"],
            }
    link_df = pd.concat(link_rows, ignore_index=True)
    link_df.to_csv(out_dir / "loco_h3_links.csv", index=False)

    # class-level table + primary contrast (seed-0 model activation)
    ct_rows = []
    for variant in ("model_activation_seed0", "model_activation_seedavg", "true_concept_seed0"):
        for model in ("vCBM", "PG-CBM"):
            sub = link_df[(link_df["model"] == model) & (link_df["variant"] == variant)]
            ct = class_table(sub)
            ct["model"] = model
            ct["variant"] = variant
            ct_rows.append(ct)
    class_df = pd.concat(ct_rows, ignore_index=True)
    class_df.to_csv(out_dir / "loco_class_table.csv", index=False)

    def _class_series(variant: str, model: str) -> pd.Series:
        sub = class_df[(class_df["variant"] == variant) & (class_df["model"] == model)]
        return sub.set_index("moa")["mean_oriented_auc"]

    primary = paired_contrast(_class_series("model_activation_seed0", "PG-CBM"),
                              _class_series("model_activation_seed0", "vCBM"),
                              n_boot=n_boot, seed=boot_seed, margin=NI_MARGIN)
    secondary_seedavg = paired_contrast(_class_series("model_activation_seedavg", "PG-CBM"),
                                        _class_series("model_activation_seedavg", "vCBM"),
                                        n_boot=n_boot, seed=boot_seed, margin=NI_MARGIN)
    true_contrast = paired_contrast(_class_series("true_concept_seed0", "PG-CBM"),
                                    _class_series("true_concept_seed0", "vCBM"),
                                    n_boot=n_boot, seed=boot_seed, margin=NI_MARGIN)

    # ---- pooled accuracy (secondary)
    perf: dict[str, dict] = {}
    probs = {}
    for model in ("vCBM", "PG-CBM"):
        dfp = pd.read_csv((vdir if model == "vCBM" else pdir) / f"{model}_oof_probs.csv")
        dfp["moa"] = dfp["moa"].astype(str)
        probs[model] = dfp
        perf[model] = _model_performance(dfp)
    perf_paired = _paired_bootstrap_primary(probs["PG-CBM"], probs["vCBM"],
                                             n_boot=perf_boot, seed=boot_seed)

    summary = {
        "audit": "row 9 — PG-CBM leave-one-compound-out (LOCO) audit",
        "protocol": "experiments/protocol.md §12 protocol v2.1 (2026-12-26)",
        "generated": datetime.now(timezone.utc).isoformat(),
        "config": {
            "n_folds": int(meta_v["fold"].nunique()),
            "n_wells": n_wells,
            "n_compounds": int(meta_v["compound"].nunique()),
            "seeds": seeds,
            "n_directional_links": n_links,
            "n_classes_with_links": n_classes,
            "primary_variant": "model_activation_seed0 (frozen H3 convention)",
            "link_bootstrap": link_boot, "link_permutations": link_perm,
            "class_bootstrap": n_boot, "boot_seed": boot_seed,
            "non_inferiority_margin": NI_MARGIN,
            "vcbm_dir": str(vdir), "pgcbm_dir": str(pdir),
        },
        "link_summaries": link_summaries,
        "primary_contrast_seed0": primary,
        "secondary_contrast_seedavg": secondary_seedavg,
        "true_concept_contrast": true_contrast,
        "performance": perf,
        "paired_performance_pgcbm_minus_vcbm": perf_paired,
        "frozen_primary_h3_reference": FROZEN_PRIMARY_REFERENCE,
    }
    save_json(summary, out_dir / "loco_pgcbm_audit_summary.json")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vcbm-dir", default=str(DEFAULT_OUT / "runs_vcbm"))
    ap.add_argument("--pgcbm-dir", default=str(DEFAULT_OUT / "runs_pgcbm"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=N_BOOT_CLASS)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--link-boot", type=int, default=LINK_BOOT)
    ap.add_argument("--link-perm", type=int, default=LINK_PERM)
    ap.add_argument("--perf-boot", type=int, default=10000)
    args = ap.parse_args(argv)
    run(Path(args.vcbm_dir), Path(args.pgcbm_dir), Path(args.out_dir),
        n_boot=args.n_boot, boot_seed=args.boot_seed,
        link_boot=args.link_boot, link_perm=args.link_perm, perf_boot=args.perf_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
