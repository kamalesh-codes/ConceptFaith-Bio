"""Pre-registered section-8 profile ablations, selectable and resumable.

Variants are isolated runs under ``<output_root>/ablations/<variant>/`` and use
the same per-(fold, seed) part cache as the main experiments, so rerunning a
selected variant/session skips completed runs and merges all completed parts.

Variants
--------
``baseline``             unmodified model / preprocessing / concept bank
``reduced8``             kill-criterion 8-concept bank
``loco_concept_<name>``  leave-one-concept-out (14 variants)
``class_weight_off``     unweighted cross-entropy
``winsor_none``          no winsorization / clipping
``clip_5sd``             z-score clipped at +/-5 SD
``no_dmso``              DMSO wells removed (12-class training/eval)
``no_density_contact``   drop cell_density and cell_cell_contact concepts
``head_mlp``             MLP concept-only head instead of linear (CO-TRUE)
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from omegaconf import OmegaConf

from ..config import as_dict, resolve_paths
from ..constants import CONCEPTS, DMSO
from ..data.profiles import load_profile_table
from ..data.splits import Fold, build_folds
from ..eval.metrics import evaluate_oof, summary_rows
from ..training.checkpoint import atomic_write_json
from ..training.profile_runner import ProfileRunner


@dataclass
class Variant:
    name: str
    description: str
    overrides: dict[str, Any]
    models: list[str] | None = None


def available_variants() -> list[Variant]:
    variants = [
        Variant("baseline", "reference settings", {}),
        Variant("reduced8", "8-concept kill-criterion bank", {"data.concept_subset": "reduced8"}),
        Variant("class_weight_off", "unweighted loss", {"train.class_weight": False}),
        Variant("winsor_none", "no winsorization", {"preprocess.winsor": None}),
        Variant("clip_5sd", "winsorization then clip z at +/-5 SD", {"preprocess.clip_sd": 5.0}),
        Variant("no_dmso", "exclude DMSO wells/class", {"data.include_dmso": False}),
        Variant(
            "no_density_contact",
            "drop density and contact concepts",
            {"data.drop_concepts": ["cell_density", "cell_cell_contact"]},
        ),
        Variant("head_mlp", "CO-TRUE with MLP concept-only head", {"model.concept_head": "mlp"}, models=["CO-TRUE"]),
    ]
    for c in CONCEPTS:
        variants.append(
            Variant(f"loco_concept_{c}", f"leave out concept {c}", {"data.drop_concepts": [c]})
        )
    return variants


def select_variants(spec: str | Iterable[str] | None) -> list[Variant]:
    all_v = available_variants()
    if spec is None or spec in ("all", ""):
        return all_v
    if isinstance(spec, str):
        names = [x.strip() for x in spec.split(",") if x.strip()]
    else:
        names = list(spec)
    by_name = {v.name: v for v in all_v}
    out: list[Variant] = []
    for token in names:
        if token in by_name:
            out.append(by_name[token])
        else:
            matches = [v for v in all_v if v.name.startswith(token)]
            if not matches:
                raise ValueError(f"unknown ablation variant {token!r}; available: {sorted(by_name)}")
            out.extend(matches)
    seen = set()
    unique = []
    for v in out:
        if v.name not in seen:
            seen.add(v.name)
            unique.append(v)
    return unique


def apply_variant(cfg: Any, variant: Variant) -> dict:
    raw = copy.deepcopy(as_dict(cfg))
    if not variant.overrides:
        return raw
    cfg_o = OmegaConf.create(raw)
    for key, val in variant.overrides.items():
        if key == "train.class_weight":
            cfg_o["train"]["class_weight"] = bool(val)
        elif key == "preprocess.winsor":
            cfg_o["preprocess"]["winsor"] = val
        elif key == "preprocess.clip_sd":
            cfg_o["preprocess"]["clip_sd"] = None if val is None else float(val)
        elif key.startswith("data.drop_concepts"):
            cfg_o["data"]["drop_concepts"] = list(val)
        elif key.startswith("data."):
            cfg_o["data"][key.split(".", 1)[1]] = val
        elif key.startswith("model."):
            cfg_o["model"][key.split(".", 1)[1]] = val
        else:
            OmegaConf.update(cfg_o, key, val, force_add=True)
    return OmegaConf.to_container(cfg_o, resolve=True)


def run_ablations(
    cfg: Any,
    paths,
    wb=None,
    variants: list[Variant] | None = None,
    models_by_variant: dict[str, list[str]] | None = None,
    folds_filter: list[int] | None = None,
    seeds_filter: list[int] | None = None,
    dist_info=None,
    dry_run: bool = False,
) -> dict:
    raw = as_dict(cfg)
    acfg = dict(raw.get("ablations") or {})
    variants = variants if variants is not None else select_variants(acfg.get("variants", "all"))
    default_models = list(acfg.get("models") or ["CO-TRUE"])
    status: dict = {"variants": {}, "summary_csv": None}
    summary_path = Path(paths.output_root) / "ablations" / "ablation_summary.csv"
    rows_accum: list[dict] = []

    for variant in variants:
        vcfg = apply_variant(cfg, variant)
        vcfg.setdefault("paths", {})["run_name"] = f"ablations/{variant.name}"
        vpaths = resolve_paths(vcfg)
        table = load_profile_table(vpaths, vcfg["data"])
        all_folds = build_folds(table.df, vcfg["split"], table.is_dmso)
        folds = all_folds if folds_filter is None else [f for f in all_folds if f.fold_id in set(folds_filter)]
        if models_by_variant and variant.name in models_by_variant:
            requested_models = list(models_by_variant[variant.name])
        else:
            requested_models = list(default_models)
        allowed = [m for m in requested_models if not variant.models or m in variant.models]
        if dry_run:
            status["variants"][variant.name] = {
                "run_dir": str(vpaths.run_dir), "models": allowed, "folds": [f.fold_id for f in folds]
            }
            continue
        runner = ProfileRunner(OmegaConf.create(vcfg), vpaths, table, dist_info, wb)
        variant_status = {"run_dir": str(vpaths.run_dir), "models": {}}
        for model_name in allowed:
            from ..cli.common import model_cfg_for

            mcfg = model_cfg_for(OmegaConf.create(vcfg), model_name)
            expected_seeds = runner.seeds_for(model_name, mcfg)
            seeds = expected_seeds if seeds_filter is None else [s for s in expected_seeds if s in set(seeds_filter)]
            if not seeds:
                variant_status["models"][model_name] = {"skipped": f"no matching seeds in {expected_seeds}"}
                continue
            runner.run_model(
                model_name, folds, mcfg, seeds=seeds,
                expected_folds=all_folds, expected_seeds=expected_seeds,
            )
            oof_path = vpaths.run_dir / f"{model_name}_oof_probs.csv"
            ev: dict = {"oof_probs_csv": str(oof_path)}
            if oof_path.exists():
                df = pd.read_csv(oof_path)
                if (df["seed"] == 0).any():
                    res = evaluate_oof(df, model_name, mode=str(vcfg["split"].get("name", "primary")), n_boot=1000)
                    srows = summary_rows([res])
                    for _, r in srows.iterrows():
                        row = r.to_dict()
                        row["variant"] = variant.name
                        row["description"] = variant.description
                        rows_accum.append(row)
                    atomic_write_json(res, vpaths.run_dir / "model_metrics.json")
                    srows.to_csv(vpaths.run_dir / "model_summary.csv", index=False)
                    ev["macro_f1_12_seed0_treated"] = res["pooled_seed0_treated"]["macro_f1_12"]
                if wb is not None and getattr(wb, "enabled", False):
                    wb.summary({f"ablation/{variant.name}/{model_name}/macro_f1_12": ev.get("macro_f1_12_seed0_treated", float("nan"))})
            variant_status["models"][model_name] = ev
        status["variants"][variant.name] = variant_status

    if not dry_run and rows_accum and summary_path.parent.exists():
        new_df = pd.DataFrame(rows_accum)
        if summary_path.exists():
            old = pd.read_csv(summary_path)
            key = ["variant", "model", "mode"]
            old = old[~old.set_index(key).index.isin(new_df.set_index(key).index)] if all(k in old.columns for k in key) else old
            out = pd.concat([old, new_df], ignore_index=True) if len(old) else new_df
        else:
            out = new_df
        out = out.sort_values(["variant", "model"], kind="mergesort").reset_index(drop=True)
        out.to_csv(summary_path, index=False)
        status["summary_csv"] = str(summary_path)
        print(f"[ablations] summary -> {summary_path}")
    elif not dry_run and rows_accum:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows_accum).to_csv(summary_path, index=False)
        status["summary_csv"] = str(summary_path)
    return status
