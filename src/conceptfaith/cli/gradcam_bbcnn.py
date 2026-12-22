"""Generate qualitative Grad-CAM panels for BB-CNN test wells.

Grad-CAM is used for qualitative figures only (protocol section 3); it is not a
concept explanation and supports no concept-level faithfulness claim.

For each selected (fold, seed) checkpoint, deterministic wells from the outer
test split are chosen (up to ``--n-per-class`` per true class), the first field
of each well is passed through the frozen model, and a 5-panel figure
(DAPI, Tubulin, Actin, Grad-CAM, overlay) is saved under ``--out-dir`` together
with ``gradcam_index.csv``.

Example:
    python -m conceptfaith.cli.gradcam_bbcnn --config-name experiment/gradcam_bbcnn \
        --fold 0 --seed 0 --n-per-class 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..audit.robustness import load_cnn_for_eval
from ..config import as_dict
from ..constants import DMSO
from ..data.image_cache import NormalizationStats, open_cache_resolved
from ..data.splits import build_folds
from ..dist import resolve_device
from ..explain.gradcam import gradcam_for_batch
from .common import (
    add_common_args,
    compose_config,
    finish_clean,
    init_distributed_cli,
    non_main_exit,
    parse_args,
    parse_id_list,
    print_config,
    resolve_run_paths,
    start_wandb,
)

PANELS = ["DAPI", "Tubulin", "Actin", "Grad-CAM", "Overlay"]
INDEX_COLUMNS = [
    "model", "fold", "seed", "plate", "well", "compound", "concentration", "moa",
    "y_true_idx", "y_true_label", "pred_idx", "pred_label", "p_pred",
    "cache_index", "field_id", "site", "image_path",
]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap, "experiment/gradcam_bbcnn")
    ap.add_argument("--fold", default=None, help="fold ids (default: all with checkpoints)")
    ap.add_argument("--seed", default=None, help="seed ids (default: all with checkpoints)")
    ap.add_argument("--run-name", default=None, help="override paths.run_name")
    ap.add_argument("--out-dir", default=None, help="output directory (default: <run_dir>/gradcam)")
    ap.add_argument("--n-per-class", type=int, default=2, help="test wells per true class per fold/seed")
    ap.add_argument("--force", action="store_true", help="regenerate existing panel files")
    return ap


def _normalize_image(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def _save_panel(path: Path, raw: np.ndarray, cam: np.ndarray, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for c in range(3):
        axes[c].imshow(_normalize_image(raw[c]), cmap="gray")
        axes[c].set_title(PANELS[c], fontsize=9)
        axes[c].axis("off")
    axes[3].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
    axes[3].set_title("Grad-CAM", fontsize=9)
    axes[3].axis("off")
    gray = _normalize_image(raw[0] + raw[1] + raw[2])
    axes[4].imshow(gray, cmap="gray")
    axes[4].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[4].set_title("Overlay", fontsize=9)
    axes[4].axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = parse_args(ap, argv)
    cfg = compose_config(args.config_name, args.overrides)
    if args.cfg:
        print_config(cfg)
        return 0
    raw = as_dict(cfg)
    info = init_distributed_cli(cfg)
    if non_main_exit(info):
        return 0
    paths = resolve_run_paths(cfg, run_name=args.run_name)
    wb = start_wandb(cfg, paths, info, job_type="gradcam_bbcnn")
    try:
        data_cfg = dict(raw.get("data") or {})
        split_cfg = dict(raw.get("split") or {})
        cache, cache_info = open_cache_resolved(data_cfg, paths, require_complete=True)
        print(f"[gradcam] image cache: {cache_info['source']} -> {cache_info['cache_dir']}")
        man = cache.manifest.copy()
        man["well_key"] = man["plate"].astype(str) + "|" + man["well"].astype(str)
        man["is_dmso"] = man["is_dmso"].astype(bool)
        wells = (
            man.drop_duplicates("well_key")
            .sort_values(["plate", "well"], kind="mergesort")
            .reset_index(drop=True)
        )
        classes = list(raw.get("classes") or [])
        if not classes:
            labels_present = set(man["label"].astype(str).unique())
            from ..constants import CLASSES13

            classes = [c for c in CLASSES13 if c in labels_present]
        if DMSO in classes:
            classes = [c for c in classes if c != DMSO] + [DMSO]
        cidx = {c: i for i, c in enumerate(classes)}
        wells["y_idx"] = [cidx[l] for l in wells["label"].astype(str)]

        folds = build_folds(wells, split_cfg, wells["is_dmso"].to_numpy())
        all_seeds = [int(s) for s in (raw.get("seeds") or [0])]
        sel_folds = set(parse_id_list(args.fold) or [f.fold_id for f in folds])
        sel_seeds = set(parse_id_list(args.seed) or all_seeds)
        folds = [f for f in folds if f.fold_id in sel_folds]
        seeds = [s for s in all_seeds if s in sel_seeds]

        out_dir = Path(args.out_dir).resolve() if args.out_dir else (paths.run_dir / "gradcam")
        panel_dir = out_dir / "panels"
        panel_dir.mkdir(parents=True, exist_ok=True)
        index_path = out_dir / "gradcam_index.csv"
        existing_rows: list[dict] = []
        if index_path.exists():
            existing_rows = pd.read_csv(index_path).to_dict("records")
        existing_keys = {
            (str(r.get("fold")), str(r.get("seed")), str(r.get("plate")), str(r.get("well")), str(r.get("site")))
            for r in existing_rows
        }

        device = resolve_device(str((raw.get("train") or {}).get("device", "auto")))
        ckpt_dir = paths.run_dir / "checkpoints" / "BB-CNN"
        rows: list[dict] = []
        missing_ckpts: list[str] = []
        generated = 0

        for seed in seeds:
            for fold in folds:
                ck = ckpt_dir / f"fold{fold.fold_id}_seed{seed}.pt"
                if not ck.exists():
                    missing_ckpts.append(str(ck))
                    continue
                model, payload = load_cnn_for_eval(str(ck), device)
                ck_classes = list(payload["classes"])
                stats = NormalizationStats.from_dict(payload["stats"])
                te = wells.loc[fold.test_mask].copy()
                if ck_classes != classes:
                    ck_idx = {c: i for i, c in enumerate(ck_classes)}
                    te["y_idx"] = [ck_idx[l] for l in te["label"].astype(str)]

                # Deterministic selection: up to n_per_class wells per true class.
                selected_indices: list[int] = []
                for c in ck_classes:
                    sub = te[te["label"].astype(str) == c].sort_values(["plate", "well"], kind="mergesort")
                    selected_indices.extend(sub.index.tolist()[: max(0, int(args.n_per_class))])
                if not selected_indices:
                    continue
                sel = wells.loc[selected_indices].copy()
                # Ensure one site per well (lowest site), then build field batch.
                fields_rows = []
                for _, wrow in sel.iterrows():
                    sub = man[man["well_key"] == wrow["well_key"]].sort_values(
                        ["site", "cache_index"], kind="mergesort"
                    )
                    if len(sub):
                        fields_rows.append(sub.iloc[0])
                if not fields_rows:
                    continue
                fdf = pd.DataFrame(fields_rows).reset_index(drop=True)
                idx = fdf["cache_index"].to_numpy(dtype=np.int64)
                mm = np.load(str(cache.cache_path), mmap_mode="r")
                raw_batch = np.asarray(mm[idx], dtype=np.float32) / 65535.0
                mean = np.asarray(stats.mean, dtype=np.float32)
                std = np.asarray(stats.std, dtype=np.float32)
                x_np = (raw_batch - mean[None, :, None, None]) / std[None, :, None, None]
                xt = torch.from_numpy(x_np).to(device)
                model.eval()
                with torch.no_grad():
                    logits = model(xt).float().cpu().numpy()
                z = logits - logits.max(axis=1, keepdims=True)
                probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
                targets = torch.from_numpy(np.argmax(probs, axis=1).astype(np.int64)).to(device)
                cams, _ = gradcam_for_batch(model, xt, targets)
                cams = cams.numpy()
                preds = np.argmax(probs, axis=1)
                for i in range(len(idx)):
                    r = fdf.iloc[i]
                    key = (str(fold.fold_id), str(seed), str(r["plate"]), str(r["well"]), str(r["site"]))
                    if key in existing_keys and not args.force:
                        continue
                    y_idx = cidx.get(str(r["label"]), int(ck_classes.index(str(r["label"]))))
                    pred_idx = int(preds[i])
                    title = (
                        f"fold {fold.fold_id} seed {seed} | {r['plate']} {r['well']} | "
                        f"true: {r['label']} | pred: {ck_classes[pred_idx]} (p={probs[i, pred_idx]:.2f})"
                    )
                    panel_path = panel_dir / (
                        f"BB-CNN_fold{fold.fold_id}_seed{seed}_{r['plate']}_{r['well']}_s{int(r['site'])}.png"
                    )
                    _save_panel(panel_path, raw_batch[i], cams[i], title)
                    rows.append(
                        {
                            "model": "BB-CNN",
                            "fold": int(fold.fold_id),
                            "seed": int(seed),
                            "plate": r["plate"],
                            "well": r["well"],
                            "compound": r.get("compound"),
                            "concentration": r.get("concentration"),
                            "moa": r.get("moa"),
                            "y_true_idx": int(y_idx),
                            "y_true_label": str(r["label"]),
                            "pred_idx": pred_idx,
                            "pred_label": ck_classes[pred_idx],
                            "p_pred": float(probs[i, pred_idx]),
                            "cache_index": int(r["cache_index"]),
                            "field_id": r.get("field_id"),
                            "site": int(r["site"]),
                            "image_path": str(panel_path),
                        }
                    )
                    generated += 1
                    existing_keys.add(key)

        all_rows = existing_rows + rows
        out_df = pd.DataFrame(all_rows)
        for col in INDEX_COLUMNS:
            if col not in out_df.columns:
                out_df[col] = None
        out_df = out_df[INDEX_COLUMNS]
        out_df.to_csv(index_path, index=False)
        print(
            f"[gradcam] generated {generated} panels ({len(out_df)} rows in index) -> {index_path}"
            + (f"; missing checkpoints: {len(missing_ckpts)}" if missing_ckpts else "")
        )
        if wb.enabled:
            wb.summary({"gradcam/n_panels_generated": generated, "gradcam/n_index_rows": int(len(out_df))})
            wb.log_artifact(str(index_path), "bbcnn-gradcam-index", "dataset")
            if panel_dir.exists() and generated:
                wb.log_artifact(str(panel_dir), "bbcnn-gradcam-panels", "dataset")
        return 0
    finally:
        finish_clean(wb, info)


if __name__ == "__main__":
    sys.exit(main())
