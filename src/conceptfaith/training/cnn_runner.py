"""Orchestration for BB-CNN training (fold/seed selection, resume, OOF assembly)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import Paths, as_dict
from ..constants import CLASSES13, DMSO, class_index
from ..data.image_cache import (
    CacheInfo,
    NormalizationStats,
    compute_channel_stats,
    open_cache_resolved,
    open_memmap,
)
from ..data.splits import Fold, build_folds, inner_seed, make_inner_compound_folds
from ..dist import DistInfo, resolve_device
from ..eval.oof import make_prob_row, write_oof_probs
from ..models.cnn import build_bbcnn
from ..training.checkpoint import PartStore, atomic_write_json
from ..training.cnn_loop import (
    CNNConfig,
    _softmax,
    aggregate_well_logits_np,
    evaluate_sharded,
    save_final_cnn_checkpoint,
    train_cnn_fold_seed,
)
from ..training.lr import class_weights


class CNNRunner:
    def __init__(self, cfg: Any, paths: Paths, dist_info: DistInfo | None = None, wandb_logger=None,
                 require_complete: bool = True):
        self.cfg = as_dict(cfg)
        self.paths = paths
        self.info = dist_info or DistInfo()
        self.wb = wandb_logger
        self.device = resolve_device(self.cfg["train"].get("device", "auto"), self.info.local_rank)
        self.train_cfg = self.cfg["train"]
        self.data_cfg = self.cfg["data"]
        self.split_cfg = self.cfg["split"]
        self.model_cfg = self.cfg["model"]
        self.run_dir = paths.run_dir

        self.cache: CacheInfo
        self.cache, self.cache_info = open_cache_resolved(
            self.data_cfg, paths, require_complete=require_complete
        )
        if self.info.is_main:
            print(f"[BB-CNN] image cache: {self.cache_info['source']} -> {self.cache_info['cache_dir']}")

        self.cache_dir = self.cache.cache_path.parent
        self.man = self.cache.manifest.copy()
        self.man["well_key"] = self.man["plate"].astype(str) + "|" + self.man["well"].astype(str)
        self.man["is_dmso"] = self.man["is_dmso"].astype(bool)

        labels_present = set(self.man["label"].astype(str).unique())
        classes = list(self.cfg.get("classes") or [c for c in CLASSES13 if c in labels_present])
        if DMSO in classes:
            classes = [c for c in classes if c != DMSO] + [DMSO]
        self.classes = classes
        self.cidx = class_index(self.classes)
        self.dmso_index = self.cidx.get(DMSO)
        self.is_dmso = self.man["is_dmso"].to_numpy()

        wells = (
            self.man.drop_duplicates("well_key")
            .sort_values(["plate", "well"], kind="mergesort")
            .reset_index(drop=True)
        )
        wells["y_idx"] = [self.cidx[l] for l in wells["label"]]
        self.wells = wells
        self.well_index = {k: i for i, k in enumerate(wells["well_key"].tolist())}

    # ------------------------------------------------------------------ setup
    def build_folds(self) -> list[Fold]:
        return build_folds(self.wells, self.split_cfg, self.wells["is_dmso"].to_numpy())

    def _field_arrays(self, well_keys: set[str]) -> tuple[np.ndarray, np.ndarray]:
        mask = self.man["well_key"].isin(well_keys).to_numpy()
        sub = self.man.loc[mask]
        idx = sub["cache_index"].to_numpy(dtype=np.int64)
        labels = np.array([self.cidx[l] for l in sub["label"]], dtype=np.int64)
        return idx, labels

    def _stats_path(self, fold_id: int) -> Path:
        return self.run_dir / "norm_stats" / f"fold{fold_id}.json"

    def _fold_stats(self, fold: Fold) -> NormalizationStats:
        path = self._stats_path(fold.fold_id)
        if path.exists():
            return NormalizationStats.from_dict(json.loads(path.read_text()))
        if not self.info.is_main:
            # wait for rank 0 to compute and write
            if self.info.is_distributed:
                torch.distributed.barrier()
            return NormalizationStats.from_dict(json.loads(path.read_text()))
        train_keys = set(self.wells.loc[fold.train_mask, "well_key"])
        fields, _ = self._field_arrays(train_keys)
        mm = open_memmap(self.cache.cache_path)
        stats = compute_channel_stats(mm, fields, sample_fields=200, seed=20261221)
        atomic_write_json(stats.to_dict(), path)
        if self.info.is_distributed:
            torch.distributed.barrier()
        return stats

    # ---------------------------------------------------------------- training
    def run(
        self,
        folds: list[Fold] | None = None,
        seeds: list[int] | None = None,
        expected_folds: list[Fold] | None = None,
        expected_seeds: list[int] | None = None,
    ) -> pd.DataFrame:
        all_folds = self.build_folds()
        expected_folds = expected_folds if expected_folds is not None else all_folds
        all_seeds = [int(s) for s in (self.cfg.get("seeds") or [0])]
        expected_seeds = [int(s) for s in (expected_seeds if expected_seeds is not None else all_seeds)]
        run_folds = folds if folds is not None else all_folds
        run_seeds = [int(s) for s in (seeds if seeds is not None else all_seeds)]

        store = PartStore(self.run_dir / "parts" / "BB-CNN", force=bool(self.train_cfg.get("force", False)))
        resume = bool(self.train_cfg.get("resume", True))
        for fold in run_folds:
            stats = self._fold_stats(fold)
            for seed in run_seeds:
                key = f"fold{fold.fold_id}_seed{seed}"
                if resume and store.exists(key):
                    arrays, meta = store.load(key)
                    if self.info.is_main:
                        print(f"[BB-CNN] resume {key}: cached", flush=True)
                else:
                    arrays, meta = self._run_fold_seed(fold, seed, stats, key)
                    if self.info.is_main:
                        store.save(key, arrays, meta)
                    if self.info.is_main:
                        print(f"[BB-CNN] finished {key}", flush=True)
                if self.info.is_main:
                    self._write_part_files(meta, arrays)
                if self.info.is_distributed:
                    torch.distributed.barrier()

        rows: list[dict] = []
        if self.info.is_main:
            parts = []
            for key in store.keys():
                arrays, meta = store.load(key)
                parts.append((key, arrays, meta))
            rows = self._assemble(parts, expected_folds, expected_seeds)
            self._merge_meta(parts)
        if self.info.is_distributed:
            torch.distributed.barrier()
        return pd.DataFrame(rows)

    def _cnn_config(self, train_labels: np.ndarray) -> CNNConfig:
        cw = None
        if bool(self.train_cfg.get("class_weight", True)):
            cw = class_weights(train_labels, len(self.classes))
        return CNNConfig(
            max_epochs=int(self.train_cfg.get("max_epochs", 30)),
            patience=int(self.train_cfg.get("patience", 6)),
            batch_size=int(self.train_cfg.get("batch_size", 64)),
            lr=float(self.train_cfg.get("lr", 5e-4)),
            weight_decay=float(self.train_cfg.get("weight_decay", 1e-4)),
            num_workers=int(self.train_cfg.get("num_workers", 4)),
            amp=bool(self.train_cfg.get("amp", True)),
            augment=bool(self.train_cfg.get("augment", True)),
            grad_clip=self.train_cfg.get("grad_clip", 5.0),
            class_weight=cw,
            dmso_index=self.dmso_index,
            eval_labels=list(range(len(self.classes) - 1)) if self.dmso_index is not None else list(range(len(self.classes))),
            deterministic=bool(self.cfg.get("deterministic", True)),
            size=int(self.data_cfg.get("image_size", 224)),
        )

    def _run_fold_seed(self, fold: Fold, seed: int, stats: NormalizationStats, key: str):
        wells = self.wells
        tr_mask = np.asarray(fold.train_mask, dtype=bool)
        te_mask = np.asarray(fold.test_mask, dtype=bool)
        train_keys = set(wells.loc[tr_mask, "well_key"])
        test_keys_list = wells.loc[te_mask, "well_key"].tolist()

        # Inner compound-disjoint split of outer train (DMSO stays in inner train).
        inner = make_inner_compound_folds(
            wells, tr_mask, n_folds=int(self.split_cfg.get("inner_folds", 3)), seed=inner_seed(fold.fold_id)
        )
        val_mask = inner == 0
        if val_mask.sum() == 0:
            treated_idx = np.where(~wells["is_dmso"].to_numpy())[0]
            val_mask = np.zeros(len(wells), dtype=bool)
            val_mask[treated_idx[::5]] = True
        val_keys = set(wells.loc[val_mask, "well_key"])
        p1_train_keys = train_keys - val_keys

        p1_fields, p1_labels = self._field_arrays(p1_train_keys)
        p2_fields, p2_labels = self._field_arrays(train_keys)

        val_keys_sorted = sorted(val_keys)
        val_order = {k: i for i, k in enumerate(val_keys_sorted)}
        sub_val = self.man[self.man["well_key"].isin(val_keys)].copy()
        sub_val["_ord"] = sub_val["well_key"].map(val_order)
        sub_val = sub_val.sort_values(["_ord", "site", "cache_index"], kind="mergesort")
        val_fields = sub_val["cache_index"].to_numpy(dtype=np.int64)
        val_field_well = sub_val["_ord"].to_numpy(dtype=np.int64)
        val_labels = np.array([self.cidx[l] for l in sub_val["label"]], dtype=np.int64)
        well_label = wells.set_index("well_key")["y_idx"]
        val_well_labels = np.array([int(well_label.loc[k]) for k in val_keys_sorted], dtype=np.int64)

        train_well_labels = np.array([self.cidx[l] for l in wells.loc[tr_mask, "label"]], dtype=np.int64)
        cfg = self._cnn_config(train_well_labels)

        pretrained = bool(self.train_cfg.get("pretrained", True))
        dropout = float(self.model_cfg.get("dropout", 0.0))

        def make_model():
            return build_bbcnn(len(self.classes), pretrained=pretrained, dropout=dropout)

        ckpt_path = self.run_dir / "checkpoints" / "BB-CNN" / f"{key}_last.pt"

        def log_fn(epoch: int, metrics: dict) -> None:
            if self.wb is not None and getattr(self.wb, "enabled", False):
                payload = {f"BB-CNN/fold{fold.fold_id}/seed{seed}/{k}": v for k, v in metrics.items()}
                self.wb.log(payload)

        model, train_info = train_cnn_fold_seed(
            make_model, self.cache.cache_path,
            p1_fields, p1_labels, p2_fields, p2_labels,
            val_fields, val_field_well, val_well_labels,
            stats, cfg, seed, self.device, self.info, ckpt_path, log_fn,
        )

        # Test-field evaluation (sharded across ranks), then well-logit averaging.
        test_keys = set(test_keys_list)
        test_keys_sorted = sorted(test_keys)
        test_order = {k: i for i, k in enumerate(test_keys_sorted)}
        sub_test = self.man[self.man["well_key"].isin(test_keys)].copy()
        sub_test["_ord"] = sub_test["well_key"].map(test_order)
        sub_test = sub_test.sort_values(["_ord", "site", "cache_index"], kind="mergesort")
        test_fields = sub_test["cache_index"].to_numpy(dtype=np.int64)
        test_field_well = sub_test["_ord"].to_numpy(dtype=np.int64)
        logits = evaluate_sharded(
            model, self.cache.cache_path, test_fields, stats, self.device, self.info,
            cfg.batch_size, cfg.num_workers, cfg.size,
        )
        well_logits = aggregate_well_logits_np(logits, test_field_well, len(test_keys_sorted))
        well_probs = _softmax(well_logits)
        well_indices = np.array([self.well_index[k] for k in test_keys_sorted], dtype=np.int64)

        if self.info.is_main:
            payload_extra = {
                "classes": self.classes,
                "stats": stats.to_dict(),
                "hyperparams": {
                    "max_epochs": cfg.max_epochs, "patience": cfg.patience, "batch_size": cfg.batch_size,
                    "lr": cfg.lr, "weight_decay": cfg.weight_decay, "augment": cfg.augment,
                    "pretrained": pretrained, "dropout": dropout,
                    "class_weight": cfg.class_weight.tolist() if cfg.class_weight is not None else None,
                    "amp": cfg.amp, "normalization": stats.to_dict(), "architecture": "resnet18",
                    "image_size": cfg.size, "channels": ["DAPI", "Tubulin", "Actin"],
                    "well_aggregation": "mean_of_field_logits",
                },
                "fold": fold.fold_id, "seed": seed, **train_info,
            }
            save_final_cnn_checkpoint(model, self.run_dir / "checkpoints" / "BB-CNN" / f"{key}.pt", payload_extra)

        meta = {
            "fold": int(fold.fold_id), "seed": int(seed),
            "best_epoch": int(train_info["best_epoch"]),
            "best_val_macro_f1": float(train_info["best_val_macro_f1"]),
            "n_train_wells": int(tr_mask.sum()), "n_test_wells": int(te_mask.sum()),
            "n_train_fields": int(len(p2_fields)), "n_val_fields": int(len(val_fields)),
            "n_test_fields": int(len(test_fields)),
        }
        arrays = {"well_index": well_indices, "probs": well_probs}
        return arrays, meta

    # ---------------------------------------------------------------- assemble
    def _rows_for_part(self, fold: int, seed: int, arrays: dict) -> list[dict]:
        rows = []
        for i, gi in enumerate(arrays["well_index"]):
            r = self.wells.iloc[int(gi)]
            row_meta = {
                "plate": r["plate"], "well": r["well"], "compound": r["compound"],
                "concentration": r["concentration"], "treatment_id": r["treatment_id"], "moa": r["moa"],
            }
            rows.append(
                make_prob_row(row_meta, fold, seed, int(r["y_idx"]), self.classes, arrays["probs"][i], self.dmso_index)
            )
        return rows

    def _write_part_files(self, meta: dict, arrays: dict) -> None:
        fold, seed = int(meta["fold"]), int(meta["seed"])
        key = f"fold{fold}_seed{seed}"
        rows = self._rows_for_part(fold, seed, arrays)
        write_oof_probs(rows, self.classes, self.run_dir / "oof_parts" / "BB-CNN" / f"{key}_oof_probs.csv")
        atomic_write_json(
            {"model": "BB-CNN", "fold": fold, "seed": seed, "n_test_wells": len(rows), "meta": meta},
            self.run_dir / "completed" / f"BB-CNN_{key}.json",
        )

    def _assemble(self, parts: list[tuple[str, dict, dict]], expected_folds: list[Fold],
                  expected_seeds: list[int]) -> list[dict]:
        rows: list[dict] = []
        completed = []
        for key, arrays, meta in sorted(parts, key=lambda p: (int(p[2]["fold"]), int(p[2]["seed"]))):
            fold, seed = int(meta["fold"]), int(meta["seed"])
            rows.extend(self._rows_for_part(fold, seed, arrays))
            completed.append(f"fold{fold}_seed{seed}")
        path = self.run_dir / "BB-CNN_oof_probs.csv"
        write_oof_probs(rows, self.classes, path)

        expected = [f"fold{int(f.fold_id)}_seed{int(s)}" for f in expected_folds for s in expected_seeds]
        missing = sorted(set(expected) - set(completed))
        atomic_write_json(
            {
                "model": "BB-CNN", "n_parts_expected": len(expected), "n_parts_completed": len(completed),
                "completed": sorted(completed), "missing": missing, "complete": not missing,
                "oof_probs_csv": str(path), "oof_status": "well-level pooled OOF (seed 0 seed-mean etc. via eval)",
            },
            self.run_dir / "oof_status" / "BB-CNN.json",
        )

        df = pd.DataFrame(rows)
        seed0 = df[df["seed"] == 0] if len(df) else df
        if len(seed0):
            from ..eval.metrics import macro_f1_from_probs

            probs = seed0[[f"p_{c}" for c in self.classes]].to_numpy()
            y = seed0["y_true_idx"].to_numpy()
            treated = seed0["moa"].to_numpy() != DMSO
            if treated.any():
                mf1 = macro_f1_from_probs(
                    probs[treated], y[treated], self.dmso_index, list(range(len(self.classes) - 1))
                )
                print(f"[BB-CNN] seed0 pooled macro-F1(12) = {mf1:.4f} ({int(treated.sum())} treated wells)")
                if self.wb is not None:
                    self.wb.summary({"BB-CNN/oof_macro_f1_12_seed0": mf1})
                    self.wb.log_artifact(path, "BB-CNN-oof", "dataset")
        if missing:
            print(f"[BB-CNN] missing (fold, seed) runs: {missing}")
        return rows

    def _merge_meta(self, parts: list[tuple[str, dict, dict]]) -> None:
        path = self.run_dir / "model_training_meta.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        meta.setdefault("mode", self.split_cfg.get("name", "primary"))
        meta.setdefault("models", [])
        if "BB-CNN" not in meta["models"]:
            meta["models"].append("BB-CNN")
        meta["seeds"] = sorted({int(p[2]["seed"]) for p in parts})
        meta["classes13"] = self.classes
        meta["DMSO_index"] = self.dmso_index
        meta["image_cache"] = self.cache_info
        meta["normalization"] = "train-fold only, sample_fields=200, seed=20261221"
        meta["well_aggregation"] = "mean of 4 field logits"
        meta["augmentation"] = "random horizontal/vertical flips + 90-degree rotations (train only)"
        meta.setdefault("per_fold", {})
        mount = meta["per_fold"].setdefault("BB-CNN", {})
        for _, _, m in parts:
            mount[f"fold_{m['fold']}_seed_{m['seed']}"] = m
        atomic_write_json(meta, path)
