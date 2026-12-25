"""Orchestration of profile-level experiments (IB-CBM, LOCO, ablations).

One ``ProfileRunner`` handles a single dataset variant (concept bank, DMSO
policy, loss weights) and writes outputs in the frozen schema:

* ``<model>_oof_probs.csv``
* ``<model>_oof_concepts.csv`` (concept models)
* ``<model>_head_weights.json``
* ``model_training_meta.json``

Per-(fold, seed) results are cached under ``parts/<model>/`` so interrupted
runs resume without recomputation.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import Paths, as_dict
from ..constants import DMSO
from ..data.preprocess import fit_standardizer, preprocess_spec
from ..data.profiles import ProfileTable
from ..data.splits import Fold, inner_seed, make_inner_compound_folds
from ..dist import DistInfo, resolve_device
from ..eval.metrics import macro_f1_from_probs
from ..eval.oof import make_prob_row, write_head_weights, write_oof_concepts, write_oof_probs
from ..models.profile import CBMEncoder, ConceptMLP, IBConceptBottleneck, MLPBB
from ..training.checkpoint import CheckpointManager, PartStore, atomic_torch_save, atomic_write_json
from ..training.loop import TrainSettings, make_progress, predict_probs, progress_enabled, train_fixed, train_net
from ..training.lr import C_GRID, class_weights, coef_to_full, lr_fit_predict, select_C, select_C_from_arrays

DETERMINISTIC_MODELS = {"BB-LR"}


def _net(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


@dataclass
class FoldPart:
    key: str
    fold: int
    seed: int
    test_index: np.ndarray
    probs: np.ndarray
    c_hat: np.ndarray | None = None
    z_hat: np.ndarray | None = None
    z_true: np.ndarray | None = None
    train_mean: np.ndarray | None = None
    train_sd: np.ndarray | None = None
    q10: np.ndarray | None = None
    q90: np.ndarray | None = None
    head_coef: np.ndarray | None = None
    head_int: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def arrays(self) -> dict:
        return {
            "test_index": self.test_index,
            "probs": self.probs,
            "c_hat": self.c_hat,
            "z_hat": self.z_hat,
            "z_true": self.z_true,
            "train_mean": self.train_mean,
            "train_sd": self.train_sd,
            "q10": self.q10,
            "q90": self.q90,
            "head_coef": self.head_coef,
            "head_int": self.head_int,
        }

    @classmethod
    def from_store(cls, key: str, arrays: dict, meta: dict) -> "FoldPart":
        def get(name):
            return arrays.get(name) if name in arrays else None

        return cls(
            key=key,
            fold=int(meta["fold"]),
            seed=int(meta["seed"]),
            test_index=arrays["test_index"],
            probs=arrays["probs"],
            c_hat=get("c_hat"),
            z_hat=get("z_hat"),
            z_true=get("z_true"),
            train_mean=get("train_mean"),
            train_sd=get("train_sd"),
            q10=get("q10"),
            q90=get("q90"),
            head_coef=get("head_coef"),
            head_int=get("head_int"),
            meta=meta,
        )


class ProfileRunner:
    def __init__(self, cfg: Any, paths: Paths, table: ProfileTable, dist_info: DistInfo | None = None,
                 wandb_logger=None):
        self.cfg = as_dict(cfg)
        self.paths = paths
        self.table = table
        self.info = dist_info or DistInfo()
        self.wb = wandb_logger
        self.device = resolve_device(self.cfg["train"].get("device", "auto"), self.info.local_rank)
        self.run_dir = paths.run_dir
        self.prep = preprocess_spec(self.cfg.get("preprocess"))
        self.train_cfg = self.cfg["train"]
        self.split_cfg = self.cfg["split"]
        self.inner_folds = int(self.split_cfg.get("inner_folds", 3))
        self.class_weight_enabled = bool(self.train_cfg.get("class_weight", True))
        # Profile tensors are tiny: every rank runs the identical full-data fit (no collectives)
        # and only rank 0 writes artifacts. This keeps torchrun launches race-free.
        self.loop_info = DistInfo()

    # ------------------------------------------------------------------ utils
    def seeds_for(self, model_name: str, model_cfg: dict) -> list[int]:
        seeds = [int(s) for s in (self.cfg.get("seeds") or [0])]
        kind = str(model_cfg.get("kind", "")).lower()
        if model_name == "BB-LR":
            return [seeds[0]]
        if kind == "co_true" and model_cfg.get("concept_head", "linear") == "linear":
            return [seeds[0]]
        return seeds

    def _settings(self, mode: str, metric: str, beta: float = 0.0, max_epochs: int | None = None,
                  patience: int | None = None, lambda_ld: float = 0.0, lambda_supcon: float = 0.0,
                  supcon_temp: float = 0.1, ld_surrogate: str = "class_mean",
                  shuffle_supcon_labels: bool = False) -> TrainSettings:
        cw = None
        if self.class_weight_enabled:
            cw = class_weights(self.table.y, self.table.n_classes)
        return TrainSettings(
            mode=mode,
            max_epochs=int(max_epochs or self.train_cfg.get("max_epochs", 200)),
            patience=int(patience if patience is not None else self.train_cfg.get("patience", 25)),
            batch_size=int(self.train_cfg.get("batch_size", 64)),
            lr=float(self.train_cfg.get("lr", 1e-3)),
            weight_decay=float(self.train_cfg.get("weight_decay", 1e-4)),
            beta=float(beta),
            concept_weight=float(self.train_cfg.get("concept_weight", 1.0)),
            class_weight=cw,
            metric=metric,
            amp=bool(self.train_cfg.get("amp", True)),
            dmso_index=self.table.dmso_index,
            eval_labels=list(range(self.table.n_classes - 1)) if self.table.dmso_index is not None else list(range(self.table.n_classes)),
            deterministic=bool(self.cfg.get("deterministic", True)),
            num_threads=self.train_cfg.get("num_threads", 4),
            lambda_ld=float(lambda_ld),
            lambda_supcon=float(lambda_supcon),
            supcon_temp=float(supcon_temp),
            ld_surrogate=str(ld_surrogate),
            shuffle_supcon_labels=bool(shuffle_supcon_labels),
        )

    def _log_fn(self, model_name: str, fold: int, seed: int):
        if self.wb is None or not getattr(self.wb, "enabled", False):
            return None

        def _fn(epoch: int, metrics: dict) -> None:
            # ``epoch`` is logged as a top-level metric so W&B can use it as the custom
            # x-axis for every per-fit series (``define_metric(..., step_metric="epoch")``).
            payload: dict = {"epoch": int(epoch)}
            payload.update({
                f"{model_name}/fold{fold}/seed{seed}/{k}": v
                for k, v in metrics.items() if k != "epoch"
            })
            self.wb.log(payload)

        return _fn

    def _log_fit_summary(self, model_name: str, key: str, part: FoldPart, seconds: float,
                         n_parts_done: int) -> None:
        if self.wb is None or not getattr(self.wb, "enabled", False):
            return
        meta = part.meta or {}
        val_loss = meta.get("best_val_loss", meta.get("inner_val_metric", float("nan")))
        val_f1 = meta.get("best_val_macro_f1", float("nan"))
        payload = {
            f"{model_name}/fit/{key}/best_epoch": int(meta.get("best_epoch", 0)),
            f"{model_name}/fit/{key}/best_val_loss": float(val_loss),
            f"{model_name}/fit/{key}/best_val_macro_f1": float(val_f1),
            f"{model_name}/fit/{key}/seconds": float(seconds),
            f"{model_name}/progress/fits_done": int(n_parts_done),
        }
        self.wb.log(payload)

    def _inner_split(self, inner: np.ndarray, k: int = 0) -> tuple[np.ndarray, np.ndarray]:
        val = inner == k
        if val.sum() == 0:
            treated = inner >= 0
            idx = np.where(treated)[0]
            if len(idx) == 0:
                raise ValueError("inner split has no treated wells")
            rng = np.random.default_rng(0)
            pick = rng.choice(idx, max(1, len(idx) // 5), replace=False)
            val = np.zeros_like(inner, dtype=bool)
            val[pick] = True
        return ~val, val

    def _checkpoint(self, model_name: str, key: str) -> CheckpointManager:
        return CheckpointManager(self.run_dir / "checkpoints" / model_name / f"{key}_last.pt")

    # ------------------------------------------------------------------- run
    def _save_npz(self, path, **arrays) -> None:
        if self.info.is_main:
            _save_npz(Path(path), **arrays)

    def _save_torch(self, obj, path) -> None:
        if self.info.is_main:
            atomic_torch_save(obj, Path(path))

    def run_model(self, model_name: str, folds: list[Fold], model_cfg: dict | None = None,
                  seeds: list[int] | None = None, expected_folds: list[Fold] | None = None,
                  expected_seeds: list[int] | None = None) -> None:
        """Fit selected (fold, seed) runs, skipping cached ones, then merge all available parts.

        ``folds``/``seeds`` select what to run in this invocation (e.g. one Kaggle
        session). ``expected_folds``/``expected_seeds`` describe the full grid and
        are used to report missing runs in ``oof_status/<model>.json``.
        """
        model_cfg = model_cfg or dict(self.cfg["model"])
        all_seeds = self.seeds_for(model_name, model_cfg)
        run_seeds = [int(s) for s in (seeds if seeds is not None else all_seeds)]
        expected_seeds = [int(s) for s in (expected_seeds if expected_seeds is not None else all_seeds)]
        expected_folds = expected_folds if expected_folds is not None else folds
        store = PartStore(self.run_dir / "parts" / model_name, force=bool(self.train_cfg.get("force", False)))
        resume = bool(self.train_cfg.get("resume", True))
        tasks = [(fold, seed) for fold in folds for seed in run_seeds]
        if self.wb is not None and getattr(self.wb, "enabled", False):
            # Custom x-axis: every per-fit epoch series is plotted against ``epoch``.
            # W&B define_metric only accepts a trailing glob (no mid-name wildcards), so
            # declare one pattern per (fold, seed) fit.
            self.wb.define_metric("epoch")
            for fold, seed in tasks:
                self.wb.define_metric(
                    f"{model_name}/fold{fold.fold_id}/seed{seed}/*", step_metric="epoch"
                )
        bar = make_progress(tasks, desc=f"{model_name} fits", enabled=progress_enabled(), total=len(tasks))
        for fold, seed in bar:
            key = f"fold{fold.fold_id}_seed{seed}"
            if resume and store.exists(key):
                arrays, meta = store.load(key)
                part = FoldPart.from_store(key, arrays, meta)
                print(f"[{model_name}] resume {key}: cached", flush=True)
            else:
                t0 = time.time()
                part = self._fit(model_name, model_cfg, fold, seed, key)
                if self.info.is_main:
                    store.save(key, part.arrays(), part.meta)
                print(f"[{model_name}] finished {key}", flush=True)
                if self.info.is_main:
                    self._log_fit_summary(model_name, key, part, time.time() - t0, len(store.keys()))
            if self.info.is_main:
                self._write_part_files(model_name, model_cfg, part)
            if hasattr(bar, "set_postfix"):
                bar.set_postfix(last=key)
        if hasattr(bar, "close"):
            bar.close()
        if self.info.is_main:
            all_parts = []
            for key in store.keys():
                arrays, meta = store.load(key)
                all_parts.append(FoldPart.from_store(key, arrays, meta))
            self._assemble(model_name, model_cfg, all_parts, expected_folds, expected_seeds)
        if self.info.is_distributed:
            torch.distributed.barrier()

    # ------------------------------------------------------------------- fit
    def _fit(self, model_name: str, model_cfg: dict, fold: Fold, seed: int, key: str) -> FoldPart:
        tbl = self.table
        df = tbl.df
        X = tbl.features()
        C = tbl.concepts()
        y = tbl.y
        tr = np.asarray(fold.train_mask, dtype=bool)
        te = np.asarray(fold.test_mask, dtype=bool)
        ytr, yte = y[tr], y[te]
        Xtr_raw, Xte_raw = X[tr], X[te]
        Ctr_raw, Cte_raw = C[tr], C[te]
        # Inner folds are defined over the outer-training rows only so that every
        # inner mask indexes Xtr_raw / Ctr_raw / ytr (same order as df.loc[tr]).
        tr_df = df.loc[tr].reset_index(drop=True)
        inner = make_inner_compound_folds(
            tr_df, np.ones(len(tr_df), dtype=bool),
            n_folds=self.inner_folds, seed=inner_seed(fold.fold_id),
        )
        kind = str(model_cfg.get("kind", "")).lower()
        cw = class_weights(ytr, tbl.n_classes) if self.class_weight_enabled else None

        if model_name == "BB-LR" or kind == "bb_lr":
            return self._fit_bb_lr(fold, seed, key, Xtr_raw, Xte_raw, ytr, yte, inner, cw)
        if kind == "co_true":
            return self._fit_co_true(model_cfg, fold, seed, key, Ctr_raw, Cte_raw, ytr, yte, inner, cw)
        if kind == "bb_mlp":
            return self._fit_bb_mlp(model_cfg, fold, seed, key, Xtr_raw, Xte_raw, ytr, yte, inner)
        if kind == "vcbm":
            return self._fit_vcbm(model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner)
        if kind == "mcbm":
            return self._fit_mcbm(model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner, cw)
        if kind == "ibcbm":
            return self._fit_ibcbm(model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner)
        if kind == "pgcbm":
            comp_tr = tr_df["compound"].astype(str).to_numpy()
            return self._fit_pgcbm(
                model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner, comp_tr
            )
        raise ValueError(f"unsupported model kind: {kind!r}")

    # ------------------------------------------------------------------ BB-LR
    def _fit_bb_lr(self, fold, seed, key, Xtr_raw, Xte_raw, ytr, yte, inner, cw) -> FoldPart:
        best_C, cres = select_C(
            Xtr_raw, ytr, inner, self.table.n_classes, self.inner_folds, C_GRID,
            seed=seed, class_weight=cw, preprocess=self.prep, dmso_index=self.table.dmso_index,
        )
        pp = fit_standardizer(Xtr_raw, **self.prep)
        Xtr, Xte = pp.transform(Xtr_raw), pp.transform(Xte_raw)
        probs, clf = lr_fit_predict(Xtr, ytr, Xte, best_C, self.table.n_classes, seed=seed, class_weight=cw)
        coef, intercept = coef_to_full(clf, self.table.n_classes, Xtr.shape[1])
        payload = {
            "model": "BB-LR", "coef": coef, "intercept": intercept,
            "classes": clf.classes_.astype(int), "pp": pp.to_dict(),
        }
        self._save_npz(self.run_dir / "checkpoints" / "BB-LR" / f"{key}.npz", **payload)
        meta = {
            "fold": fold.fold_id, "seed": seed, "best_C": best_C, "inner_macro_f1": max(cres.values()) if cres else float("nan"),
            "C_results": cres, "n_train": int(len(ytr)), "n_test": int(len(yte)), "head_type": "linear",
        }
        return FoldPart(key=key, fold=fold.fold_id, seed=seed, test_index=np.where(fold.test_mask)[0],
                        probs=probs, head_coef=coef, head_int=intercept, meta=meta)

    # ---------------------------------------------------------------- CO-TRUE
    def _fit_co_true(self, model_cfg, fold, seed, key, Ctr_raw, Cte_raw, ytr, yte, inner, cw) -> FoldPart:
        head_type = str(model_cfg.get("concept_head", "linear")).lower()
        if head_type == "mlp":
            trn, val = self._inner_split(inner)
            pp_in = fit_standardizer(Ctr_raw[trn], **self.prep)
            model_inner = ConceptMLP(self.table.n_concepts, self.table.n_classes,
                                     hidden=int(model_cfg.get("head_hidden", 32)))
            settings = self._settings("bb", "macro_f1")
            res = train_net(
                model_inner, pp_in.transform(Ctr_raw[trn]), ytr[trn], None,
                pp_in.transform(Ctr_raw[val]), ytr[val], None, settings, seed, self.device,
                self.loop_info, log_fn=self._log_fn("CO-TRUE", fold.fold_id, seed),
            )
            best_epoch = max(1, res.best_epoch)
            pp = fit_standardizer(Ctr_raw, **self.prep)
            model = ConceptMLP(self.table.n_concepts, self.table.n_classes, hidden=int(model_cfg.get("head_hidden", 32)))
            train_fixed(model, pp.transform(Ctr_raw), ytr, None, settings, seed, self.device, best_epoch, self.loop_info)
            probs, _ = predict_probs(model, pp.transform(Cte_raw), "bb", self.device)
            coef = None
            intercept = None
            self._save_torch(
                {"model": "CO-TRUE", "head_type": "mlp", "state_dict": _net(model).state_dict(),
                 "pp": pp.to_dict(), "classes": self.table.classes, "concepts": self.table.concept_cols},
                self.run_dir / "checkpoints" / "CO-TRUE" / f"{key}.pt",
            )
            meta = {"fold": fold.fold_id, "seed": seed, "head_type": "mlp", "best_epoch": int(best_epoch),
                    "n_train": int(len(ytr)), "n_test": int(len(yte))}
        else:
            best_C, cres = select_C(
                Ctr_raw, ytr, inner, self.table.n_classes, self.inner_folds, C_GRID,
                seed=seed, class_weight=cw, preprocess=self.prep, dmso_index=self.table.dmso_index,
            )
            pp = fit_standardizer(Ctr_raw, **self.prep)
            Ztr, Zte = pp.transform(Ctr_raw), pp.transform(Cte_raw)
            probs, clf = lr_fit_predict(Ztr, ytr, Zte, best_C, self.table.n_classes, seed=seed, class_weight=cw)
            coef, intercept = coef_to_full(clf, self.table.n_classes, Ztr.shape[1])
            self._save_npz(
                self.run_dir / "checkpoints" / "CO-TRUE" / f"{key}.npz",
                coef=coef, intercept=intercept, classes=clf.classes_.astype(int), pp=pp.to_dict(),
            )
            meta = {"fold": fold.fold_id, "seed": seed, "best_C": best_C, "head_type": "linear",
                    "inner_macro_f1": max(cres.values()) if cres else float("nan"), "C_results": cres,
                    "n_train": int(len(ytr)), "n_test": int(len(yte))}
        pp = fit_standardizer(Ctr_raw, **self.prep)
        z_true_train = pp.transform(Ctr_raw)
        z_true_test = pp.transform(Cte_raw)
        mean, sd, q10, q90 = _z_stats(z_true_train)
        return FoldPart(
            key=key, fold=fold.fold_id, seed=seed, test_index=np.where(fold.test_mask)[0],
            probs=probs, z_true=z_true_test, train_mean=mean, train_sd=sd, q10=q10, q90=q90,
            head_coef=coef, head_int=intercept, meta=meta,
        )

    # ---------------------------------------------------------------- BB-MLP
    def _fit_bb_mlp(self, model_cfg, fold, seed, key, Xtr_raw, Xte_raw, ytr, yte, inner) -> FoldPart:
        trn, val = self._inner_split(inner)
        pp_in = fit_standardizer(Xtr_raw[trn], **self.prep)
        settings = self._settings("bb", "ce")
        hidden = tuple(model_cfg.get("hidden", (256, 128)))
        model_inner = MLPBB(Xtr_raw.shape[1], self.table.n_classes, hidden=hidden,
                            dropout=float(model_cfg.get("dropout", 0.2)))
        res = train_net(
            model_inner, pp_in.transform(Xtr_raw[trn]), ytr[trn], None,
            pp_in.transform(Xtr_raw[val]), ytr[val], None, settings, seed, self.device,
            self.loop_info, log_fn=self._log_fn("BB-MLP", fold.fold_id, seed),
        )
        best_epoch = max(1, res.best_epoch)
        pp = fit_standardizer(Xtr_raw, **self.prep)
        model = MLPBB(Xtr_raw.shape[1], self.table.n_classes, hidden=hidden,
                      dropout=float(model_cfg.get("dropout", 0.2)))
        train_fixed(model, pp.transform(Xtr_raw), ytr, None, settings, seed, self.device, best_epoch, self.loop_info)
        probs, _ = predict_probs(model, pp.transform(Xte_raw), "bb", self.device)
        self._save_torch(
            {"model": "BB-MLP", "state_dict": _net(model).state_dict(), "pp": pp.to_dict(),
             "in_dim": int(Xtr_raw.shape[1]), "n_classes": self.table.n_classes},
            self.run_dir / "checkpoints" / "BB-MLP" / f"{key}.pt",
        )
        meta = {"fold": fold.fold_id, "seed": seed, "best_epoch": int(best_epoch),
                "inner_val_ce": float(res.trace[-1]["val_loss"]) if res.trace else float("nan"),
                "n_train": int(len(ytr)), "n_test": int(len(yte))}
        return FoldPart(key=key, fold=fold.fold_id, seed=seed, test_index=np.where(fold.test_mask)[0],
                        probs=probs, meta=meta)

    # ------------------------------------------------------------------ vCBM
    def _fit_vcbm(self, model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner) -> FoldPart:
        trn, val = self._inner_split(inner)
        pp_x_in = fit_standardizer(Xtr_raw[trn], **self.prep)
        pp_c_in = fit_standardizer(Ctr_raw[trn], **self.prep)
        hidden = int(model_cfg.get("hidden", 128))
        settings = self._settings("vcbm", "ce")
        model_inner = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        res = train_net(
            model_inner, pp_x_in.transform(Xtr_raw[trn]), ytr[trn], pp_c_in.transform(Ctr_raw[trn]),
            pp_x_in.transform(Xtr_raw[val]), ytr[val], pp_c_in.transform(Ctr_raw[val]),
            settings, seed, self.device, self.loop_info, log_fn=self._log_fn("vCBM", fold.fold_id, seed),
        )
        best_epoch = max(1, res.best_epoch)
        pp_x = fit_standardizer(Xtr_raw, **self.prep)
        pp_c = fit_standardizer(Ctr_raw, **self.prep)
        Xtr, Xte = pp_x.transform(Xtr_raw), pp_x.transform(Xte_raw)
        ctr = pp_c.transform(Ctr_raw)
        model = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        train_fixed(model, Xtr, ytr, ctr, settings, seed, self.device, best_epoch, self.loop_info)
        probs, c_hat = predict_probs(model, Xte, "vcbm", self.device)
        _, c_hat_train = predict_probs(model, Xtr, "vcbm", self.device)
        coef = _net(model).head.weight.detach().cpu().numpy().astype(np.float64)
        intercept = _net(model).head.bias.detach().cpu().numpy().astype(np.float64)
        self._save_torch(
            {"model": "vCBM", "state_dict": _net(model).state_dict(), "pp_x": pp_x.to_dict(),
             "pp_c": pp_c.to_dict(), "head_coef": coef, "head_int": intercept,
             "classes13": self.table.classes, "concepts": self.table.concept_cols,
             "in_dim": int(Xtr_raw.shape[1]), "n_concepts": self.table.n_concepts, "n_classes": self.table.n_classes},
            self.run_dir / "checkpoints" / "vCBM" / f"{key}.pt",
        )
        meta = {"fold": fold.fold_id, "seed": seed, "best_epoch": int(best_epoch),
                "inner_val_metric": float(res.best_metric), "n_train": int(len(ytr)), "n_test": int(len(yte))}
        return self._cbm_part(key, fold, seed, probs, c_hat, c_hat_train, Cte_raw, pp_c, coef, intercept, meta)

    # ------------------------------------------------------------------ PG-CBM
    def _pgcbm_settings(self, model_cfg: dict) -> TrainSettings:
        return self._settings(
            "pgcbm", "ce",
            lambda_ld=float(model_cfg.get("lambda_ld", 1.0)),
            lambda_supcon=float(model_cfg.get("lambda_supcon", 1.0)),
            supcon_temp=float(model_cfg.get("supcon_temp", 0.1)),
            ld_surrogate=str(model_cfg.get("ld_surrogate", "class_mean")),
            shuffle_supcon_labels=bool(model_cfg.get("shuffle_supcon_labels", False)),
        )

    def _fit_pgcbm(self, model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner,
                   comp_tr) -> FoldPart:
        """Perturbation-grounded CBM (protocol v2.0): vCBM fit + LD penalty + cross-compound SupCon.

        Early stopping / refit scheme, preprocessing, class weights and head are identical to
        ``_fit_vcbm``; the two extra terms are active only in the training loss.
        """
        trn, val = self._inner_split(inner)
        pp_x_in = fit_standardizer(Xtr_raw[trn], **self.prep)
        pp_c_in = fit_standardizer(Ctr_raw[trn], **self.prep)
        hidden = int(model_cfg.get("hidden", 128))
        settings = self._pgcbm_settings(model_cfg)
        model_inner = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        res = train_net(
            model_inner, pp_x_in.transform(Xtr_raw[trn]), ytr[trn], pp_c_in.transform(Ctr_raw[trn]),
            pp_x_in.transform(Xtr_raw[val]), ytr[val], pp_c_in.transform(Ctr_raw[val]),
            settings, seed, self.device, self.loop_info, log_fn=self._log_fn("PG-CBM", fold.fold_id, seed),
            compound_train=comp_tr[trn], desc=f"PG-CBM f{fold.fold_id} s{seed}",
        )
        best_epoch = max(1, res.best_epoch)
        pp_x = fit_standardizer(Xtr_raw, **self.prep)
        pp_c = fit_standardizer(Ctr_raw, **self.prep)
        Xtr, Xte = pp_x.transform(Xtr_raw), pp_x.transform(Xte_raw)
        ctr = pp_c.transform(Ctr_raw)
        model = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        train_fixed(model, Xtr, ytr, ctr, settings, seed, self.device, best_epoch, self.loop_info,
                    compound_train=comp_tr, desc=f"PG-CBM f{fold.fold_id} s{seed}")
        probs, c_hat = predict_probs(model, Xte, "pgcbm", self.device)
        _, c_hat_train = predict_probs(model, Xtr, "pgcbm", self.device)
        coef = _net(model).head.weight.detach().cpu().numpy().astype(np.float64)
        intercept = _net(model).head.bias.detach().cpu().numpy().astype(np.float64)
        self._save_torch(
            {"model": "PG-CBM", "state_dict": _net(model).state_dict(), "pp_x": pp_x.to_dict(),
             "pp_c": pp_c.to_dict(), "head_coef": coef, "head_int": intercept,
             "classes13": self.table.classes, "concepts": self.table.concept_cols,
             "lambda_ld": settings.lambda_ld, "lambda_supcon": settings.lambda_supcon,
             "supcon_temp": settings.supcon_temp, "ld_surrogate": settings.ld_surrogate,
             "shuffle_supcon_labels": settings.shuffle_supcon_labels,
             "in_dim": int(Xtr_raw.shape[1]), "n_concepts": self.table.n_concepts,
             "n_classes": self.table.n_classes},
            self.run_dir / "checkpoints" / "PG-CBM" / f"{key}.pt",
        )
        meta = {"fold": fold.fold_id, "seed": seed, "best_epoch": int(best_epoch),
                "inner_val_metric": float(res.best_metric),
                "best_val_loss": float(res.best_metric),
                "best_val_macro_f1": _trace_value(res.trace, res.best_epoch, "val_macro_f1"),
                "lambda_ld": settings.lambda_ld, "lambda_supcon": settings.lambda_supcon,
                "supcon_temp": settings.supcon_temp, "ld_surrogate": settings.ld_surrogate,
                "shuffle_supcon_labels": settings.shuffle_supcon_labels,
                "n_train": int(len(ytr)), "n_test": int(len(yte))}
        return self._cbm_part(key, fold, seed, probs, c_hat, c_hat_train, Cte_raw, pp_c, coef, intercept, meta)

    # ------------------------------------------------------------------ mCBM
    def _fit_mcbm(self, model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner, cw) -> FoldPart:
        trn, val = self._inner_split(inner)
        pp_x_in = fit_standardizer(Xtr_raw[trn], **self.prep)
        pp_c_in = fit_standardizer(Ctr_raw[trn], **self.prep)
        hidden = int(model_cfg.get("hidden", 128))
        settings_enc = self._settings("encoder", "mse")
        model_inner = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        res = train_net(
            model_inner, pp_x_in.transform(Xtr_raw[trn]), None, pp_c_in.transform(Ctr_raw[trn]),
            pp_x_in.transform(Xtr_raw[val]), None, pp_c_in.transform(Ctr_raw[val]),
            settings_enc, seed, self.device, self.loop_info, log_fn=self._log_fn("mCBM", fold.fold_id, seed),
        )
        best_epoch = max(1, res.best_epoch)
        pp_x = fit_standardizer(Xtr_raw, **self.prep)
        pp_c = fit_standardizer(Ctr_raw, **self.prep)
        Xtr, Xte = pp_x.transform(Xtr_raw), pp_x.transform(Xte_raw)
        ctr = pp_c.transform(Ctr_raw)
        model = CBMEncoder(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        train_fixed(model, Xtr, None, ctr, settings_enc, seed, self.device, best_epoch, self.loop_info)

        # Stage 2: logistic head on predicted concepts; C selected on inner predictions.
        c_hat_in_tr = _predict_concepts(model_inner, pp_x_in.transform(Xtr_raw[trn]), self.device)
        c_hat_in_val = _predict_concepts(model_inner, pp_x_in.transform(Xtr_raw[val]), self.device)
        best_C, head_score, c_results = select_C_from_arrays(
            c_hat_in_tr, ytr[trn], c_hat_in_val, ytr[val], self.table.n_classes, C_GRID,
            seed=seed, class_weight=cw, dmso_index=self.table.dmso_index,
        )
        c_hat_train = _predict_concepts(model, Xtr, self.device)
        c_hat_test = _predict_concepts(model, Xte, self.device)
        probs, clf = lr_fit_predict(c_hat_train, ytr, c_hat_test, best_C, self.table.n_classes, seed=seed, class_weight=cw)
        coef, intercept = coef_to_full(clf, self.table.n_classes, c_hat_train.shape[1])
        self._save_torch(
            {"model": "mCBM", "state_dict": _net(model).state_dict(), "pp_x": pp_x.to_dict(),
             "pp_c": pp_c.to_dict(), "head_coef": coef, "head_int": intercept,
             "head_classes": clf.classes_.astype(int), "classes13": self.table.classes,
             "concepts": self.table.concept_cols, "in_dim": int(Xtr_raw.shape[1]),
             "n_concepts": self.table.n_concepts, "n_classes": self.table.n_classes},
            self.run_dir / "checkpoints" / "mCBM" / f"{key}.pt",
        )
        meta = {"fold": fold.fold_id, "seed": seed, "best_epoch": int(best_epoch),
                "head_C": best_C, "head_inner_macro_f1": head_score, "head_C_results": c_results,
                "n_train": int(len(ytr)), "n_test": int(len(yte))}
        return self._cbm_part(key, fold, seed, probs, c_hat_test, c_hat_train, Cte_raw, pp_c, coef, intercept, meta)

    # ---------------------------------------------------------------- IB-CBM
    def _fit_ibcbm(self, model_cfg, fold, seed, key, Xtr_raw, Xte_raw, Ctr_raw, Cte_raw, ytr, yte, inner) -> FoldPart:
        beta_grid = [float(b) for b in model_cfg.get("beta_grid", [1e-4, 1e-3, 1e-2, 1e-1])]
        hidden = int(model_cfg.get("hidden", 128))
        beta_results: dict[str, dict] = {}
        best_beta, best_score, best_epochs = None, -np.inf, []
        for beta in beta_grid:
            scores, epochs = [], []
            for k in range(self.inner_folds):
                val = inner == k
                trn = ~val
                if not val.any() or not trn.any():
                    continue
                pp_x_k = fit_standardizer(Xtr_raw[trn], **self.prep)
                pp_c_k = fit_standardizer(Ctr_raw[trn], **self.prep)
                model_k = IBConceptBottleneck(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
                res_k = train_net(
                    model_k, pp_x_k.transform(Xtr_raw[trn]), ytr[trn], pp_c_k.transform(Ctr_raw[trn]),
                    pp_x_k.transform(Xtr_raw[val]), ytr[val], pp_c_k.transform(Ctr_raw[val]),
                    self._settings("ibcbm", "macro_f1", beta=beta), seed, self.device, self.loop_info,
                    log_fn=self._log_fn("IB-CBM", fold.fold_id, seed),
                )
                scores.append(res_k.best_metric)
                epochs.append(max(1, res_k.best_epoch))
            mean_score = float(np.mean(scores)) if scores else -np.inf
            beta_results[str(beta)] = {"mean_inner_macro_f1": mean_score, "best_epochs": epochs}
            if mean_score > best_score:
                best_score = mean_score
                best_beta = beta
                best_epochs = epochs
        assert best_beta is not None
        final_epochs = max(1, int(round(float(np.mean(best_epochs))))) if best_epochs else int(self.train_cfg.get("max_epochs", 200))

        pp_x = fit_standardizer(Xtr_raw, **self.prep)
        pp_c = fit_standardizer(Ctr_raw, **self.prep)
        Xtr, Xte = pp_x.transform(Xtr_raw), pp_x.transform(Xte_raw)
        ctr = pp_c.transform(Ctr_raw)
        model = IBConceptBottleneck(Xtr_raw.shape[1], self.table.n_concepts, self.table.n_classes, hidden=hidden)
        train_fixed(
            model, Xtr, ytr, ctr, self._settings("ibcbm", "macro_f1", beta=best_beta),
            seed, self.device, final_epochs, self.loop_info,
        )
        probs, c_hat = predict_probs(model, Xte, "ibcbm", self.device)
        _, c_hat_train = predict_probs(model, Xtr, "ibcbm", self.device)
        coef = _net(model).head.weight.detach().cpu().numpy().astype(np.float64)
        intercept = _net(model).head.bias.detach().cpu().numpy().astype(np.float64)
        self._save_torch(
            {"model": "IB-CBM", "state_dict": _net(model).state_dict(), "pp_x": pp_x.to_dict(),
             "pp_c": pp_c.to_dict(), "head_coef": coef, "head_int": intercept,
             "classes13": self.table.classes, "concepts": self.table.concept_cols,
             "beta": best_beta, "final_epochs": final_epochs,
             "in_dim": int(Xtr_raw.shape[1]), "n_concepts": self.table.n_concepts, "n_classes": self.table.n_classes},
            self.run_dir / "checkpoints" / "IB-CBM" / f"{key}.pt",
        )
        meta = {"fold": fold.fold_id, "seed": seed, "beta": best_beta, "final_epochs": final_epochs,
                "beta_results": beta_results, "inner_macro_f1": best_score,
                "n_train": int(len(ytr)), "n_test": int(len(yte))}
        return self._cbm_part(key, fold, seed, probs, c_hat, c_hat_train, Cte_raw, pp_c, coef, intercept, meta)

    # ----------------------------------------------------------------- shared
    def _cbm_part(self, key, fold, seed, probs, c_hat_test, c_hat_train, Cte_raw, pp_c, coef, intercept, meta) -> FoldPart:
        z_true_test = pp_c.transform(Cte_raw)
        mean, sd, q10, q90 = _z_stats(c_hat_train)
        z_hat_test = (c_hat_test - mean) / sd
        return FoldPart(
            key=key, fold=fold.fold_id, seed=seed, test_index=np.where(fold.test_mask)[0],
            probs=probs, c_hat=c_hat_test, z_hat=z_hat_test, z_true=z_true_test,
            train_mean=mean, train_sd=sd, q10=q10, q90=q90,
            head_coef=coef, head_int=intercept, meta=meta,
        )

    # ---------------------------------------------------------------- assemble
    def _rows_for_part(self, model_name: str, model_cfg: dict, part: FoldPart):
        classes = self.table.classes
        concepts = self.table.concept_cols
        kind = str(model_cfg.get("kind", "")).lower()
        prob_rows, concept_rows = [], []
        for i, gi in enumerate(part.test_index):
            r = self.table.df.iloc[int(gi)]
            row_meta = {
                "plate": r["plate"], "well": r["well"], "compound": r["compound"],
                "concentration": r["concentration"], "treatment_id": r["treatment_id"], "moa": r["moa"],
            }
            prob_rows.append(
                make_prob_row(row_meta, part.fold, part.seed, int(self.table.y[gi]), classes, part.probs[i],
                              self.table.dmso_index)
            )
            if part.z_true is not None:
                c_row = {
                    "plate": r["plate"], "well": r["well"], "compound": r["compound"],
                    "concentration": r["concentration"], "treatment_id": r["treatment_id"],
                    "moa": r["moa"], "fold": part.fold, "seed": part.seed, "y_true_idx": int(self.table.y[gi]),
                }
                for j, c in enumerate(concepts):
                    if kind == "co_true":
                        c_row[f"z_true_{c}"] = float(part.z_true[i, j])
                        c_row[f"train_mean_z_true_{c}"] = float(part.train_mean[j])
                        c_row[f"train_sd_z_true_{c}"] = float(part.train_sd[j])
                        c_row[f"train_q10_z_true_{c}"] = float(part.q10[j])
                        c_row[f"train_q90_z_true_{c}"] = float(part.q90[j])
                    else:
                        c_row[f"c_hat_{c}"] = float(part.c_hat[i, j])
                        c_row[f"z_hat_{c}"] = float(part.z_hat[i, j])
                        c_row[f"z_true_{c}"] = float(part.z_true[i, j])
                        c_row[f"train_mean_c_hat_{c}"] = float(part.train_mean[j])
                        c_row[f"train_sd_c_hat_{c}"] = float(part.train_sd[j])
                        c_row[f"train_q10_z_hat_{c}"] = float(part.q10[j])
                        c_row[f"train_q90_z_hat_{c}"] = float(part.q90[j])
                concept_rows.append(c_row)
        head = None
        if part.head_coef is not None:
            head = {
                "classes13": classes,
                "concepts": concepts,
                "coef": np.asarray(part.head_coef).tolist(),
                "intercept": np.asarray(part.head_int).tolist(),
                "seed": int(part.seed),
                "fold": int(part.fold),
                "head_type": part.meta.get("head_type", "linear"),
            }
        return prob_rows, concept_rows, head

    def _write_part_files(self, model_name: str, model_cfg: dict, part: FoldPart) -> None:
        """Write per-(fold, seed) OOF CSVs, head JSON and completion marker."""
        kind = str(model_cfg.get("kind", "")).lower()
        prob_rows, concept_rows, head = self._rows_for_part(model_name, model_cfg, part)
        key = f"fold{part.fold}_seed{part.seed}"
        part_dir = self.run_dir / "oof_parts" / model_name
        write_oof_probs(prob_rows, self.table.classes, part_dir / f"{key}_oof_probs.csv")
        if concept_rows:
            schema = "co_true" if kind == "co_true" else "cbm"
            write_oof_concepts(concept_rows, self.table.concept_cols, schema, part_dir / f"{key}_oof_concepts.csv")
        if head is not None:
            hd = self.run_dir / "head_weights_parts" / model_name
            hd.mkdir(parents=True, exist_ok=True)
            atomic_write_json({f"fold_{part.fold}_seed_{part.seed}": head}, hd / f"{key}.json")
        marker = self.run_dir / "completed" / f"{model_name}_{key}.json"
        atomic_write_json(
            {
                "model": model_name, "fold": int(part.fold), "seed": int(part.seed),
                "n_test": int(len(part.test_index)), "kind": kind,
                "meta": part.meta,
            },
            marker,
        )

    def _assemble(self, model_name: str, model_cfg: dict, parts: list[FoldPart],
                  expected_folds: list[Fold] | None = None,
                  expected_seeds: list[int] | None = None) -> None:
        parts.sort(key=lambda p: (p.fold, p.seed))
        classes = self.table.classes
        concepts = self.table.concept_cols
        kind = str(model_cfg.get("kind", "")).lower()
        prob_rows, concept_rows, heads = [], [], {}
        for part in parts:
            p_rows, c_rows, head = self._rows_for_part(model_name, model_cfg, part)
            prob_rows.extend(p_rows)
            concept_rows.extend(c_rows)
            if head is not None:
                heads[f"fold_{part.fold}_seed_{part.seed}"] = head

        run_dir = self.run_dir
        write_oof_probs(prob_rows, classes, run_dir / f"{model_name}_oof_probs.csv")
        if concept_rows:
            schema = "co_true" if kind == "co_true" else "cbm"
            write_oof_concepts(concept_rows, concepts, schema, run_dir / f"{model_name}_oof_concepts.csv")
        if heads:
            write_head_weights(heads, run_dir / f"{model_name}_head_weights.json")

        completed = [f"fold{p.fold}_seed{p.seed}" for p in parts]
        expected = None
        if expected_folds is not None and expected_seeds is not None:
            expected = [f"fold{int(f.fold_id)}_seed{int(s)}" for f in expected_folds for s in expected_seeds]
        missing = sorted(set(expected or []) - set(completed))
        status = {
            "model": model_name,
            "n_parts_expected": len(expected) if expected is not None else None,
            "n_parts_completed": len(completed),
            "completed": sorted(completed),
            "missing": missing,
            "complete": (not missing) if expected is not None else True,
            "oof_probs_csv": str(run_dir / f"{model_name}_oof_probs.csv"),
            "schema_concepts": schema if concept_rows else None,
        }
        atomic_write_json(status, run_dir / "oof_status" / f"{model_name}.json")
        self._merge_training_meta(model_name, parts, classes, concepts)

        df = pd.DataFrame(prob_rows)
        seed0 = df[(df["seed"] == 0) & (df["moa"] != DMSO)]
        mf1 = None
        if len(seed0):
            probs = seed0[[f"p_{c}" for c in classes]].to_numpy()
            y = seed0["y_true_idx"].to_numpy()
            mf1 = macro_f1_from_probs(
                probs, y, self.table.dmso_index,
                list(range(len(classes) - 1)) if self.table.dmso_index is not None else list(range(len(classes))),
            )
        if self.wb is not None and getattr(self.wb, "enabled", False):
            summary: dict[str, float] = {}
            if mf1 is not None:
                summary[f"{model_name}/oof_macro_f1_12_seed0"] = mf1
            per_seed: dict[int, float] = {}
            for seed in sorted({int(s) for s in df["seed"]} if len(df) else set()):
                sub = df[(df["seed"] == seed) & (df["moa"] != DMSO)]
                if not len(sub):
                    continue
                seed_mf1 = macro_f1_from_probs(
                    sub[[f"p_{c}" for c in classes]].to_numpy(), sub["y_true_idx"].to_numpy(),
                    self.table.dmso_index,
                    list(range(len(classes) - 1)) if self.table.dmso_index is not None else list(range(len(classes))),
                )
                per_seed[seed] = seed_mf1
                summary[f"{model_name}/oof_macro_f1_12_seed{seed}"] = seed_mf1
            if per_seed:
                vals = np.asarray(list(per_seed.values()), dtype=float)
                summary[f"{model_name}/oof_macro_f1_12_seed_mean"] = float(vals.mean())
                summary[f"{model_name}/oof_macro_f1_12_seed_sd"] = float(vals.std(ddof=0))
            summary[f"{model_name}/complete"] = float(not missing)
            summary[f"{model_name}/n_parts_completed"] = float(len(completed))
            self.wb.summary(summary)
            self.wb.log_artifact(run_dir / f"{model_name}_oof_probs.csv", f"{model_name}-oof", "dataset")
        if mf1 is not None:
            msg = f"[{model_name}] seed0 pooled macro-F1(12) = {mf1:.4f}  ({len(seed0)} treated wells)"
            if missing:
                msg += f"  [PARTIAL: {len(completed)}/{len(expected)} parts; missing {len(missing)}]"
            print(msg, flush=True)
        if missing:
            print(f"[{model_name}] missing (fold, seed) runs: {missing}", flush=True)

    def _merge_training_meta(self, model_name: str, parts: list[FoldPart], classes: list[str], concepts: list[str]) -> None:
        path = self.run_dir / "model_training_meta.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        meta.setdefault("mode", self.split_cfg.get("name", "primary"))
        meta.setdefault("models", [])
        if model_name not in meta["models"]:
            meta["models"].append(model_name)
        meta["seeds"] = sorted({int(p.seed) for p in parts})
        meta["classes13"] = classes
        meta["DMSO_index"] = self.table.dmso_index
        meta["feature_input"] = f"{len(self.table.feature_cols)} features"
        meta["concepts"] = concepts
        meta["max_epochs"] = int(self.train_cfg.get("max_epochs", 200))
        meta["patience"] = int(self.train_cfg.get("patience", 25))
        per_fold = meta.setdefault("per_fold", {})
        per_fold.setdefault(model_name, {})
        for part in parts:
            per_fold[model_name][f"fold_{part.fold}_seed_{part.seed}"] = part.meta
        path.write_text(json.dumps(meta, indent=2, default=str))


def _save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def _trace_value(trace: list[dict] | None, epoch: int, key: str) -> float:
    """Value of ``key`` in the trace record for ``epoch`` (NaN when absent)."""
    for rec in trace or []:
        if int(rec.get("epoch", -1)) == int(epoch) and key in rec:
            try:
                return float(rec[key])
            except (TypeError, ValueError):
                return float("nan")
    return float("nan")


def _z_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mean) / sd
    q10 = np.percentile(Z, 10, axis=0)
    q90 = np.percentile(Z, 90, axis=0)
    return mean, sd, q10, q90


def _predict_concepts(model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    net = _net(model)
    net.eval()
    with torch.no_grad():
        return net.concepts(torch.as_tensor(X, dtype=torch.float32, device=device)).cpu().numpy()
