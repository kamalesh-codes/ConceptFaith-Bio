# ConceptFaith-Bio

Perturbation-grounded faithfulness audit of concept explanations for mechanism-of-action (MoA) prediction on **BBBC021** Cell Painting images. This repository contains the complete, portable PyTorch/Hydra codebase for:

- **Profile-level models** on the 632-well mean-profile table: `BB-LR`, `BB-MLP`, `CO-TRUE`, `vCBM`, `mCBM`, `IB-CBM`, leave-one-compound-out (LOCO), the pre-registered section-8 ablations, and H1 concept-leakage / residual-probe audits.
- **Image-level BB-CNN** (ResNet-18, 3-channel 224×224 fields, 13 classes): DDP training with AMP and checkpoint/resume, well-level OOF pooling, stain/illumination robustness evaluation, and qualitative Grad-CAM panels.
- **Resumable, session-friendly workflows** for both local machines and Kaggle sessions (selected folds/seeds, per-part OOF artifacts, completion markers, partial image-cache preparation, final aggregation with missing-run reports).

All outputs preserve the frozen conventions of the existing pipeline (`classes13`, 13-class OOF CSVs, concept OOF schemas, and `coef`/`intercept` head-weight JSON).

**Audit status (protocols v1.0–v3.0, complete 2026-12-27).** The paper audits concept explanations for MoA prediction on the compound-grouped BBBC021 primary split (302 treated wells, 38 compounds, 12 MoA classes) and adds two pre-registered arms: a **concept-leakage-reducing variant (PG-CBM)** — a training-objective change to the `vCBM` architecture (class-mean residual label-dependence penalty + cross-compound MoA supervised-contrastive loss; frozen `λ_ld = 1.0`, `λ_sc = 0.1`) — and a **non-dose replication on JUMP-MOA** (`cpg0002-jump-scope`, one plate, 43 MoA classes, single 3 µM dose). New with v1.1–v2.2:

- **Λ**, the primary concept-leakage metric (cross-fitted multinomial-LR probe on out-of-fold residuals → macro-AUROC, label-permutation null ≥ 1,000, compound-cluster bootstrap 10,000), plus S1/S2 diagnostics and a fixed-probe bootstrap check (D1).
- **Ablation matrix** of the PG-CBM losses (λ_ld = 0, λ_sc = 0, HSIC label dependence, shuffled supervised contrastive) and two downstream-validity arms (held-out-MoA, leave-one-compound-out).
- **JUMP-MOA replication** (primary leave-one-compound-out, descriptive well-level random arm, four secondary concept-condition sets).
- **Image-embedding replication (protocol v3.0, pre-registered 2026-12-26):** the same Λ audit on frozen BBBC021 field embeddings (Zenodo 10.5281/zenodo.24653768, CC-BY-NC-4.0; well input = unweighted mean over the well's 4 fields; training-fold PCA-128 before the encoder) across five backbones — `dinov2_b_perchannel`, `dinov3_b_perchannel`, `dinov2_b_rgb`, `resnet50_in1k_rgb`, `celldino_cp_native`. The joint bottleneck (`EB-CBM`) shows concept leakage in all five (Λ 0.6417–0.7311 vs. null q95 0.5062–0.5095, p_perm = 0.000999, BH q 0.000999) and the two-stage arm (`EB-mCBM`) does not (0.3232–0.3569, p_perm = 1.0); paired ΔΛ CI upper < 0 in all five.
- **Reporting checklist v1.1** for concept explanations in bioimaging (`experiments/reporting-checklist.md` when the audit tree is present; it is not part of this code release).

Key reported results, in one line each: `vCBM` shows detectable concept leakage (Λ 0.7660 vs. permutation-null 95th percentile 0.5042, p_perm = 0.000999), PG-CBM removes it on Λ (0.3499, p_perm = 1.0; paired ΔΛ −0.4160 [−0.3511, −0.1480]) while its accuracy non-inferiority margin (−0.03) was narrowly missed (Δ macro-F1 +0.0023 [−0.0319, +0.0486]); the S2 quadratic statistic disagrees (positive for every variant), so "concept leakage eliminated" is **not** claimed. The held-out-MoA and leave-one-compound-out non-inferiority tests were not met, and the JUMP-MOA primary leave-one-compound-out replication was **not supported** (near-chance accuracy 0.052/0.033 vs. 1/43 = 0.0233; the descriptive well-level random arm reproduces the direction). All tables are in `draft/paper.md` (Tables 1–21) with sources in `experiments/RESULTS.md` §11; summary notes live in `draft/paper_revision_notes.md`.

---

## Repository layout

```
configs/                 Hydra config tree (base + data/model/split/train/preprocess/wandb/experiment)
src/conceptfaith/
  config.py              portable repo-root / path resolution and protected-directory guards
  constants.py           frozen classes13, 14 concepts, reduced8 concepts
  data/                  profile table, splits, preprocessing, image cache, BBBC021 preparation
  models/                profile models (MLP, CBM encoder, IB-CBM, CO-MLP) and ResNet-18 BB-CNN
  training/              loops, checkpoints, part store, profile runner, CNN loop/runner
  eval/                  metrics, bootstrap CIs, OOF/head-weight writers and readers
  audit/                 H1 delta_leak + residual probe, section-8 ablations, robustness
  explain/               Grad-CAM
  cli/                   train/eval/audit/ablation/prepare/gradcam/aggregate entry points
tests/                   CPU-only unittest suite (synthetic data, no real images/training required)
requirements.txt         runtime pins
pyproject.toml           package metadata and console-script entry points
experiments/             only the three small derived input tables:
  concept-bank.csv         14 concepts -> CellProfiler features, expected MoA links
  concept-features.csv     632 wells x 14 concept values
  splits/wells_632_metadata.csv  labels, compounds, doses, split fold columns
scripts/                 audit analysis and release scripts (profile models, Λ/S2 metrics,
  bbbc021_image_urls.txt   residual probe, ablations, held-out-MoA, LOCO, JUMP-MOA, figures) and
                           the 55 public BBBC021 plate ZIP URLs
kaggle/                  Kaggle kernel sources for the recorded method/replication runs
                         (lambda_metric, lambda_fixedprobe, pgcbm_*, loco_*, jump_moa, bbcnn)
```

Not in the repository (recreate or download): the BBBC021 images and MoA metadata
(`conceptfaith.cli.fetch_inputs`), the per-well mean profile table (`fetch_inputs`),
and all analysis outputs (OOF CSVs, checkpoints, metrics, figures) under
`experiments/`, `notes/`, `draft/` — see `.gitignore`.

User-owned `results/`, `sources/`, `draft/`, `notes/` and the verified artifacts under `experiments/runs/` are **never written** by this package. The default output root is `outputs/` (gitignored); writing under `experiments/runs/` requires an explicit `paths.allow_experiments_runs=true`.

The existing `scripts/` directory is left untouched. The new code reuses the same input tables, splits and output schemas so the existing evaluation/figure scripts can consume new outputs.

---

## Install

Local:

```bash
python -m pip install -r requirements.txt
# optional editable install (provides `conceptfaith-*` console commands):
python -m pip install -e . --no-deps
```

Without installing, run modules from the repository root with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m conceptfaith.cli.train_profile --cfg job
```

On Kaggle, `torch`/`torchvision` are preinstalled; install the other requirements and run from the notebook with the repository root on `PYTHONPATH` (e.g. `sys.path.insert(0, "/kaggle/working/paper/src")` or `pip install -e . --no-deps`).

`tifffile` is only imported lazily when preparing the image cache; profile-only runs and the CPU test suite do not require it.

---

## Portable paths and configuration

Every CLI uses Hydra. Paths are resolved with no hardcoded repository location:

| Setting | Config key | Environment fallback | Default |
|---|---|---|---|
| repo root | `paths.root` | `CONCEPTFAITH_ROOT` | package/repo location or cwd containing `configs/` |
| downloaded inputs | `paths.data_root` | `CONCEPTFAITH_DATA` | `<root>/sources/downloads/data` |
| experiments inputs | `paths.experiments_dir` | `CONCEPTFAITH_EXPERIMENTS` | `<root>/experiments` |
| run outputs | `paths.output_root` | `CONCEPTFAITH_OUTPUTS` | `<root>/outputs` |
| run subdirectory | `paths.run_name` | — | set per experiment config (`primary`, `random`, `plate`, `loco`, `ablations`, `prepare`) |
| image cache | `data.cache_dir` | `CONCEPTFAITH_IMAGE_CACHE` | auto-discovered; see image cache section |
| config tree | — | `CONCEPTFAITH_CONFIGS` | `<root>/configs` |

Hydra usage on every command:

```bash
python -m conceptfaith.cli.<command> --config-name experiment/<name> --cfg job   # print resolved config
python -m conceptfaith.cli.<command> --set paths.output_root=/path/to/outputs
python -m conceptfaith.cli.<command> --set wandb=offline         # or: --set wandb=online|disabled
```

Available experiment configs:

| Config | Purpose | Default run dir |
|---|---|---|
| `experiment/train_profile_primary` | profile models, compound-grouped primary split | `outputs/primary` |
| `experiment/train_profile_random` | random well-split control (data-leakage) | `outputs/random` |
| `experiment/train_profile_plate` | plate-grouped split (13 classes in test) | `outputs/plate` |
| `experiment/train_profile_loco` | leave-one-compound-out over 38 compounds | `outputs/loco` |
| `experiment/ablations` | section-8 ablations | `outputs/ablations/<variant>` |
| `experiment/audit_h1` | H1 delta_leak + residual probe | `outputs/primary` (reads training outputs) |
| `experiment/eval_profile` | pooled OOF metrics | `outputs/primary` (reads OOF CSV) |
| `experiment/prepare_bbbc021` | build 224×224 image cache | `outputs/prepare` |
| `experiment/train_bbcnn_primary` / `_random` / `_plate` | BB-CNN training | `outputs/<mode>` |
| `experiment/eval_bbcnn_robustness` | BB-CNN robustness conditions | `outputs/primary/robustness` |
| `experiment/gradcam_bbcnn` | Grad-CAM panels | `outputs/primary/gradcam` |

---

## Profile pipeline (632 wells, 517 CellProfiler features, 14 concepts, 13 classes)

### Inputs

Expected by default under `paths.data_root` / `paths.experiments_dir` (all configurable via `data.profile.*`):

- `sources/downloads/data/bbbc021_per_well_mean.csv.gz` (516 per-well mean CellProfiler features — download with `conceptfaith.cli.fetch_inputs`)
- `experiments/splits/wells_632_metadata.csv` (labels, compounds, doses, fold columns — **shipped in this repository**)
- `experiments/concept-features.csv` (14 concept values per well — **shipped in this repository**)
- `experiments/concept-bank.csv` (concept definitions — shipped in this repository, documentation only)

`cell_density_feature` is appended (`data.add_cell_density=true`) giving 517 inputs.

### Train models

```bash
export PYTHONPATH=src
# all six models on all 4 folds x 5 seeds (BB-LR and linear CO-TRUE use seed 0)
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary

# one model, selected folds/seeds (e.g. one Kaggle session)
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary \
    --models IB-CBM --fold 0,1 --seed 0,1,2

# other splits
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_random
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_plate
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_loco --models vCBM
```

- Model settings live in `configs/model/*.yaml`; `IB-CBM` selects `beta` from `{1e-4, 1e-3, 1e-2, 1e-1}` by inner 3-fold compound-grouped CV per `(fold, seed)`.
- Preprocessing is train-fold only: 1st/99th winsorization then z-scoring (`configs/preprocess/default.yaml`; `none` removes winsorization).
- Each `(fold, seed)` is cached under `parts/<model>/`; reruns skip cached runs and **merge all available parts** into the final artifacts. `--fold/--seed` select what to compute in this invocation; the full grid is still used to report missing runs.
- Completion markers: `completed/<model>_fold{f}_seed{s}.json`; status: `oof_status/<model>.json` with `completed`, `missing`, `complete`.

### Outputs (frozen schema)

Under `paths.run_dir`:

- `<model>_oof_probs.csv` — columns `plate, well, compound, concentration, treatment_id, moa, fold, seed, y_true_idx, y_true_label, pred_idx_13, pred_label_13, pred_label_12, p_<class13...>` with `classes13` = 12 sorted MoA classes followed by `DMSO`.
- `<model>_oof_concepts.csv` — `co_true` schema for `CO-TRUE` (`z_true_*`, `train_mean_z_true_*`, ...) or CBM schema (`c_hat_*`, `z_hat_*`, `z_true_*`, `train_mean_c_hat_*`, ...) for `vCBM`, `mCBM`, `IB-CBM`.
- `<model>_head_weights.json` — keyed `fold_{f}_seed_{s}`, with `classes13`, `concepts`, `coef` (13×14 on standardized concepts), `intercept`, `seed`, `fold`, `head_type`.
- `model_training_meta.json`, `oof_parts/<model>/`, `head_weights_parts/<model>/`.

The downstream convention is unchanged: `coef` is on standardized `c_hat` (`z_hat=(c_hat-mean_c_hat)/sd_c_hat`, `W_row=coef*sd`, `b_row=intercept+coef@mu`); `CO-TRUE` head coefficients are directly on `z_true`.

### Reproduction of the frozen runs

The package is a reimplementation of the original analysis scripts (`scripts/run_profile_models.py`), so two fidelity rules were pinned to make the historical numbers reproducible:

1. **Hyper-parameter selection (`select_C`, `select_C_from_arrays`)** uses the frozen scoring rule: argmax over all 13 columns (DMSO predictions are *not* masked) and macro-F1 over the 12 MoA labels; class weights are recomputed on each inner-training fold.
2. **Early stopping** for `vCBM` / `BB-MLP` uses the class-weighted validation loss (`CE + concept_weight · MSE` for `vCBM`, `CE` for `BB-MLP`), and for the `mCBM` stage-1 encoder the validation concept MSE — same as the frozen loop.

Checked on the real primary split (`experiments/splits/wells_632_metadata.csv`, 4 folds, seed 0, 302 treated wells):

| Model | Frozen seed-0 pooled macro-F1 (12) | This package |
|---|---|---|
| `BB-LR` | 0.8444 | **0.8444** (identical) |
| `CO-TRUE` | 0.7612 | **0.7612** (identical) |

Both are deterministic (L2 logistic regression on fixed features), so agreement is exact. The stochastic neural models (`BB-MLP`, `vCBM`, `mCBM`, `IB-CBM`) cannot reproduce bit-for-bit: the frozen loop seeded the global RNG *after* constructing the network, so its initialisation depended on run order. They are therefore comparable to the frozen runs up to seed-to-seed variability; the frozen 5-seed summaries remain the canonical numbers for the existing models, and the same package is used for all new components (`IB-CBM`, LOCO, ablations, H1 re-runs, `BB-CNN`).

### Pooled evaluation

```bash
python -m conceptfaith.cli.eval_profile --config-name experiment/eval_profile \
    --models IB-CBM,vCBM,mCBM,CO-TRUE --n-boot 10000
# or point at another run dir relative to output_root:
python -m conceptfaith.cli.eval_profile --config-name experiment/eval_profile --run-dir random
```

Writes `model_metrics.json` and `model_summary.csv` (`pooled_seed0_treated`, `pooled_seed0_all13`, bootstrap CIs etc.) in the existing evaluation format.

### H1 audits

```bash
# per-seed Delta_leak + early-stopped multi-seed residual probe (cached/resumable)
python -m conceptfaith.cli.audit_h1 --config-name experiment/audit_h1 \
    --models vCBM,mCBM --seeds 0,1,2 --n-perm 1000

# only Delta_leak
python -m conceptfaith.cli.audit_h1 --config-name experiment/audit_h1 --skip-probe
```

Writes `h1_delta_leak_by_seed.csv/.json`, `h1_residual_probe.json`, and cached inner residuals/permutation progress under `residual_probe/<model>/`. `Delta_leak` uses paired compound-cluster bootstrap; the residual probe early-stops on a compound-disjoint holdout inside the inner training set, averages residuals over available seeds, and resumes from cached inner residuals and `null_progress.npz`.

### Section-8 ablations

Variants: `baseline`, `reduced8`, `loco_concept_<concept>` (14), `class_weight_off`, `winsor_none`, `clip_5sd`, `no_dmso`, `no_density_contact`, `head_mlp`.

```bash
python -m conceptfaith.cli.run_ablations --config-name experiment/ablations --list

# selected variants / folds / seeds, resumable
python -m conceptfaith.cli.run_ablations --config-name experiment/ablations \
    --variants reduced8,loco_concept_nuclear_area --models CO-TRUE --fold 0,1 --seed 0,1,2

# everything
python -m conceptfaith.cli.run_ablations --config-name experiment/ablations --models CO-TRUE,IB-CBM
```

Each variant writes to `outputs/ablations/<variant>/` using the same part cache/status mechanics; the combined summary is `outputs/ablations/ablation_summary.csv`.

---

## Image cache preparation (BBBC021 plate ZIPs)

`prepare_bbbc021` streams the 55 plate ZIPs one at a time, extracts only the 2,528 fields (632 labelled wells × 4 sites), resizes each DAPI/Tubulin/Actin channel to 224×224 bilinear uint16 and writes:

- `fields_224_uint16.npy` — `(2528, 3, 224, 224)` uint16, channel order `[DAPI, Tubulin, Actin]`
- `fields_manifest.csv` — one row per field with labels, fold columns, site, cache index and source filenames
- `preprocessing_metadata.json` — recipe/counts and completion status (`complete`, `missing_plates`, ...)
- `completed_plates.json` — per-plate completion record used for resume

Peak disk use is one plate ZIP plus the ~0.76 GB cache (not all ~41 GB of ZIPs).

```bash
# process at most 10 not-yet-completed plates this session (downloads or uses local ZIPs)
python -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 \
    --cache-dir outputs/image_cache --max-plates 10

# name specific plates
python -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 \
    --plates Week10_40111,Week10_40115

# re-run to resume; completed plates are skipped unless --force
python -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 \
    --cache-dir outputs/image_cache
```


A plate source can be either a ZIP archive (`BBBC021_v1_images_<plate>.zip`, downloaded or attached) **or an already-extracted TIFF directory** — e.g. the public Kaggle dataset `stanleyhua/bbbc021`, which mirrors the 55 archives as `BBBC021_v1_images_<plate>/<plate>/*.tif` with the same 39,600 file names as `BBBC021_v1_image.csv`. Both are found automatically under `data.zips_search_roots` and `/kaggle/input/**`.

A partial cache is explicitly marked `complete: false`; training and evaluation refuse to start until all 55 plates are complete. `--force` re-extracts selected plates.

Options: `data.download=true|false`, `data.delete_zips=true|false` (per-plate deletion; archives under `/kaggle/input` are never deleted), `data.zips_dir`, `data.zips_search_roots` (read-only search roots for attached ZIP datasets or extracted TIFF trees), `data.image_csv`, `data.wells_csv`, `data.urls_file`, `data.max_plates`, `data.plates`.

### Kaggle: no download needed

Attach the public dataset `stanleyhua/bbbc021` (47 GB, read-only) to the notebook and prepare the cache straight into `/kaggle/working/image_cache`:

```bash
python -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 \
    --cache-dir /kaggle/working/image_cache \
    --set data.download=false --set data.zips_search_roots=[/kaggle/input/bbbc021]
```

`zips_search_roots` may be omitted when the dataset is attached at the default `/kaggle/input/<dataset>` path (auto-discovery), but passing it is deterministic. Re-run with the same `--cache-dir` to resume; then upload the three cache files as a private dataset for the training notebooks.

### Image cache auto-discovery (Kaggle-attached datasets)

When reading an existing cache (BB-CNN training, robustness, Grad-CAM), the cache directory is resolved in this order:

1. `CONCEPTFAITH_IMAGE_CACHE` environment variable,
2. `data.cache_dir` from config (relative to repo root),
3. `<data_root>/image_cache`,
4. if none contain `fields_224_uint16.npy` + `fields_manifest.csv`, a read-only search under `/kaggle/input/**` (or `data.kaggle_input_root` / `CONCEPTFAITH_KAGGLE_INPUT`).

Writes to `/kaggle/input` are refused; preparation requires a writable `--cache-dir` such as `/kaggle/working/image_cache`.

---

## Image-level BB-CNN pipeline

### Train (DDP on 2×T4, single GPU, or CPU)

```bash
# 2 × T4 on Kaggle, one or more folds/seeds per session
torchrun --standalone --nproc_per_node=2 -m conceptfaith.cli.train_bbcnn \
    --config-name experiment/train_bbcnn_primary --fold 0,1 --seed 0

# single GPU / CPU (same CLI without torchrun)
python -m conceptfaith.cli.train_bbcnn --config-name experiment/train_bbcnn_primary \
    --fold 0 --seed 0 --set train.device=cpu --set train.batch_size=16 --set train.max_epochs=2
```

- Model: torchvision ResNet-18 (ImageNet-pretrained by default, random init fallback with warning), fresh 13-class head, class-weighted cross-entropy, flips + 90° rotations on training fields only.
- Per-fold channel normalization statistics are computed on the training-fold fields (frozen in config/checkpoints).
- Two-phase protocol per `(fold, seed)`: Phase 1 early-stops on a compound-disjoint inner validation split; Phase 2 refits on all outer-training wells for the best epoch. Checkpoints and RNG/optimizer/scaler state are saved every epoch under `checkpoints/BB-CNN/fold{f}_seed{s}_last.pt`; interrupted epochs resume automatically.
- Test fields are evaluated with DDP sharding; per-well logits are the mean of the four field logits.
- Completed `(fold, seed)` runs are stored under `parts/BB-CNN/` and skipped on resume. Per-part OOF CSVs go to `oof_parts/BB-CNN/fold{f}_seed{s}_oof_probs.csv`; final `BB-CNN_oof_probs.csv`, `completed/BB-CNN_fold{f}_seed{s}.json`, `oof_status/BB-CNN.json` (expected/completed/missing), `model_training_meta.json`, `norm_stats/fold{f}.json`.
- Primary/random splits are DMSO train-only (12-class evaluation over treated wells); plate split evaluates all 13 classes.

### Aggregate / evaluate / resume across sessions

```bash
# rebuild final OOF/head/concept files from all completed parts and report missing runs
python -m conceptfaith.cli.aggregate --config-name experiment/train_profile_primary
python -m conceptfaith.cli.aggregate --config-name experiment/train_bbcnn_primary

# optional pooled metric evaluation (seed 0) after aggregation
python -m conceptfaith.cli.aggregate --config-name experiment/train_bbcnn_primary --evaluate
```

`aggregate` merges `oof_parts/<model>/fold*_seed*_oof_probs.csv` (and concept/head parts when present) sorted by `(fold, seed)`, writes `oof_status/<model>.json` and `aggregate_report.json`, and prints missing grid entries. It is idempotent and never appends duplicate rows.

### Robustness evaluation (H5)

```bash
python -m conceptfaith.cli.eval_bbcnn_robustness --config-name experiment/eval_bbcnn_robustness \
    --fold 0,1 --seed 0 --n-boot 2000 --conditions clean,jitter,illumination,both
```

Conditions follow the pre-registered perturbations: per-channel multiplicative log-uniform jitter in `[0.85, 1.15]` (5 draws), additive linear horizontal illumination gradient spanning 20% of each channel's training p99−p01 range (mean-centred), both combined, and clean. The frozen checkpoint and its training-fold stats are used; no tuning on perturbed data. Writes `robustness/robustness_metrics.json` and `robustness/robustness_summary.csv` with compound-cluster bootstrap 95% CIs and draw-to-draw SD. Note each fold/seed checkpoint is evaluated with its own frozen fold-specific normalization stats.

### Grad-CAM panels

```bash
python -m conceptfaith.cli.gradcam_bbcnn --config-name experiment/gradcam_bbcnn \
    --fold 0 --seed 0 --n-per-class 2
```

Uses the last convolutional block (`layer4[-1].conv2`) of ResNet-18, generates deterministic per-class test-well panels (DAPI, Tubulin, Actin, Grad-CAM, overlay) under `outputs/primary/gradcam/panels/` and an index CSV `gradcam_index.csv`. Grad-CAM is for qualitative figures only (not a concept explanation).

---

## Weights & Biases

W&B is off by default (`configs/experiment/*` select `wandb=disabled`). Enable with config group or environment:

```bash
export WANDB_API_KEY=...          # never commit
export WANDB_PROJECT=conceptfaith-bio
export WANDB_ENTITY=...           # optional
export WANDB_MODE=offline         # or online

python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary --set wandb=offline
# or online
python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary --set wandb=online
```

Rank 0 only initialises `wandb.init`, logs the resolved config, per-epoch metrics, final OOF summary, and artifacts (OOF/robustness/Grad-CAM index), and calls `finish()` cleanly. Credentials are read only from the environment (`WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_MODE`, `WANDB_ENTITY`); `wandb.mode`/`enabled` come from the selected `configs/wandb/*` group.

---

## Kaggle workflow (2×T4, 12-hour sessions)

1. **Dependencies**: `pip install -r requirements.txt` (keeps preinstalled CUDA torch if it satisfies pins); make the repo importable (`PYTHONPATH=/kaggle/working/paper/src` or `pip install -e . --no-deps`).
1b. **Public input tables** (internet enabled): download the two public BBBC021 CSVs and the Ljosa profile table into `sources/downloads/data/`:

   ```bash
   python -m conceptfaith.cli.fetch_inputs --config-name experiment/train_profile_primary
   ```

   It fetches `BBBC021_v1_image.csv` (13,200 rows), `BBBC021_v1_moa.csv` (104 rows) and `bbbc021_per_well_mean.csv.gz` (632 rows × 518 cols), verifies row/column counts and writes `fetch_inputs_report.json` (with sha256). The derived tables the profile pipeline needs — `experiments/splits/wells_632_metadata.csv`, `experiments/concept-features.csv` and `experiments/concept-bank.csv` — are not public downloads and are **shipped in this repository**; `fetch_inputs` only checks that they are present and exits non-zero listing any that are missing.
2. **Data inputs**: uploaded read-only private Kaggle datasets can hold:
   - the BBBC021 plate ZIPs (found under `/kaggle/input/**` via `data.zips_search_roots` / automatic `/kaggle/input` search), and/or
   - an already-prepared image cache (`fields_224_uint16.npy` + `fields_manifest.csv` + optional `preprocessing_metadata.json`), auto-discovered under `/kaggle/input/**`.
   Configure paths with `--set paths.data_root=...`, `paths.experiments_dir=...`, or `CONCEPTFAITH_*` env vars.
3. **Outputs**: write all outputs/checkpoints/caches inside `/kaggle/working/...` via `--set paths.output_root=/kaggle/working/outputs`. **`/kaggle/working` is session-local**: it disappears unless you use *Save Version* or upload the results/cache as a private Kaggle Dataset. Persist after each session (e.g. zip `/kaggle/working/outputs` and save version / upload dataset).
4. **Prepare images in bounded chunks**:

   ```bash
   python -m conceptfaith.cli.prepare_bbbc021 --config-name experiment/prepare_bbbc021 \
       --cache-dir /kaggle/working/image_cache --max-plates 10
   ```

   Re-run in the next session with the same cache dir to resume (`completed_plates.json`); no need to hold all ZIPs or all 45 GB at once. For a private Kaggle cache dataset, prepare locally/in chunks, upload the three cache files, and attach them read-only — training auto-discovers them under `/kaggle/input/**`.
5. **Profile training in chunks**:

   ```bash
   python -m conceptfaith.cli.train_profile --config-name experiment/train_profile_primary \
       --set paths.output_root=/kaggle/working/outputs --models IB-CBM --fold 0,1 --seed 0,1
   ```

   Completed `(fold, seed)` parts are skipped via `parts/` + `completed/` markers; final outputs/status are rebuilt from all available parts. Keep the output directory persisted between sessions (Save Version or dataset upload/download).
6. **BB-CNN training on 2×T4** (one or two `(fold, seed)` per session; epoch-level resume is safe if time runs out):

   ```bash
   torchrun --standalone --nproc_per_node=2 -m conceptfaith.cli.train_bbcnn \
       --config-name experiment/train_bbcnn_primary \
       --set paths.output_root=/kaggle/working/outputs \
       --set data.cache_dir=/kaggle/working/image_cache \
       --fold 0 --seed 0
   ```

   Resume same command; cached completed `(fold, seed)` runs are skipped and interrupted checkpoints continue from `checkpoints/BB-CNN/fold{f}_seed{s}_last.pt`.
7. **Final aggregation** at any point (also after all sessions): `python -m conceptfaith.cli.aggregate --config-name experiment/train_bbcnn_primary --set paths.output_root=/kaggle/working/outputs` prints missing `(fold, seed)` runs and writes `aggregate_report.json`.

---

## Tests

CPU-only, synthetic/small data, no real images or pretrained weights required:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# or with pytest if installed:
PYTHONPATH=src pytest -q tests
```

Coverage includes:

- Hydra config composition and `--cfg job` for every CLI/experiment config; protected-path guards.
- Partial BBBC021 cache preparation, resume, verification, Kaggle auto-discovery and read-only guard; cache manifest/dataset shapes; normalization.
- BB-CNN forward/backward on `2×3×224×224`, well-logit aggregation, augmentation invariance, robustness perturbations, Grad-CAM on a tiny model.
- IB-CBM one-batch forward/backward (CE + concept MSE + β·KL), other profile model shapes.
- OOF/head-weight schemas and `classes13` order.
- Part-store checkpoint resume/RNG restoration and OOF aggregation with missing-run reporting.

Run `python -m compileall -q src/conceptfaith tests` to syntax-check all files.

---

## Limitations / not implemented

- **Nanda et al. 824-image, 10-class split** is not implemented as a training mode; the primary analysis uses the frozen 632-well splits (`wells_632_metadata.csv`). The existing `experiments/nanda/` metadata is untouched.
- **TCAV / post-hoc VLM concept bank** is not implemented; the audited explainers are the profile models (`BB-LR`, `BB-MLP`, `CO-TRUE`, `vCBM`, `mCBM`, and — from protocol v2.0 — `PG-CBM`) and image-level `BB-CNN` with Grad-CAM for qualitative figures.
- **Not run in the final audit:** `IB-CBM`, `BB-CNN` + Grad-CAM and all image-level splits/jitter/link concordance (no local TIFFs; ~41 GB), most section-8 ablations, and the Nanda-split comparability arm. These are listed as limitations in `draft/paper.md` §7 and `experiments/protocol.md` §12.
- **Evaluation scope:** all reported numbers are computed on the frozen BBBC021 primary split and, for the replication arm, one JUMP-MOA plate at a single dose; the JUMP-MOA primary leave-one-compound-out arm is near chance, so its contrast is uninformative and the descriptive well-level random arm is not a generalization estimate.
- No expert user study, generative counterfactuals, multi-dataset benchmark, or SAE pipeline (out of scope).
- **Image-embedding replication (protocol v3.0) is Λ-only:** no H2/H3/H4, no dose axis, no concept-embedding PG-CBM arm, no fixed-probe D1 diagnostic; one cell line, one assay, one 14-concept bank; the bottleneck is a training-fold PCA-128 on frozen embeddings, so the measured concept leakage is leakage through the 14-concept code of an embedding-input model, not through pixels. The embeddings are CC-BY-NC-4.0 (non-commercial) and are not redistributed; only derived metrics are recorded. Kernel specs are in `kaggle/emb-*/`; the local primary-backbone run is kept as a replication check next to the Kaggle run.
- Full 4-fold × 5-seed training requires real data and GPU/time; validation in this repository is CPU-only (unit tests on synthetic data plus a real-data reproduction check of `BB-LR`/`CO-TRUE` as described above). The recorded runs were executed as Kaggle kernels (`kaggle/`).
- `DDIM`/SAM optimizers are not used; training follows the pre-registered AdamW/early-stopping protocol in `experiments/protocol.md`.
- **Figures** `experiments/figures/fig7_pgcbm_concept_leakage.png` and `fig8_biology_arms.png` are produced by `scripts/build_pgcbm_figures.py`, and `experiments/figures/fig9_embedding_replication.png` by `scripts/build_fig9_embedding_replication.py`, from the recorded JSON outputs; `scripts/export_method_tables.py` exports Tables 12–21 as CSV/Markdown, and `scripts/build_paper_bib.py` builds the 34-entry submission bibliography from `refs.bib`.
