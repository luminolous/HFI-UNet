# CHANGELOG

## Refactor: Notebook-First Pipeline + Resume

### Entry point change

- New primary entry point: `notebooks/run_experiments.ipynb`. One cell per
  scenario calls `run_scenario(load_scenario_config(path))` directly in the
  kernel process. Pattern mirrors `BioNER-DS/notebooks/run_experiments.ipynb`.
- `python run.py --config ...` CLI retained for headless / SSH / background runs.
- Deleted `scripts/run_experiment{1..4}.sh` and `scripts/generate_notebooks.py`
  (stale skeleton generator). The whole `scripts/` directory was removed.
- Deleted result-reading notebooks `notebooks/05..08`. Their content (plots,
  tables, training curves) is merged into the single `run_experiments.ipynb`.

### Resume-from-checkpoint

- `run_scenario(cfg, resume=True)` now skips any (experiment, seed) where both
  `seed_<N>/best.pth` and `seed_<N>/test_metrics.json` exist on disk. The
  cached metrics are loaded so the cross-seed aggregation is still complete.
- Delete a seed folder to force a rerun. Resume is on by default.

### Cross-scenario aggregator

- New: `src.training.aggregate_all_scenarios(outputs_root='outputs')` returns
  a markdown string with one table per scenario summary. Rendered inline in
  the notebook via `IPython.display.Markdown(...)`.

### Config slimming

- Scenario YAMLs (`configs/experiment_*.yaml`) now contain only deltas from
  `configs/default.yaml`. The `base:` block is empty or near-empty in each;
  per-experiment `overrides:` contain only what truly differs.

### Public API

- `src.training` now exports `run_scenario` and `aggregate_all_scenarios`.
- Notebook imports: `from src.training import run_scenario, aggregate_all_scenarios`.

---

## Refactor: Pipeline Overhaul (Parts A-D)

### Bug Fixes

**A1 (Critical) - SDF sign bug in `instance_mask_to_sdf`**
- File: `src/data/sdf_generation.py`
- Bug: `combined += sdf_i` (sum) caused interior pixels to accumulate positive
  contributions from distant nuclei, flipping sign. ~100% of interior pixels
  became positive, breaking SDF supervision and making inference produce empty masks.
- Fix: Changed to minimum aggregation (`combined = np.minimum(combined, sdf_i)`)
  initialized to `+inf`. Interior pixels are always negative; touching-nucleus
  boundaries preserve zero-crossing.

**A2 (Critical) - ModelCheckpoint never saved**
- Files: `src/training/callbacks.py`, `src/training/trainer.py`
- Bug: `epoch_info` dict never contained key `"model"`, so
  `info.get("model")` was always `None` and no `.pth` was written.
- Fix: ModelCheckpoint now receives the model reference at `__init__` time.
  Saves a single overwriting `best.pth` per seed (B4 design), monitored by
  `val_aji` (mode=max).

**A3 (Medium) - Test set leakage**
- Files: `src/training/train_pipeline.py`, `src/data/dataset.py`
- Bug: `build_dataloaders` was using `split="test"` for the validation loader,
  meaning early stopping and checkpointing were driven by test-set performance.
- Fix: Added proper `"val"` split. Three-way deterministic split:
  - train: 21 images (7 organs)
  - val: 3 images (Cervix organ, carved out from training)
  - test: 6 images (Bladder + Thyroid, fully held-out)
- Val split decision: Cervix chosen as the held-out organ because it is
  representative of typical nucleus morphology without being the hardest split.
  Documented in `data/splits/val_ids.txt`.

**A4 (Medium) - No per-epoch instance metrics in validation**
- File: `src/training/trainer.py`
- Bug: Validation loop only computed losses. `val_aji` was never populated,
  so early stopping fell back to total loss and AJI-based checkpointing was silent.
- Fix: `_validate()` now computes AJI/PQ/SQ/RQ/Dice/Boundary-F1 per image via
  `predictions_to_instances + compute_all_metrics_single` and averages over the
  epoch. `val_aji` is the primary monitor for EarlyStopping and ModelCheckpoint.

**A5 (Minor) - Small fixes**
- `src/losses/combined_loss.py`: Fixed docstring; BoundaryLoss takes sigmoid
  inputs, not logits. No numerical change.
- `src/evaluation/aji.py`: Changed to canonical AJI matching (Kumar et al. 2017)
  where each prediction is used at most once (removed from pool after matching).
- `src/features/hessian.py`: Added `method="gaussian"|"sobel"` param (default
  `"gaussian"`). Gaussian method uses `scipy.ndimage.gaussian_filter(..., order=...)`
  for fused smoothing and differentiation; Sobel path preserved for backward compat.
- `configs/default.yaml`: Added `features.hessian_derivative_method: "gaussian"`.

### Pipeline Refactor (Part B)

**B1 - Single CLI entry point**
- Created `run.py` as the only entry point.
  - `python run.py --config configs/<scenario>.yaml` runs a full scenario.
  - `python run.py --smoke-test` verifies the pipeline on synthetic data.
- Deleted: `train.py`, `scripts/train.sh`.

**B2 - Multi-seed (5 seeds per experiment)**
- Seeds read from `seeds:` list in scenario config.
- `set_seed()` called before each seed run (Python, NumPy, PyTorch, cudnn).
- Results reported as mean +/- std across seeds.

**B3 - Config-driven scenario schema**
- New schema: `scenario / seeds / base / experiments[].overrides`.
- `load_scenario_config()` in `src/utils/config_loader.py` performs deep-merge:
  `default.yaml` -> `base` overrides -> per-experiment `overrides`.
- `model.input: "channels"|"rgb"` controls feature type.
- `model.type: "base"|"multihead"` controls architecture.
- `model.channels: [...]` selects Hessian channel subset.

**B4 - Single checkpoint per seed**
- `best.pth` saved at `outputs/<scenario>/<experiment>/seed_<seed>/best.pth`.
- Overwritten when `val_aji` improves. No per-epoch checkpoints.

**B5 - Cleanup**
- Deleted: `train.py`, `scripts/train.sh`, `configs/experiment_1_ablation.yaml`.
- Removed public exports of deprecated functions from `src/training/__init__.py`:
  `run_training`, `build_dataloaders`, `train_one_step`, `validate_one_step`,
  `train_one_epoch`, `validate`.
- Low-level training functions renamed to private (`_train_one_step`,
  `_train_one_epoch`, `_validate`).
- Added `predictions_to_instances` and `semantic_to_instances` to
  `src/inference/__init__.py`.
- Made `skimage` and `albumentations` imports lazy (inside function body) so
  that `import src` succeeds even without optional packages installed.
- Removed unused `import cv2` from `src/data/preprocessing.py`.

**B6 - On-the-fly Tier-2 augmentation**
- `CryoNuSegDataset` supports `on_the_fly=True` (default) for train split:
  load RGB -> photometric aug -> compute Hessian channels -> geometric aug.
- Val/test: deterministic channels, no photometric aug.
- Config flag: `augmentation.recompute_channels_on_the_fly: true|false`.
- `model.input="rgb"` returns raw 3-channel RGB (no Hessian) for RGB baselines.

### Experiment Restructuring (Part C)

Four separate scenarios replacing the old single ablation:

| File | Scenario | Research Question |
|------|----------|-------------------|
| `configs/experiment_1_architecture.yaml` | Architecture ablation | RQ1 |
| `configs/experiment_2_data_efficiency.yaml` | Data efficiency | RQ2 |
| `configs/experiment_3_loss_ablation.yaml` | Loss ablation | RQ3 |
| `configs/experiment_4_channel_ablation.yaml` | Channel ablation | RQ4 |

- Deleted: `configs/experiment_1_ablation.yaml` (old channel ablation, now Exp4).
- All bash scripts simplified to single-line `python run.py --config ...` calls.
- `scripts/run_experiment4.sh` is new.

### Output Structure

```
outputs/<scenario_name>/
  summary.csv
  summary.json
  per_seed_metrics.json
  <experiment_name>/
    seed_<seed>/
      best.pth
      history.json
      test_metrics.json
```

### Val/Test Split Decision

CryoNuSeg has 24 labeled training images across 9 organs. The 6-image test set
(Bladder + Thyroid, 2 unseen organs) was already held out. From the 24 training
images, 3 images from the Cervix organ are carved out as the validation set,
leaving 21 images for training. This organ-level split prevents val images from
being near-duplicates of train images.

Documented in `data/splits/val_ids.txt`.

### Prerequisites

Before running experiments, install required packages:

```
pip install -r requirements.txt
```

Packages needed that may not be installed by default: `scikit-image`,
`albumentations`, `torchvision`.
