# Hessian-Guided Feature Injection U-Net for Enhanced Nucleus Segmentation in Histopathology Images

> Nucleus instance segmentation in H&E histopathology images using Hessian-derived Morse critical points as structured geometric input features.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-CryoNuSeg-blueviolet)

---

## Overview

Standard U-Nets learn geometric structure implicitly from data. On small histopathology datasets like CryoNuSeg (30 images), that implicit learning often breaks down at the hardest cases: two nuclei touching with no clear boundary between them.

This project injects explicit geometric knowledge before the image ever reaches the network. The Hessian matrix is computed at each pixel to identify **Morse critical points**: local maxima (likely nucleus centers) and saddle points (likely touching boundaries). These, combined with several derived scalar maps, form a six-channel input tensor that the modified U-Net receives alongside the original image.

The network predicts a **Signed Distance Function (SDF)** rather than a binary mask. Post-processing applies marker-based watershed seeded at the SDF's local minima to produce per-instance nucleus labels.

The **saddle point channel** is the most novel part. No prior paper has used Hessian saddle points as an explicit input feature for nucleus instance segmentation.

---

## How it works

```
Raw H&E Image
      |
      v
[ Hessian Analysis ]
   - Gaussian smoothing
   - Second-order derivatives (Ixx, Ixy, Iyy)
   - Eigenvalue decomposition
      |
      v
[ 6-Channel Input Tensor ]
   Ch1: Original H&E (grayscale, blue-weighted)
   Ch2: Local Maxima Map       (nucleus centroid candidates)
   Ch3: Saddle Point Map       (touching boundary candidates)
   Ch4: Hessian Determinant    (topological character)
   Ch5: SDF Approximation      (level set initialization)
   Ch6: Eigenvalue Ratio       (blobiness measure)
      |
      v
[ Modified U-Net (6-channel input, 3 output heads) ]
   Head 1: Semantic Mask  (sigmoid)
   Head 2: SDF Map        (tanh)
   Head 3: Boundary Map   (sigmoid)
      |
      v
[ Watershed Post-processing ]
   - Threshold SDF at 0 to get semantic mask
   - Find SDF local minima as seeds
   - Marker-based watershed
   - Remove small instances, fill holes
      |
      v
Instance Segmentation Result
```

---

## The 6-channel design

Each channel has a direct mathematical justification from Morse theory and differential geometry.

| Channel | Name | Formula | Role in segmentation |
|:---:|---|---|---|
| Ch1 | Original H&E | `0.2R + 0.1G + 0.7B`, inverted | Base intensity and texture |
| Ch2 | Local Maxima | `lambda_1 < 0 AND lambda_2 < 0 AND regional max` | Nucleus centroid candidates |
| Ch3 | Saddle Points | `|lambda_1 * lambda_2|` where signs differ | **Touching boundary candidates** |
| Ch4 | Hessian Det. | `lambda_1 * lambda_2` | Topological character per pixel |
| Ch5 | SDF Approx. | `-tanh((lambda_1 + lambda_2) / 2 * scale)` | Geometric initialization for SDF head |
| Ch6 | Eigenvalue Ratio | `|lambda_1| / (|lambda_1| + |lambda_2| + eps)` | Blobiness: separates nuclei from fibers |

Ch3 is the key differentiator. A saddle point on the intensity surface appears exactly where two adjacent nuclei share a boundary, because the intensity curves toward each nucleus center but curves away toward the background. This gives the network an explicit signal at the precise location where instance separation is hardest.

---

## Comparison methods

| Method | Category | Role in experiments |
|---|---|---|
| Frangi Blob Filter | Classical DIP | Does Hessian alone suffice without deep learning? |
| U-Net Vanilla | Standard deep learning | Does deep learning without geometric prior underperform? |
| HoVer-Net | Specialized instance seg. | Can HFI-UNet compete with dedicated SOTA methods? |
| StarDist | Practical tool | Is the method competitive with what practitioners use? |

---

## Requirements

- Python 3.10 or newer (tested on 3.14.5)
- PyTorch 2.0 or newer
- CUDA is optional; all components run on CPU

See `requirements.txt` for the full dependency list.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/HFI-UNet.git
cd HFI-UNet

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset

Download the [CryoNuSeg v4 release on Kaggle](https://www.kaggle.com/datasets/ipateam/segmentation-of-nuclei-in-cryosectioned-he-images) and place it in the repository:

```
data/
└── raw/
    └── cryonuseg/
        ├── tissue images/    <-- 30 H&E images (.tif, 512x512, RGB)
        ├── label masks/      <-- 30 instance masks (.tif, uint16, multi-instance)
        ├── mask binary/      <-- (not used) binary masks
        └── ...               <-- other folders (distance maps, overlays, ...) ignored
```

**About the dataset:** 30 cryosectioned H&E images from 10 organs (3 images per organ). Filenames follow `Human_<Organ>_<NN>.tif`.

**Default cross-organ split** (used by `notebooks/02_preprocess_dataset.ipynb`):

| Split | Organs | Images | Patches (256x256, stride 128) |
|---|---|---|---|
| Train | AdrenalGland, Larynx, LymphNodes, Mediastinum, Pancreas, Pleura, Thymus | 21 | 189 |
| Val   | ThyroidGland | 3 | 27 |
| Test  | Skin, Testes | 6 | 54 |

This cross-organ split tests generalization to unseen tissue types. To change the split, edit the `TRAIN_ORGANS`, `VAL_ORGANS`, `TEST_ORGANS` constants at the top of `notebooks/02_preprocess_dataset.ipynb` and re-run the notebook.

> The `data/` directory is gitignored. You need to place the dataset locally before running any training notebooks.

---

## Quickstart

Start with the channel visualization notebook. It builds the 6-channel tensor from a single image and displays each channel so you can verify that the saddle point map looks meaningful before running full preprocessing.

```bash
jupyter notebook notebooks/01_visualize_channels.ipynb
```

If no dataset is available, the notebook falls back to a synthetic two-blob image so the pipeline can still be inspected.

---

## Pipeline Verification (Smoke Test)

Before running experiments on real data, verify that the entire pipeline runs without errors using synthetic data:

```bash
python run.py --smoke-test
```

The smoke test completes in about 10 seconds and produces a full set of output artefacts under `outputs/smoke_test/`.

---

## Running Experiments

There are **4 experiments**, each answering a different research question. Each experiment is launched with a single bash command. The runner automatically trains all variants across 5 seeds and saves a mean ± std summary.

### Preparation (do once)

```bash
# 1. Activate the virtual environment
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux / macOS

# 2. Ensure the dataset is available at data/raw/cryonuseg/

# 3. Run preprocessing (open and execute all cells)
jupyter notebook notebooks/02_preprocess_dataset.ipynb
```

---

### Experiment 1 - Architecture Ablation (RQ1)

**Question:** Does injecting Hessian features as a multi-channel input significantly improve segmentation accuracy?

**Contents:** 4 architectures (grayscale baseline, RGB baseline, SDF baseline, proposed 6ch) x 5 seeds

```bash
bash scripts/run_experiment1.sh
```

| Configuration | Input | Loss |
|---|---|---|
| `baseline1_unet_gray_dice` | Grayscale | Dice |
| `baseline2_unet_rgb_dice` | RGB 3ch | Dice |
| `baseline3_unet_sdf` | Grayscale | Dice + SDF |
| `proposed_6ch_full` | **6-channel Hessian** | Dice + SDF + Boundary |

- **Config:** `configs/experiment_1_architecture.yaml`
- **Output:** `outputs/exp1_architecture/`
- **Results notebook:** `notebooks/05_experiment_1_architecture.ipynb`
- **Estimated time:** CPU ~8-12 h | GPU ~1-2 h

---

### Experiment 2 - Data Efficiency (RQ2)

**Question:** Does the geometric prior reduce the amount of labeled training data needed to reach a given performance level?

**Contents:** 2 methods x 4 data fractions (25%, 50%, 75%, 100%) x 5 seeds = 40 runs

```bash
bash scripts/run_experiment2.sh
```

| Method | Data Fraction |
|---|---|
| `baseline_rgb_frac{X}` | 0.25 / 0.50 / 0.75 / 1.00 |
| `proposed_6ch_frac{X}` | 0.25 / 0.50 / 0.75 / 1.00 |

- **Config:** `configs/experiment_2_data_efficiency.yaml`
- **Output:** `outputs/exp2_data_efficiency/`
- **Results notebook:** `notebooks/06_experiment_2_data_efficiency.ipynb`
- **Estimated time:** CPU ~15-24 h | GPU ~2-4 h

---

### Experiment 3 - Loss Function Ablation (RQ3)

**Question:** How much does each loss component contribute to boundary localization precision?

**Contents:** 8 loss weight combinations (dice/sdf/boundary) x 5 seeds = 40 runs

```bash
bash scripts/run_experiment3.sh
```

| Configuration | Dice | SDF | Boundary |
|---|---|---|---|
| `dice_only` | 1.0 | 0.0 | 0.0 |
| `sdf_only` | 0.0 | 1.0 | 0.0 |
| `boundary_only` | 0.0 | 0.0 | 1.0 |
| `dice_sdf` | 0.5 | 0.5 | 0.0 |
| `dice_boundary` | 0.5 | 0.0 | 0.5 |
| `sdf_boundary` | 0.0 | 0.5 | 0.5 |
| `equal_weight` | 0.33 | 0.33 | 0.33 |
| `proposed` | **0.4** | **0.4** | **0.2** |

- **Config:** `configs/experiment_3_loss_ablation.yaml`
- **Output:** `outputs/exp3_loss_ablation/`
- **Results notebook:** `notebooks/07_experiment_3_loss_ablation.ipynb`
- **Estimated time:** CPU ~15-24 h | GPU ~2-4 h

---

### Experiment 4 - Channel Ablation (RQ4)

**Question:** How much does each Hessian channel incrementally contribute to segmentation performance?

**Contents:** 6 progressive channel subsets x 5 seeds = 30 runs

```bash
bash scripts/run_experiment4.sh
```

| Configuration | Channels | Description |
|---|---|---|
| `ch1` | `[0]` | H&E grayscale only |
| `ch1_2` | `[0,1]` | + Local Maxima |
| `ch1_2_3` | `[0,1,2]` | + **Saddle Points** (key novelty) |
| `ch1_4` | `[0,1,2,3]` | + Hessian Determinant |
| `ch1_5` | `[0,1,2,3,4]` | + SDF Approximation |
| `ch1_6` | `[0,1,2,3,4,5]` | All 6 channels (full proposed) |

- **Config:** `configs/experiment_4_channel_ablation.yaml`
- **Output:** `outputs/exp4_channel_ablation/`
- **Results notebook:** `notebooks/08_experiment_4_channel_ablation.ipynb`
- **Estimated time:** CPU ~10-18 h | GPU ~1.5-3 h

---

### Running All Experiments Sequentially

```bash
bash scripts/run_experiment1.sh && \
bash scripts/run_experiment2.sh && \
bash scripts/run_experiment3.sh && \
bash scripts/run_experiment4.sh
```

Or run in the background with logging:

```bash
mkdir -p logs
nohup bash scripts/run_experiment1.sh > logs/exp1.log 2>&1 &
nohup bash scripts/run_experiment2.sh > logs/exp2.log 2>&1 &
# etc.
```

---

### Output Structure

After each experiment completes, results are saved under:

```
outputs/
  exp1_architecture/
  ├── summary.json              <- mean +- std for all metrics across all configurations
  ├── summary.csv
  ├── per_seed_metrics.json     <- raw per-seed metrics
  └── <configuration_name>/
      └── seed_<N>/
          ├── best.pth          <- best checkpoint (selected by val AJI)
          ├── history.json      <- loss and val AJI per epoch
          └── test_metrics.json <- test set metrics for this seed
  exp2_data_efficiency/   (same structure)
  exp3_loss_ablation/     (same structure)
  exp4_channel_ablation/  (same structure)
```

---

## Notebooks

| # | Notebook | Purpose |
|:---:|---|---|
| 00 | `00_setup_and_explore.ipynb` | Check environment and dataset structure |
| 01 | `01_visualize_channels.ipynb` | **Pilot test**: visualize all 6 channels on a real image |
| 02 | `02_preprocess_dataset.ipynb` | Preprocess the dataset (run once before any experiment) |
| 05 | `05_experiment_1_architecture.ipynb` | How to run Exp1 + read and plot results |
| 06 | `06_experiment_2_data_efficiency.ipynb` | How to run Exp2 + AJI vs data fraction curves |
| 07 | `07_experiment_3_loss_ablation.ipynb` | How to run Exp3 + loss combination heatmap |
| 08 | `08_experiment_4_channel_ablation.ipynb` | How to run Exp4 + incremental contribution curves |

> Notebooks 05-08 only **read results** from the JSON files produced by `run.py`. Training is not run inside the notebooks.

---

## Repository structure

```
HFI-UNet/
├── run.py                                <- single entry point for all training
├── README.md
├── requirements.txt
│
├── configs/
│   ├── default.yaml                      <- all default hyperparameters
│   ├── experiment_1_architecture.yaml    <- scenario config for Exp1
│   ├── experiment_2_data_efficiency.yaml <- scenario config for Exp2
│   ├── experiment_3_loss_ablation.yaml   <- scenario config for Exp3
│   └── experiment_4_channel_ablation.yaml <- scenario config for Exp4
│
├── scripts/
│   ├── run_experiment1.sh                <- run Exp1 (all variants x 5 seeds)
│   ├── run_experiment2.sh
│   ├── run_experiment3.sh
│   └── run_experiment4.sh
│
├── src/                                  <- all source code
│   ├── utils/          <- config loading, logging, file I/O, random seed
│   ├── data/           <- preprocessing, SDF generation, augmentation, Dataset class
│   ├── features/       <- Hessian analysis and 6-channel builder (main contribution)
│   ├── models/         <- UNetBase (baseline) and UNetMultiHead (proposed)
│   ├── losses/         <- DiceLoss, SDFLoss, BoundaryLoss, CombinedLoss
│   ├── training/       <- Trainer, callbacks, LR scheduler, scenario runner
│   ├── inference/      <- prediction and watershed post-processing
│   ├── evaluation/     <- AJI, PQ, Dice, Boundary F1
│   └── visualization/  <- channel plots, prediction overlays, result figures
│
├── notebooks/          <- visualization and result-reading notebooks
├── docs/               <- research plan and changelog
│
├── data/               <- gitignored; place CryoNuSeg here
└── outputs/            <- gitignored; checkpoints and experiment results saved here
```

For the full API reference (every public function, its arguments, and code examples), see **[src/README.md](src/README.md)**.

---

## Configuration

All hyperparameters are defined in `configs/default.yaml`. Nothing is hardcoded in source. Scenario configs only override what needs to change; everything else inherits from the default.

```python
from src.utils.config_loader import load_scenario_config

# Load a scenario config (deep-merge: default + base + per-experiment overrides)
scenario = load_scenario_config('configs/experiment_1_architecture.yaml')
# scenario['experiments'] = list of {name, config} dicts, one per experiment variant
```

Key sections in `default.yaml`:

| Section | What it controls |
|---|---|
| `preprocessing` | stain normalization method, Gaussian smoothing sigma |
| `features` | Hessian sigma, eigenvalue thresholds, saddle point mode (soft/binary) |
| `augmentation` | flip/rotation probabilities, photometric jitter ranges |
| `model` | input channels, base filter count, network depth |
| `loss` | weights for Dice (`0.4`), SDF (`0.4`), and boundary (`0.2`) components |
| `training` | batch size, max epochs, learning rate, optimizer, early stopping patience |
| `inference` | SDF threshold, watershed min-distance and seed threshold, min instance area |
| `evaluation` | IoU threshold for PQ matching, pixel tolerance for Boundary F1 |

---

## Combined loss function

```
L_total = alpha * L_dice + beta * L_sdf + gamma * L_boundary
```

Default weights: `alpha = 0.4`, `beta = 0.4`, `gamma = 0.2`.

Each component targets a different aspect of the prediction:

- `L_dice` handles class imbalance between nucleus pixels and background.
- `L_sdf` (L1 regression) pushes the predicted distance field to be geometrically smooth, which helps boundary localization.
- `L_boundary` (weighted BCE, positive weight = 5.0) explicitly penalizes missed boundary pixels, which are a small fraction of the image but the most informative for instance separation.

Experiment 3 isolates each component by training with all eight combinations of the three terms.

---

## Research questions

Three questions drive the experimental design:

**RQ1:** Does injecting Hessian-derived Morse topological prior as multi-channel input significantly improve nucleus instance segmentation accuracy, compared to end-to-end learning with no geometric prior?

**RQ2:** Does the geometric prior reduce the amount of labeled training data needed to reach a given performance level?

**RQ3:** How much does each loss component contribute to boundary localization precision, and is the combined loss better than any single component alone?

---

## Evaluation metrics

| Metric | Level | What it measures |
|---|---|---|
| AJI (Aggregated Jaccard Index) | Instance | Overall instance overlap quality |
| PQ (Panoptic Quality) | Instance | Detection rate (RQ) x segmentation quality (SQ) |
| Dice coefficient | Semantic | Pixel-level foreground/background overlap |
| Boundary F1 (BF score) | Semantic | Boundary localization precision within 2-pixel tolerance |

AJI and PQ are the primary metrics. Dice and BF score provide supporting evidence about semantic accuracy and boundary precision respectively.

---

## Citation

To be added after publication.
