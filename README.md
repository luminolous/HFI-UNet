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

Download [CryoNuSeg](https://github.com/masih4/CryoNuSeg) and place it in the repository:

```
data/
└── raw/
    └── cryonuseg/
        ├── image/     <-- H&E images (.png or .tif)
        └── label/     <-- matching instance mask files
```

**About the dataset:** 30 cryosectioned H&E images from 10 organs (3 images per organ). The standard train/test split uses 24 images from 8 organs for training and 6 images from 2 held-out organs for testing. This cross-organ split tests generalization to unseen tissue types.

> The `data/` directory is gitignored. You need to place the dataset locally before running any training notebooks.

---

## Quickstart

Start with the pilot notebook. It builds the six-channel tensor from one image and visualizes each channel so you can confirm the saddle point map looks meaningful before committing to full preprocessing.

```bash
jupyter notebook notebooks/01_visualize_channels.ipynb
```

If no real data is available yet, the notebook falls back to a synthetic two-blob image so you can still inspect the pipeline output.

---

## Experiment notebooks

Run the notebooks in the order below. Each notebook loads its configuration from `configs/` and calls only `src/` module functions; no logic lives in the notebooks themselves.

| # | Notebook | Purpose |
|:---:|---|---|
| 00 | `00_setup_and_explore.ipynb` | Environment check, dataset structure |
| 01 | `01_visualize_channels.ipynb` | **Pilot test**: inspect all 6 channels on a real image |
| 02 | `02_preprocess_dataset.ipynb` | Precompute and save channels, SDF, boundary GT |
| 03 | `03_train_baseline.ipynb` | Train the U-Net baseline (grayscale input, Dice loss) |
| 04 | `04_train_proposed.ipynb` | Train HFI-UNet (6-channel input, combined loss) |
| 05 | `05_experiment_1_ablation.ipynb` | Architecture and channel ablation (answers RQ1) |
| 06 | `06_experiment_2_data_efficiency.ipynb` | Training data fraction study (answers RQ2) |
| 07 | `07_experiment_3_loss_ablation.ipynb` | Loss component ablation (answers RQ3) |
| 08 | `08_evaluation_results.ipynb` | Final AJI / PQ / Dice / BF scores on test set |
| 09 | `09_qualitative_analysis.ipynb` | Paper figures, best/worst cases, touching nuclei |

> **Run notebook 01 before notebook 02.** The saddle point channel must look non-trivial on real data before committing to a full preprocessing run.

---

## Repository structure

```
HFI-UNet/
├── README.md
├── requirements.txt
│
├── configs/
│   ├── default.yaml                      <- all hyperparameters (edit this first)
│   ├── experiment_1_ablation.yaml
│   ├── experiment_2_data_efficiency.yaml
│   └── experiment_3_loss_ablation.yaml
│
├── src/                                  <- all source code
│   ├── utils/          <- config loading, logging, file I/O, random seed
│   ├── data/           <- preprocessing, SDF generation, augmentation, Dataset class
│   ├── features/       <- Hessian analysis and 6-channel builder (core contribution)
│   ├── models/         <- UNetBase (baseline) and UNetMultiHead (proposed)
│   ├── losses/         <- DiceLoss, SDFLoss, BoundaryLoss, CombinedLoss
│   ├── training/       <- Trainer, callbacks, LR scheduler
│   ├── inference/      <- prediction and watershed post-processing
│   ├── evaluation/     <- AJI, PQ, Dice, Boundary F1
│   └── visualization/  <- channel plots, prediction overlays, result figures
│
├── notebooks/          <- experiment notebooks (run in order)
│
├── data/               <- gitignored; place CryoNuSeg here
└── outputs/            <- gitignored; checkpoints and figures saved here
```

For the full API reference (every public function, its arguments, and code examples), see **[src/README.md](src/README.md)**.

---

## Configuration

All hyperparameters are in `configs/default.yaml`. Nothing is hardcoded in the source files. Experiment configs only override what they need to change; everything else inherits from the default.

```python
from src.utils.config_loader import get_config

# Load only the defaults
config = get_config()

# Load defaults merged with an experiment override
config = get_config('configs/experiment_1_ablation.yaml')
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
