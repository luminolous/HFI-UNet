# HFI-UNet: Hessian-Guided Feature Injection U-Net

> Nucleus instance segmentation in H&E histopathology images using Hessian-derived Morse critical points as structured geometric input features.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Tests](https://img.shields.io/badge/tests-175%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## What this project does

Standard U-Nets learn geometric structure implicitly from data. On small histopathology datasets like CryoNuSeg (30 images), that implicit learning often fails at the hardest cases: two nuclei touching with no clear boundary between them.

This project takes a different approach. Before the image ever reaches the network, it is analyzed using the Hessian matrix to compute Morse critical points: local maxima (likely nucleus centers), saddle points (likely touching boundaries), and several derived scalar maps. These six computed channels are concatenated with the original grayscale image and fed directly into the U-Net as structured prior knowledge.

The network then predicts a Signed Distance Function rather than a binary mask. Post-processing uses watershed segmentation seeded at the SDF's local minima to produce per-instance labels.

The saddle point channel is the most novel contribution. No prior paper has used Hessian saddle points as an explicit input feature for nucleus instance segmentation.

---

## Requirements

- Python 3.10 or newer (tested on 3.14.5)
- PyTorch 2.0 or newer
- See `requirements.txt` for the complete list

---

## Installation

```bash
# Create a virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Dataset

Download [CryoNuSeg](https://github.com/masih4/CryoNuSeg) and place it at:

```
data/raw/cryonuseg/
    image/      <-- .png or .tif files
    label/      <-- matching instance mask files
```

The dataset has 30 cryosectioned H&E images from 10 organs. The standard split uses 24 images (8 organs) for training and 6 images (2 held-out organs) for testing.

---

## Quickstart

```bash
# Verify the installation and run all smoke tests (no real data needed)
python run_smoke_tests.py

# Open the pilot notebook to inspect channel quality before training
jupyter notebook notebooks/01_visualize_channels.ipynb
```

Once real data is available, run the notebooks in order:

| Notebook | Purpose |
|---|---|
| `00_setup_and_explore.ipynb` | Environment check, dataset listing |
| `01_visualize_channels.ipynb` | Inspect 6-channel output on a real image |
| `02_preprocess_dataset.ipynb` | Precompute channels, SDF, and boundary GT |
| `03_train_baseline.ipynb` | Train the U-Net baseline |
| `04_train_proposed.ipynb` | Train HFI-UNet with combined loss |
| `05_experiment_1_ablation.ipynb` | Channel and architecture ablation (RQ1) |
| `06_experiment_2_data_efficiency.ipynb` | Vary training data fraction (RQ2) |
| `07_experiment_3_loss_ablation.ipynb` | Loss component ablation (RQ3) |
| `08_evaluation_results.ipynb` | Final metrics on test set |
| `09_qualitative_analysis.ipynb` | Paper figures and qualitative analysis |

---

## Repository structure

```
HFI-UNet/
├── README.md
├── requirements.txt
├── run_smoke_tests.py          <- runs the full test suite in one command
│
├── configs/
│   ├── default.yaml            <- all hyperparameters; edit this first
│   ├── experiment_1_ablation.yaml
│   ├── experiment_2_data_efficiency.yaml
│   └── experiment_3_loss_ablation.yaml
│
├── src/                        <- all source code (see src/README.md for API docs)
│   ├── utils/                  <- config, logging, IO, seed
│   ├── data/                   <- preprocessing, SDF generation, augmentation, dataset
│   ├── features/               <- Hessian feature extraction (the core contribution)
│   ├── models/                 <- U-Net architectures
│   ├── losses/                 <- Dice, SDF, boundary, and combined losses
│   ├── training/               <- training loop, callbacks, scheduler
│   ├── inference/              <- prediction and watershed post-processing
│   ├── evaluation/             <- AJI, PQ, Dice, Boundary F1
│   └── visualization/          <- channel plots and result figures
│
├── notebooks/                  <- experiment notebooks (run in order)
├── tests/                      <- smoke tests (synthetic data only)
├── data/                       <- gitignored; place CryoNuSeg here
└── outputs/                    <- gitignored; checkpoints and figures go here
```

For detailed documentation of every public function in `src/`, see **[src/README.md](src/README.md)**.

---

## Configuration

All hyperparameters live in `configs/default.yaml`. Nothing is hardcoded in source files. The experiment configs only override what they need to change:

```python
from src.utils.config_loader import get_config

# Load defaults
config = get_config()

# Load defaults merged with an experiment override
config = get_config('configs/experiment_1_ablation.yaml')
```

Key sections in `default.yaml`:

| Section | What it controls |
|---|---|
| `data` | paths, patch size, train/test split counts |
| `preprocessing` | stain normalization method, Gaussian sigma |
| `features` | Hessian sigma, eigenvalue thresholds, saddle mode |
| `augmentation` | geometric and photometric augmentation probabilities |
| `model` | input channels, filter counts, network depth |
| `loss` | weights for Dice, SDF, and boundary components |
| `training` | batch size, epochs, learning rate, optimizer, early stopping |
| `inference` | SDF threshold, watershed parameters, minimum instance area |
| `evaluation` | IoU threshold for PQ, boundary tolerance for BF score |

---

## Running the tests

```bash
# Full suite (175 tests, under 60 seconds on CPU)
python run_smoke_tests.py

# A single module
pytest tests/test_features_synthetic.py -v

# Only import checks
pytest tests/test_imports.py -v
```

See `tests/README.md` for a breakdown of the three test categories (import, synthetic data, mini pipeline).

---

## Research questions

This project is structured around three questions:

1. Does injecting Hessian-derived Morse topological prior as multi-channel input significantly improve nucleus instance segmentation accuracy compared to end-to-end deep learning on the same small dataset?

2. Does the geometric prior reduce the number of training samples needed to reach a target performance level?

3. How much does each component of the combined loss function (Dice, SDF regression, boundary) contribute to boundary localization precision?

Experiments 1, 2, and 3 are designed to answer each question independently, with ablation controls.

---

## Citation

To be added after publication.
