# Hessian-Guided Feature Injection U-Net

Official implementation of **Hessian-Guided Feature Injection U-Net for Enhanced Nucleus Instance Segmentation in Histopathology Images**.

## Overview

This project injects classical Hessian-derived geometric features (Morse critical points) as a multi-channel input to a modified U-Net for nucleus instance segmentation on H&E stained histopathology images. The network predicts a Signed Distance Function (SDF), post-processed via watershed to produce instance segmentation.

**Key novelty:** Six-channel input encoding Morse critical points from Hessian analysis, including a saddle point map that explicitly captures touching-nucleus boundaries.

## Requirements

- Python 3.10+ (tested with 3.14.5)
- See `requirements.txt` for full dependency list

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

Place the CryoNuSeg dataset in `data/raw/cryonuseg/`. The expected structure is:

```
data/raw/cryonuseg/
    image/
    label/
```

Download from: https://github.com/masih4/CryoNuSeg

## Quickstart

After installing dependencies and placing data:

```bash
# Run smoke tests (no real data required)
python run_smoke_tests.py

# Run notebook pilot (verify Hessian channels)
jupyter notebook notebooks/01_visualize_channels.ipynb
```

## Project Structure

```
src/
    utils/          - Config, logging, IO, seed utilities
    data/           - Dataset loading, preprocessing, augmentation, SDF generation
    features/       - Hessian feature extraction (core novelty)
    models/         - U-Net architectures (baseline and multi-head)
    losses/         - Dice, SDF regression, boundary, combined losses
    training/       - Training loop, callbacks, scheduler
    inference/      - Prediction and watershed post-processing
    evaluation/     - AJI, PQ, Dice, Boundary F1 metrics
    visualization/  - Channel and prediction visualization
configs/            - YAML configuration files
notebooks/          - Experiment notebooks
tests/              - Smoke tests (lightweight, no real data)
```

## Configuration

All hyperparameters are in `configs/default.yaml`. Experiment-specific overrides are in:
- `configs/experiment_1_ablation.yaml`
- `configs/experiment_2_data_efficiency.yaml`
- `configs/experiment_3_loss_ablation.yaml`

## Research Questions

1. Does Hessian Morse topological prior significantly improve nucleus instance segmentation on limited data?
2. Does the prior improve data efficiency?
3. What is the contribution of each loss component to boundary precision?

## Citation

(To be added after publication)
