<div align="center">

# Hessian-Guided Feature Injection in U-Net for Nucleus Instance Segmentation
### Nucleus instance segmentation in H&E histopathology images using Hessian-derived Morse critical points as structured geometric input features.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Dataset](https://img.shields.io/badge/Dataset-CryoNuSeg-blueviolet)](https://www.kaggle.com/datasets/ipateam/segmentation-of-nuclei-in-cryosectioned-he-images)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository tests one question: do Hessian-derived input channels help a U-Net segment nuclei? The answer from 110 U-Net runs is: not consistently. The effect on AJI+ is about 0.01 or less, negative when trained on CryoNuSeg and positive when trained on MoNuSeg. The full report is in [results/REPORT.md](results/REPORT.md).

</div>

> **Correction.** An earlier version of this README reported that RGB with Hessian channels beats RGB, and that the saddle channel reduces merges of touching nuclei. Those results are withdrawn. The ground truth contained phantom nuclei (overlapping pixels held the sum of two labels), the RGB baseline was trained without the photometric augmentation of the other variants, and training stopped after at most 150 updates. Details are in the [report](results/REPORT.md#correction-of-the-first-round).

## Method

All variants share one U-Net (4 levels, base width 32, batch norm), one sigmoid head, Dice loss, the same augmentation and the same distance-transform watershed. Only the input differs.

| Variant | Input | Purpose |
|---|---|---|
| `rgb` | RGB | baseline |
| `rgb_hess` | RGB + 6 Hessian channels | the idea under test |
| `rgb_noise` | RGB + the same 6 channels computed on a noise image | control for extra input channels |
| `rgb_ch2` | RGB + local maxima | simplest Hessian feature |
| `rgb_hess_db` | as `rgb_hess`, with an auxiliary boundary head (Dice 0.5, boundary 0.5) | exploratory loss variant |

Training uses 256x256 patches, batch size 8, Adam with learning rate 1e-3, and one cosine decay over 100 epochs, without early stopping. The checkpoint with the best validation AJI+ is kept. The extra channels are always computed from the augmented RGB image. Validation and test use whole images.

### The six Hessian channels

At each pixel of the grayscale image (`0.2R + 0.1G + 0.7B`, inverted so nuclei are bright) we compute the 2x2 Hessian with Gaussian derivatives (sigma 1) and its eigenvalues lambda_1 >= lambda_2.

| Channel | Name | Formula | What it captures |
|:---:|---|---|---|
| Ch1 | H&E grayscale | `0.2R + 0.1G + 0.7B`, inverted | Base intensity, biased toward hematoxylin-stained nuclei |
| Ch2 | Local maxima | `lambda_1 < 0 AND lambda_2 < 0 AND regional max` | Nucleus center candidates |
| Ch3 | Saddle points | `2|lambda_1 * lambda_2| / (lambda_1^2 + lambda_2^2)` where signs differ | Touching-boundary candidates |
| Ch4 | Hessian determinant character | `0.5 + (lambda_1 * lambda_2) / (lambda_1^2 + lambda_2^2)` | Blob (>0.5) vs saddle (<0.5) per pixel |
| Ch5 | SDF approximation | `0.5 * (1 - (lambda_1 + lambda_2) / (|lambda_1| + |lambda_2|))` | Geometric proxy for the signed distance to the boundary |
| Ch6 | Eigenvalue ratio | `|lambda_1| / (|lambda_1| + |lambda_2| + eps)` | Blobiness, separates round nuclei from elongated fibers |

Ch3 to Ch6 are all functions of the ratio and signs of the two eigenvalues, and Ch3 = max(0, 1 - 2 * Ch4) exactly. They are not independent features.

### Experiments

| Stage | Purpose | Runs | Evaluated on |
|---|---|---|---|
| 0 | learning rate and epochs, on `rgb` only | 2 | validation |
| 1 | sigma of the Hessian, framing of the study | 24 | validation |
| 2 | all variants on CryoNuSeg, 5 cross-organ folds, 3 seeds | 75 | test |
| 3a | Stage 2 checkpoints on the MoNuSeg test images | 45 checkpoints | test |
| 3b | `rgb`, `rgb_hess`, `rgb_noise` trained on MoNuSeg, 3 seeds | 9 | test |
| 4 | StarDist from scratch, on the data of Stage 2 and 3b | 18 | test |

Primary comparisons are `rgb_hess` against `rgb` and against `rgb_noise` on AJI+: two-sided Wilcoxon signed-rank tests over organs (CryoNuSeg, n = 10) or test images (MoNuSeg, n = 14), with Holm correction over the two.

## Results

Mean AJI+ on test data:

| Experiment | `rgb` | `rgb_noise` | `rgb_hess` |
|---|---|---|---|
| Stage 2: CryoNuSeg | 0.5614 | 0.5587 | 0.5545 |
| Stage 3a: trained on CryoNuSeg, tested on MoNuSeg | 0.5714 | 0.5716 | 0.5680 |
| Stage 3b: MoNuSeg | 0.6043 | 0.6005 | 0.6116 |

Paired difference of `rgb_hess`, with 95% bootstrap interval and Holm-corrected p value:

| Experiment | against `rgb` | against `rgb_noise` |
|---|---|---|
| Stage 2 | -0.0069 [-0.0100, -0.0039], p = 0.0039 | -0.0043 [-0.0081, -0.0003], p = 0.1055 |
| Stage 3a | -0.0035 [-0.0072, +0.0002], p = 0.1189 | -0.0036 [-0.0058, -0.0016], p = 0.0105 |
| Stage 3b | +0.0072 [+0.0026, +0.0118], p = 0.0107 | +0.0111 [+0.0041, +0.0206], p = 0.0017 |

StarDist as a reference, trained on the same images, folds and augmentation (exploratory):

| Data | StarDist AJI+ | `rgb` AJI+ | StarDist PQ | `rgb` PQ |
|---|---|---|---|---|
| CryoNuSeg | 0.5344 | 0.5614 | 0.4770 | 0.4646 |
| MoNuSeg | 0.6209 | 0.6043 | 0.6126 | 0.5230 |

![Paired differences per organ and image](results/figures/paired_differences.png)

- The Hessian channels lower AJI+ slightly when trained and tested on CryoNuSeg and raise it slightly when trained and tested on MoNuSeg. The experiments do not show why.
- They do not reduce merges of touching nuclei in any experiment.
- The U-Net and StarDist trade places: the order depends on the dataset and the metric.
- Stage 3b rests on one split and three runs per variant, so it is weaker evidence than Stage 2.
- A perfect semantic mask reaches AJI+ 0.7725 on CryoNuSeg with this watershed, which limits every variant.

The [report](results/REPORT.md) lists all metrics, exploratory comparisons, supported and unsupported claims, and limitations.

## Data

Both datasets are downloaded by the user and are not part of this repository.

**CryoNuSeg**: 30 images of 512x512, 10 organs, from [Kaggle](https://www.kaggle.com/datasets/ipateam/segmentation-of-nuclei-in-cryosectioned-he-images), into `data/raw/cryonuseg/`. The ground truth is `label masks modify`. Do not use `label masks`: it stores the sum of two labels where nuclei overlap.

**MoNuSeg**: 30 training and 14 test images of 1000x1000, from the [challenge page](https://monuseg.grand-challenge.org/Data/), into `data/raw/monuseg/train/` and `data/raw/monuseg/test/`. Licence CC BY-NC-SA 4.0. The download holds 37 training images; the 7 that are not in the official list of 30 are excluded in `configs/default.yaml`.

```bash
python -m src.data.preprocess --dataset cryonuseg
python -m src.data.preprocess --dataset monuseg
```

This writes whole images to `data/processed_v2/<dataset>/` as `rgb`, `instances`, `sdf` and `boundary` arrays. Stain normalization is histogram matching to one CryoNuSeg image. The splits are in `configs/folds/`. Do not run `notebooks/preprocess_dataset.ipynb`; it belongs to the first round and reads the wrong labels.

## Running the experiments

Requirements: Python 3.12 and a CUDA GPU with about 2 GB of free memory. On Windows, install the CUDA build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Checks, without real training:

```bash
python -m pytest tests/ -q
python run.py --smoke-test                                               # synthetic data, CPU
python run.py --config configs/revision/stage2_full.yaml --max-steps 5   # wiring check
python run.py --config configs/revision/stage2_full.yaml --time-check    # time estimate
```

Experiments, in order:

```bash
python run.py --config configs/revision/stage0_budget.yaml
python run.py --config configs/revision/stage1_pilot.yaml
python run.py --config configs/revision/stage2_full.yaml
python scripts/eval_checkpoints.py                              # Stage 3a
python run.py --config configs/revision/stage3_monuseg.yaml     # Stage 3b
# Stage 4, StarDist: training in WSL2, see baselines/stardist/README.md
python scripts/score_stardist.py --config configs/revision/stage4_stardist_cryonuseg.yaml
python scripts/score_stardist.py --config configs/revision/stage4_stardist_monuseg.yaml
python scripts/analyze.py
python scripts/make_figures.py
```

Finished runs are skipped, so a scenario can be interrupted and started again. A run folder that was written with another config raises an error instead of being reused.

Hyperparameters live in `configs/default.yaml`; the files in `configs/revision/` hold the differences per stage. `configs/legacy/` and `notebooks/` belong to the first round.

## Output

```
outputs/<scenario>/<variant>/fold_<k>/seed_<s>/    # not versioned
    resolved_config.json, best.pth, history.json, <split>_metrics.json,
    per_image_metrics.csv, run_info.json
results/<scenario>/                                # versioned
    summary.json, per_image_metrics.csv, resolved_configs/
results/analysis/                                  # tables of scripts/analyze.py
results/figures/
results/REPORT.md
```

## Acknowledgements

The CryoNuSeg dataset was introduced by Mahbod et al. (2021) and made available via the Kaggle release maintained by the IPA team. The Hessian-Morse channel construction draws on the broader literature on differential-geometric features for biomedical image analysis, including Frangi's vesselness filter and Lindeberg's work on scale-space theory. The U-Net backbone follows Ronneberger et al. (2015). The MoNuSeg data come from Kumar et al. (2017, 2020). AJI goes back to Kumar et al. (2017); the one-to-one AJI+ used here follows HoVer-Net (Graham et al. 2019), and the panoptic quality formulation follows Kirillov et al. (2019). The watershed post-processing is the standard marker-based variant from `scikit-image`. We thank the maintainers of PyTorch, scipy, scikit-image, and albumentations for the underlying tools.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for the full text.
