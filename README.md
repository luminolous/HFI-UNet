<div align="center">

# Hessian-Guided Feature Injection in U-Net for Nucleus Instance Segmentation
### Nucleus instance segmentation in H&E histopathology images using Hessian-derived Morse critical points as structured geometric input features.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Dataset](https://img.shields.io/badge/Dataset-CryoNuSeg-blueviolet)](https://www.kaggle.com/datasets/ipateam/segmentation-of-nuclei-in-cryosectioned-he-images)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A U-Net trained end to end on a small dataset like CryoNuSeg (30 H&E images, with the test set held out by organ) learns geometric structure implicitly. That implicit learning runs out of capacity at the hardest case: two nuclei touching with no clear seam between them. This project adds explicit geometric features to the U-Net's input alongside the original RGB image. The features come from a Hessian analysis of the intensity surface: local maxima mark nucleus centers, and saddle points appear at the bridge between two touching nuclei. The final model concatenates the RGB image with six Hessian-derived channels and trains a single binary head with Dice loss. Three controlled ablation scenarios isolate the contribution of the geometric prior, and a finer-grained validation analysis confirms that the saddle channel does what it was designed to do.

</div>

## Methodology

Six configurations share the same code path. They use the same U-Net factory, the same data loader, the same augmentation pipeline, and the same watershed post-processing. The differences are the input tensor, the output head, and the loss. The final method came from following the ablations rather than committing to an architecture up front, so the methodology section is honest about what was tried and what stuck.

### Final model

| Component | Choice |
|---|---|
| Input | RGB (3 channels) concatenated with 6 Hessian-derived channels = 9 channels per pixel |
| Backbone | U-Net, 4 encoder/decoder levels, base width 64, batch norm on |
| Output head | Single binary head with sigmoid activation |
| Loss | Dice loss |
| Post-processing | Distance-transform watershed on the predicted semantic mask |

The earlier draft used a multi-head architecture with semantic, SDF, and boundary heads and a weighted combined loss. The architecture ablation (Scenario 1) showed that the extra heads cost more than they paid back on this dataset. The Hessian prior still helps, but only when injected as input augmentation, not as a multi-task output signal.

### The six Hessian channels

At each pixel of the smoothed grayscale image (`0.2R + 0.1G + 0.7B`, inverted so nuclei are bright) we compute the 2x2 Hessian and its two eigenvalues lambda_1 >= lambda_2. The signs and magnitudes of those eigenvalues classify the local intensity surface, and that classification turns into the six channels.

| Channel | Name | Formula | What it captures |
|:---:|---|---|---|
| Ch1 | H&E grayscale | `0.2R + 0.1G + 0.7B`, inverted | Base intensity, biased toward hematoxylin-stained nuclei |
| Ch2 | Local maxima | `lambda_1 < 0 AND lambda_2 < 0 AND regional max` | Nucleus center candidates |
| Ch3 | Saddle points | `2|lambda_1 * lambda_2| / (lambda_1^2 + lambda_2^2)` where signs differ | Touching-boundary candidates |
| Ch4 | Hessian determinant character | `0.5 + (lambda_1 * lambda_2) / (lambda_1^2 + lambda_2^2)` | Blob (>0.5) vs saddle (<0.5) per pixel |
| Ch5 | SDF approximation | `0.5 * (1 - (lambda_1 + lambda_2) / (|lambda_1| + |lambda_2|))` | Geometric proxy for the signed distance to the boundary |
| Ch6 | Eigenvalue ratio | `|lambda_1| / (|lambda_1| + |lambda_2| + eps)` | Blobiness, separates round nuclei from elongated fibers |

Ch4 and Ch5 use scale-invariant normalization. The meaningful zero point of the determinant and the curvature sign lands at 0.5 in every patch, instead of drifting with each patch's local min and max. An earlier implementation used per-patch min-max normalization, which scrambled the topological sign across patches and made the network learn nothing from those channels.

### Three experimental scenarios

Each scenario answers one research question. Every variant is trained on three random seeds (42, 123, 2024) with the same training budget. Results are reported as mean ± std across seeds.

**Scenario 1: architecture ablation.** Tests whether Hessian features help, and how they should be combined with the RGB image.

| Variant | Input | Architecture | Loss |
|---|---|---|---|
| `baseline1_unet_gray_dice` | Grayscale 1ch | U-Net binary | Dice |
| `baseline2_unet_rgb_dice` | RGB 3ch | U-Net binary | Dice |
| `baseline3_unet_sdf` | Grayscale 1ch | U-Net multihead | Dice + SDF |
| `baseline4_unet_6ch_dice` | Hessian 6ch | U-Net binary | Dice |
| `baseline5_rgb_plus_hessian` | RGB + Hessian = 9ch | U-Net binary | Dice |
| `proposed_6ch_full` | Hessian 6ch | U-Net multihead | Dice + SDF + Boundary |

`baseline5` versus `baseline2` is the cleanest test of the proposed idea: same architecture, same loss, same post-processing, only the input changes. `baseline4` versus `baseline2` is the alternative framing where Hessian replaces RGB, and it loses, which is informative on its own.

**Scenario 2: loss ablation.** Tests the eight combinations of Dice, SDF, and boundary loss on the multi-head architecture. The result is reported as a negative finding: even the best multi-head loss combination underperforms the single-head Dice baseline from Scenario 1. The exception is `dice_boundary`, which is the strongest entry in the multi-head family and shows that the boundary head is a useful auxiliary signal even though it does not justify the extra complexity overall.

| Variant | Dice weight | SDF weight | Boundary weight |
|---|:---:|:---:|:---:|
| `dice_only` | 1.0 | 0.0 | 0.0 |
| `sdf_only` | 0.0 | 1.0 | 0.0 |
| `boundary_only` | 0.0 | 0.0 | 1.0 |
| `dice_sdf` | 0.5 | 0.5 | 0.0 |
| `dice_boundary` | 0.5 | 0.0 | 0.5 |
| `sdf_boundary` | 0.0 | 0.5 | 0.5 |
| `equal_weight` | 0.33 | 0.33 | 0.33 |
| `proposed` | 0.4 | 0.4 | 0.2 |

**Scenario 3: channel ablation.** Adds one Hessian channel at a time, in order, to measure each channel's contribution.

| Variant | Channels | Adds on top of the previous row |
|---|---|---|
| `ch1` | [0] | Grayscale only |
| `ch1_2` | [0,1] | Local maxima |
| `ch1_2_3` | [0,1,2] | Saddle points |
| `ch1_2_3_4` | [0,1,2,3] | Hessian determinant |
| `ch1_2_3_4_5` | [0,1,2,3,4] | SDF approximation |
| `ch1_2_3_4_5_6` | [0,1,2,3,4,5] | Eigenvalue ratio |

### What the experiments found

On the held-out test set (mean ± std across three seeds):

- `baseline5` (RGB + Hessian, 9 channels) reaches AJI 0.395 ± 0.007, against `baseline2` (RGB 3 channels) at 0.381 ± 0.021. The accuracy gap is small, but the variance is about three times tighter, which is the more useful difference in practice on a 30-image dataset.
- `baseline4` (Hessian replaces RGB) does not beat `baseline2`. Hessian features help when they are added to RGB, not when they replace it. The right framing is feature injection, not feature substitution.
- `proposed_6ch_full` (multi-head + combined loss) loses to `baseline5`. The auxiliary SDF and boundary heads cost more than they earn back on this dataset.
- In the channel ablation, Ch2 (local maxima) and Ch5 (SDF approximation) are the two biggest single-channel contributions on global AJI. Ch3 (saddle points) does not move global AJI much, and Ch6 (eigenvalue ratio) is roughly neutral at the end of the chain.

**The saddle channel story is in the validation diagnostics.** Global AJI averages over every nucleus, so any effect that only matters when two nuclei are touching gets diluted. A separate evaluation on the validation set measures the rate at which two touching ground-truth nuclei get assigned to the same predicted instance (`touch_merge_rate`). Adding Ch3 reduces this from 0.427 to 0.396, a 7% relative drop with std 0.014. Split errors also drop (0.148 to 0.112). The saddle channel works at the task it was designed for, even though the test on global AJI does not show it.

### A negative finding worth reporting

We also tested multi-scale Hessian (per-pixel scale selection over sigma = {1, 2, 4} with Lindeberg gamma-normalization) combined with a magnitude gate that suppresses noisy ratio values in flat background regions. On the validation set this hurt every variant and inflated variance heavily. The all-six-channel `touch_merge_rate` jumped from 0.382 to 0.630, and the all-six-channel AJI collapsed from 0.426 to 0.170 with std 0.143. The most likely reason is that per-pixel argmax over scales creates patchy spatial discontinuities, and the gate was hard to tune with the gamma-normalized energy range. The final model uses single-scale (sigma = 1) with the gate disabled. The hooks are still in `configs/default.yaml` under `features.hessian_scales` and `features.magnitude_gate` so the experiment is reproducible.

## Dataset

CryoNuSeg is a small, organ-diverse H&E benchmark from BioImage Analysis. The v4 Kaggle release ships 30 cryosectioned tissue images at 512x512 resolution, with instance masks at uint16 precision. Filenames follow the pattern `Human_<Organ>_<NN>.tif`. The 30 images are spread across 10 organs, with 3 images per organ.

Download the dataset from Kaggle and place it under `data/raw/cryonuseg/`:

```
data/
└── raw/
    └── cryonuseg/
        ├── tissue images/    # 30 H&E images (.tif, 512x512, RGB)
        ├── label masks/      # 30 instance masks (.tif, uint16)
        └── ...               # other folders are ignored
```

We use a cross-organ split, which is harder than the more common patch-level random split. The validation and test organs are not seen during training, so the model has to generalize to unseen tissue types. The split is documented in `notebooks/preprocess_dataset.ipynb` and the patch IDs land in `data/splits/{train,val,test}_ids.txt`.

| Split | Organs | Images | Patches |
|---|---|---|---|
| Train | AdrenalGland, Larynx, LymphNodes, Mediastinum, Pancreas, Pleura, Thymus | 21 | 189 (256x256, stride 128) |
| Val | ThyroidGland | 3 | 27 (256x256, stride 128) |
| Test | Skin, Testes | 6 | 24 (256x256, stride 256, non-overlap) |

Preprocessing produces five per-patch artefacts under `data/processed/`:

| Folder | Content |
|---|---|
| `rgb/` | Stain-normalized RGB patches (256x256x3 float32, [0,1]). Used by the on-the-fly augmentation path. |
| `channels/` | Pre-computed 6-channel Hessian tensor (256x256x6 float32). Used by val and test. |
| `sdf/` | Ground-truth signed distance function, clipped to [-1, 1] with `sdf_max_distance = 20`. |
| `boundary/` | Per-instance eroded boundary map (uint8, {0, 1}). |
| `instances/` | Per-patch instance mask (uint16). |

> `data/` is gitignored. The dataset must be downloaded and placed locally before any training notebook is executed.

## Running the experiments

### Requirements

- Python 3.12 or newer (development happened on 3.12)
- PyTorch 2.0 or newer
- A CUDA-capable GPU is recommended; CPU works for the smoke test and small inference jobs but a full scenario takes hours on CPU

Install PyTorch with the CUDA build that matches your driver, then install the rest:

```bash
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r requirements.txt
```

The full dependency list is in `requirements.txt`. The notable extras beyond PyTorch are `scipy`, `scikit-image`, `albumentations`, and `pyyaml`.

### Smoke test

The smoke test verifies the end-to-end pipeline on synthetic data without needing the real dataset. It runs in about 10 seconds on CPU.

```bash
python run.py --smoke-test
```

This builds the model, runs two epochs on a tiny synthetic scenario, and evaluates, in a temporary folder that is removed afterwards. If this passes, the pipeline is wired correctly.

### Preprocessing

Open and run `notebooks/preprocess_dataset.ipynb` once. It applies Macenko stain normalization, builds the six Hessian channels per patch with the current config, generates the SDF and boundary ground truth, and writes everything under `data/processed/`. Re-run it any time `features.*` or `preprocessing.*` settings change in `configs/default.yaml`.

### Running the three scenarios

The recommended entry point is `notebooks/run_experiments.ipynb`. It calls the trainer directly inside the kernel, with one cell per scenario. The same training function is available from the shell for headless or SSH workflows:

```bash
python run.py --config configs/experiment_1_architecture.yaml
python run.py --config configs/experiment_3_loss_ablation.yaml
python run.py --config configs/experiment_4_channel_ablation.yaml
```

Training is resume-aware. If `seed_<N>/best.pth` and `seed_<N>/test_metrics.json` already exist for a given variant and seed, that combination is skipped and its cached metrics are reused. Delete the seed folder to force a rerun.

For long jobs over SSH, run under nohup and tail the log:

```bash
mkdir -p logs
nohup python run.py --config configs/experiment_1_architecture.yaml > logs/exp1.log 2>&1 &
tail -f logs/exp1.log
```

### Touching-nucleus diagnostics

After the architecture or channel ablation finishes, run the touching-nucleus evaluation on the validation set. This is the analysis that recovers the saddle channel's contribution from under the noise of global AJI:

```bash
python -m src.evaluation.touching_eval --config configs/experiment_4_channel_ablation.yaml --split val
```

The script loads each variant's best checkpoint, runs inference, and prints a table with AJI, per-image merge rate, per-image split rate, and the touching-pair merge rate over the full set of touching ground-truth pairs in the split. The test split is supported but should be evaluated once at the end of the project, not during development, to keep the final test numbers honest.

### Configuration

Every hyperparameter lives in `configs/default.yaml`. Scenario YAMLs only contain the delta from the default, so the overrides are short and readable. The configuration loader (`src/utils/config_loader.py`) performs a deep merge of `default.yaml`, the scenario's `base` block, and each variant's `overrides` block, in that order, so a single value can be overridden cleanly per variant without touching the rest.

Notable sections:

| Section | What it controls |
|---|---|
| `preprocessing` | Stain normalization method, Gaussian smoothing sigma, SDF clipping distance |
| `features` | Hessian sigma (or scales list), derivative method, channel-specific parameters, magnitude gate |
| `augmentation` | Geometric and photometric augmentation probabilities, on-the-fly Hessian recompute toggle |
| `model` | Input mode (`channels`, `rgb`, or `rgb_channels`), channel subset, architecture type, depth, width |
| `loss` | Component weights and the near-boundary reweighting for the SDF loss |
| `training` | Batch size, epoch budget, optimizer settings, scheduler, AMP toggle, num_workers, device |
| `inference` | Postprocess mode (`semantic`, `sdf`, or `auto`), watershed parameters, minimum instance area |
| `evaluation` | IoU threshold for PQ matching, boundary tolerance for BF score |

## Output layout

Each scenario writes to its own folder under `outputs/`:

```
outputs/
├── exp1_architecture/
│   ├── summary.json              # mean +/- std for every metric across every variant
│   ├── summary.csv               # same data in CSV form
│   ├── per_seed_metrics.json     # raw per-seed numbers
│   └── <variant_name>/
│       └── seed_<seed>/
│           ├── best.pth          # checkpoint with the best validation AJI for this seed
│           ├── history.json      # loss and validation metrics per epoch
│           └── test_metrics.json # test metrics for this seed
├── exp3_loss_ablation/           # same structure
└── exp4_channel_ablation/        # same structure
```

`summary.json` and `summary.csv` are the paper-ready artefacts. `per_seed_metrics.json` keeps the raw numbers for re-aggregation or for plotting per-seed scatter. `history.json` and `test_metrics.json` are useful when something looks off and you want to inspect a single training run rather than the aggregate.

The notebook `run_experiments.ipynb` includes plotting cells that load these JSONs and produce comparison figures.

## Limitations

The negative findings above already cover the main scientific limitations. The practical ones are worth listing separately so they are not ignored.

- The dataset is small: 30 images, 24 test patches, 27 validation patches. With three seeds per variant the confidence intervals are wide, and small effects (Δ AJI < 0.01) are usually within run-to-run noise. Five or more seeds would be more credible.
- The cross-organ split makes generalization to unseen tissue harder than the in-domain patch-level splits used by most papers, so the absolute AJI numbers (around 0.40 on the test set) sit below typical CryoNuSeg leaderboard values. The within-paper comparisons are still valid, but cross-paper comparisons need to account for the different split.
- We do not compare directly against published SOTA models like HoVer-Net or StarDist on this exact split. The comparisons here are between variants of the same code path, which is the right granularity for the ablation questions but not for an absolute ranking against the field.
- Mixed-precision (AMP) training and cuDNN non-determinism mean two runs with the same seed do not produce bit-identical metrics. We saw 1 to 3% variation across reruns of the same configuration, which is part of why we report std across seeds rather than a single number.
- The test set was inspected during development. We mitigated this by moving the saddle-channel touching analysis and the multi-scale ablation to the validation set, but readers should treat the final test numbers as point estimates with the usual caveats of small-sample evaluation.
- The model assumes 256x256 patches and was not tested on larger tiles. Inference at full image resolution would need either tiling with stitching, which is straightforward, or a one-off retraining at a larger crop size, which is not.

## Acknowledgements

The CryoNuSeg dataset was introduced by Mahbod et al. (2021) and made available via the Kaggle release maintained by the IPA team. The Hessian-Morse channel construction draws on the broader literature on differential-geometric features for biomedical image analysis, including Frangi's vesselness filter and Lindeberg's work on scale-space theory. The U-Net backbone follows Ronneberger et al. (2015). Implementation choices for the AJI matching rule follow Kumar et al. (2017) with the unique-prediction variant used by HoVer-Net, and the panoptic quality formulation follows Kirillov et al. (2019). The watershed post-processing is the standard marker-based variant from `scikit-image`. We thank the maintainers of PyTorch, scipy, scikit-image, and albumentations for the underlying tools.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for the full text.
