# src/ API Reference

This file documents every public function and class in the `src/` directory. All modules follow a composable design: low-level functions do one thing and can be called independently; high-level functions orchestrate the low-level ones without duplicating logic.

All public symbols are re-exported through each package's `__init__.py`, so you can import directly from the package:

```python
from src.features import build_six_channels, detect_saddle_points
from src.evaluation import compute_aji_single, compute_pq_single
```

---

## Table of contents

- [src.utils](#srcutils)
- [src.data](#srcdata)
- [src.features](#srcfeatures)
- [src.models](#srcmodels)
- [src.losses](#srclosses)
- [src.training](#srctraining)
- [src.inference](#srcinference)
- [src.evaluation](#srcevaluation)
- [src.visualization](#srcvisualization)

---

## src.utils

General-purpose helpers used throughout the codebase. Import from `src.utils` or from the individual submodule.

### `config_loader.py`

```python
from src.utils.config_loader import load_config, merge_configs, get_config
```

**`load_config(path: str) -> dict`**
Reads a YAML file and returns its contents as a plain Python dict. Raises `FileNotFoundError` if the path does not exist.

**`merge_configs(default: dict, override: dict) -> dict`**
Deep-merges two config dicts. Nested dicts are merged recursively; scalar values in `override` replace those in `default`. Returns a new dict; neither input is modified.

```python
base   = {"model": {"base_filters": 64, "num_levels": 4}, "training": {"lr": 0.001}}
change = {"model": {"base_filters": 32}}
result = merge_configs(base, change)
# result["model"]["num_levels"] is still 4
# result["model"]["base_filters"] is now 32
```

**`get_config(path: str = None) -> dict`**
The function most code should use. Loads `configs/default.yaml` and optionally deep-merges an experiment config on top of it. Pass `None` to get the defaults only.

```python
config = get_config()                                  # defaults only
config = get_config('configs/experiment_1_ablation.yaml')  # merged
```

---

### `seed.py`

```python
from src.utils.seed import set_seed
```

**`set_seed(seed: int) -> None`**
Sets the random seed for Python's `random` module, NumPy, and PyTorch (both CPU and CUDA). Also enables `torch.backends.cudnn.deterministic`. Call this once at the top of every training script or notebook.

```python
set_seed(42)
```

---

### `logger.py`

```python
from src.utils.logger import get_logger
```

**`get_logger(name: str, level: str = "INFO") -> logging.Logger`**
Returns a named logger with a consistent `[YYYY-MM-DD HH:MM:SS] [LEVEL] name: message` format. Calling this multiple times with the same name returns the same logger without duplicating handlers.

```python
logger = get_logger("training")
logger.info("Epoch 1 started")
```

---

### `io.py`

```python
from src.utils.io import save_numpy, load_numpy, save_checkpoint, load_checkpoint, ensure_dir
```

**`ensure_dir(path: str) -> None`**
Creates a directory and all missing parents. Does nothing if the directory already exists.

**`save_numpy(array: np.ndarray, path: str) -> None`**
Saves a NumPy array to a `.npy` file. Creates parent directories automatically.

**`load_numpy(path: str) -> np.ndarray`**
Loads a `.npy` file. Raises `FileNotFoundError` if the path does not exist.

**`save_checkpoint(state: dict, path: str) -> None`**
Saves an arbitrary dict (typically `model.state_dict()` plus metadata) using `torch.save`. Creates parent directories automatically.

**`load_checkpoint(path: str) -> dict`**
Loads a checkpoint from disk with `map_location="cpu"` so it works on machines without a GPU.

---

## src.data

Handles everything between raw images on disk and tensors in the training loop.

### `preprocessing.py`

```python
from src.data.preprocessing import (
    extract_nucleus_channel,
    apply_gaussian_smoothing,
    normalize_to_unit_range,
    extract_patches,
    apply_stain_normalization,
)
```

**`extract_nucleus_channel(rgb_image: np.ndarray) -> np.ndarray`**
Converts an RGB H&E image to a grayscale channel that emphasizes nuclei. Computes `0.2*R + 0.1*G + 0.7*B` (hematoxylin absorbs blue, so the blue channel carries most of the nucleus signal), then inverts so nuclei appear bright. Accepts float32 in [0,1] or uint8 in [0,255]. Returns float32 in [0,1] with shape (H, W).

**`apply_gaussian_smoothing(image: np.ndarray, sigma: float) -> np.ndarray`**
Applies Gaussian smoothing to a 2D array. Used before Hessian computation to suppress noise. Returns float32 with the same shape.

**`normalize_to_unit_range(array: np.ndarray) -> np.ndarray`**
Min-max normalizes an array to [0, 1]. Returns a zero array for constant inputs.

**`extract_patches(image: np.ndarray, patch_size: int, stride: int) -> list`**
Extracts overlapping square patches from an image. Patches that would extend beyond the image boundary are skipped. Returns a list of arrays each with shape `(patch_size, patch_size)` or `(patch_size, patch_size, C)`.

**`apply_stain_normalization(rgb_image, reference, method="macenko") -> np.ndarray`**
Normalizes stain appearance toward a reference image. Uses the `staintools` library when available; otherwise falls back to per-channel histogram matching via `skimage.exposure.match_histograms`.

---

### `sdf_generation.py`

```python
from src.data.sdf_generation import mask_to_sdf, instance_mask_to_sdf, mask_to_boundary
```

**`mask_to_sdf(binary_mask: np.ndarray) -> np.ndarray`**
Computes a normalized Signed Distance Function from a binary mask. The convention used throughout this project: negative inside the nucleus, positive outside, zero at the boundary. The output is clipped and scaled to [-1, 1].

```python
sdf = mask_to_sdf(nucleus_binary_mask)
semantic_pred = (sdf < 0)   # nuclei are where SDF is negative
```

**`instance_mask_to_sdf(instance_mask: np.ndarray) -> np.ndarray`**
Computes a combined SDF from an integer instance map (where each unique positive integer is a separate nucleus). Each instance contributes its own SDF; contributions are summed and the result is normalized to [-1, 1].

**`mask_to_boundary(binary_mask: np.ndarray, thickness: int = 1) -> np.ndarray`**
Extracts boundary pixels using morphological erosion. A pixel is on the boundary if it belongs to the foreground but not to the eroded foreground. Returns float32 with 1.0 at boundary pixels.

---

### `augmentation.py`

```python
from src.data.augmentation import get_geometric_transform, apply_photometric_to_raw
```

This module implements a two-tier augmentation strategy required by the multi-channel design.

**Tier 1 (geometric):** Safe to apply uniformly to all 6 channels and the ground truth SDF simultaneously, because Hessian eigenvalues are invariant under orthogonal transforms. Flip or rotate the whole tensor; no recomputation needed.

**Tier 2 (photometric):** Applied to the raw image only, after which all Hessian channels must be recomputed from the modified image. Applying brightness changes directly to Channel 1 while leaving Channels 2-6 unchanged would break the mathematical consistency between channels.

**`get_geometric_transform(config: dict = None) -> albumentations.Compose`**
Returns an albumentations Compose transform with `additional_targets` pre-configured for all 6 channels and the SDF ground truth. Supports horizontal flip, vertical flip, and 90-degree rotation.

```python
transform = get_geometric_transform(config)
result = transform(
    image=ch1, ch2=ch2, ch3=ch3, ch4=ch4, ch5=ch5, ch6=ch6, sdf=gt_sdf
)
```

**`apply_photometric_to_raw(raw_image: np.ndarray, config: dict = None) -> np.ndarray`**
Applies brightness/contrast jitter, Gaussian noise, and HED stain augmentation to a raw H&E image. Returns a float32 image in [0, 1]. After calling this, recompute all 6 Hessian channels from the returned image.

---

### `dataset.py`

```python
from src.data.dataset import CryoNuSegDataset
```

**`CryoNuSegDataset(root, split, config, transform=None, synthetic_mode=False, ...)`**
A PyTorch `Dataset` for CryoNuSeg. Each `__getitem__` returns a dict:

| Key | Shape | Type | Description |
|---|---|---|---|
| `"image"` | (6, H, W) | float32 | 6-channel Hessian input |
| `"semantic_mask"` | (1, H, W) | float32 | binary nucleus mask |
| `"sdf"` | (1, H, W) | float32 | signed distance function |
| `"boundary"` | (1, H, W) | float32 | boundary probability map |
| `"instance_mask"` | (H, W) | int64 | per-instance integer labels |

Set `synthetic_mode=True` to generate random tensors without real data. This is how all smoke tests work.

```python
# With real data
ds = CryoNuSegDataset(root="/path/to/repo", split="train", config=config)

# Without real data (for testing)
ds = CryoNuSegDataset(root=".", split="train", config={},
                      synthetic_mode=True, synthetic_count=16)
```

---

## src.features

The core research contribution. Every function here is publicly accessible for EDA, debugging, and generating paper figures.

### `hessian.py`

```python
from src.features.hessian import compute_hessian_components
```

**`compute_hessian_components(image: np.ndarray, sigma: float = 1.0) -> tuple`**
Computes second-order partial derivatives using repeated Sobel operators after Gaussian smoothing. Returns `(Ixx, Ixy, Iyy)`, each a float32 array with shape (H, W).

```python
Ixx, Ixy, Iyy = compute_hessian_components(grayscale_image, sigma=1.0)
```

---

### `eigenvalues.py`

```python
from src.features.eigenvalues import compute_eigenvalues
```

**`compute_eigenvalues(Ixx, Ixy, Iyy) -> tuple`**
Computes per-pixel eigenvalues of the 2x2 Hessian matrix using the analytical formula:

```
trace = Ixx + Iyy
det   = Ixx * Iyy - Ixy^2
disc  = sqrt(max(0, (trace/2)^2 - det))

lambda_1 = trace/2 + disc   <- larger eigenvalue
lambda_2 = trace/2 - disc   <- smaller eigenvalue
```

Returns `(lambda_1, lambda_2)` as float32 arrays. Guaranteed: `lambda_1 >= lambda_2` element-wise at every pixel.

---

### `morse_points.py`

```python
from src.features.morse_points import detect_local_maxima, detect_saddle_points
```

**`detect_local_maxima(lambda_1, lambda_2, image, neighborhood=3, threshold=0.0) -> np.ndarray`**
Identifies pixels that are both Morse local maxima (both eigenvalues below `threshold`, meaning the intensity surface curves downward in all directions) and regional intensity maxima within the given neighborhood. These pixels are nucleus centroid candidates. Returns float32 with 1.0 at detected positions.

**`detect_saddle_points(lambda_1, lambda_2, soft=True) -> np.ndarray`**
Identifies pixels where `lambda_1` and `lambda_2` have opposite signs, meaning the intensity surface curves upward in one direction and downward in another. These are saddle points and appear at the narrow bridge between two adjacent touching nuclei.

With `soft=True` (default), returns `|lambda_1 * lambda_2|` where signs differ (a continuous strength map). With `soft=False`, returns a binary {0, 1} map. The soft version is better for the network because it provides gradient information about saddle point strength.

---

### `sdf_approximation.py`

```python
from src.features.sdf_approximation import (
    compute_hessian_determinant,
    compute_sdf_approximation,
    compute_eigenvalue_ratio,
)
```

**`compute_hessian_determinant(lambda_1, lambda_2) -> np.ndarray`**
Returns `lambda_1 * lambda_2` (the determinant of the Hessian matrix). Positive at blob interiors and flat regions; negative at saddle/boundary regions.

**`compute_sdf_approximation(lambda_1, lambda_2, scale=1.0) -> np.ndarray`**
Approximates the Signed Distance Function from mean Hessian curvature: `-tanh((lambda_1 + lambda_2) / 2 * scale)`. Provides the network with a geometrically informed initial estimate for the SDF prediction task. Returns values in (-1, 1).

**`compute_eigenvalue_ratio(lambda_1, lambda_2, epsilon=1e-6) -> np.ndarray`**
Computes `|lambda_1| / (|lambda_1| + |lambda_2| + epsilon)`. Values near 0.5 indicate isotropic structures (circular nuclei); values skewed toward 0 or 1 indicate elongated structures like fibers or vessels. Helps the network distinguish nuclei from non-nuclear tissue.

---

### `channel_builder.py`

```python
from src.features.channel_builder import (
    build_six_channels,
    build_channel_1, build_channel_2, build_channel_3,
    build_channel_4, build_channel_5, build_channel_6,
)
```

**`build_six_channels(image: np.ndarray, config: dict = None) -> np.ndarray`**
The main entry point. Accepts an RGB image `(H, W, 3)` or a grayscale image `(H, W)` and returns a `(H, W, 6)` float32 tensor with all channels normalized independently to [0, 1].

Channel layout:

| Index | Name | Source | Role |
|---|---|---|---|
| 0 | Original H&E | `extract_nucleus_channel` | Base intensity and texture |
| 1 | Local Maxima | `detect_local_maxima` | Nucleus centroid candidates |
| 2 | Saddle Points | `detect_saddle_points` | Touching boundary candidates |
| 3 | Hessian Determinant | `compute_hessian_determinant` | Topological character |
| 4 | SDF Approximation | `compute_sdf_approximation` | Level set initialization |
| 5 | Eigenvalue Ratio | `compute_eigenvalue_ratio` | Blobiness measure |

```python
channels = build_six_channels(rgb_image, config=config)
# channels.shape == (H, W, 6)
# channels[:, :, 2] is the saddle point map
```

**`build_channel_1` through `build_channel_6`**
Each builds a single channel independently. Useful for EDA: you can run one channel in isolation without computing all six.

```python
# Inspect only the saddle point channel on a test image
l1, l2 = compute_eigenvalues(*compute_hessian_components(grayscale, sigma=1.0))
saddle_map = build_channel_3(l1, l2)
```

---

## src.models

### `blocks.py`

```python
from src.models.blocks import ConvBlock, DownBlock, UpBlock, OutputHead
```

**`ConvBlock(in_channels, out_channels, kernel_size=3, use_bn=True)`**
Two consecutive Conv2d + BatchNorm + ReLU layers. The standard double-convolution unit used throughout the U-Net.

**`DownBlock(in_channels, out_channels, use_bn=True)`**
Encoder block: ConvBlock followed by 2x2 MaxPool. `forward(x)` returns `(skip, pooled)` where `skip` has the original spatial dimensions (used for the skip connection) and `pooled` is half the size.

**`UpBlock(in_channels, out_channels, use_bn=True)`**
Decoder block: transposed convolution to double spatial dimensions, concatenation with the skip connection, then a ConvBlock. Handles odd spatial dimensions by padding automatically.

**`OutputHead(in_channels, out_channels, activation)`**
A 1x1 convolution followed by an activation function. Accepts `"sigmoid"`, `"tanh"`, or `"none"`.

---

### `unet_base.py`

```python
from src.models.unet_base import UNetBase
```

**`UNetBase(in_channels=3, out_channels=1, base_filters=64, num_levels=4, output_activation="sigmoid", use_bn=True)`**
Standard U-Net with a single output head. Used as the baseline in all ablation experiments.

```python
# Baseline-1: grayscale input
model = UNetBase(in_channels=1, base_filters=64)

# Baseline-2: RGB input
model = UNetBase(in_channels=3, base_filters=64)

output = model(torch.randn(1, 3, 256, 256))
# output.shape == (1, 1, 256, 256), values in [0, 1]
```

---

### `unet_multihead.py`

```python
from src.models.unet_multihead import UNetMultiHead
```

**`UNetMultiHead(in_channels=6, base_filters=64, num_levels=4, use_bn=True)`**
The proposed architecture. Same encoder-decoder backbone as `UNetBase`, but with three independent output heads branching from the final decoder features.

```python
model = UNetMultiHead(in_channels=6, base_filters=64)
output = model(torch.randn(1, 6, 256, 256))

output["semantic"]  # (1, 1, 256, 256) in [0, 1] via sigmoid
output["sdf"]       # (1, 1, 256, 256) in (-1, 1) via tanh
output["boundary"]  # (1, 1, 256, 256) in [0, 1] via sigmoid
```

---

## src.losses

```python
from src.losses import DiceLoss, SDFLoss, BoundaryLoss, CombinedLoss
```

All loss classes are `nn.Module` subclasses and are differentiable.

**`DiceLoss(smooth=1.0)`**
Soft Dice loss: `1 - (2 * intersection + smooth) / (sum_pred + sum_gt + smooth)`. Accepts sigmoid-activated predictions and binary targets, both `(B, 1, H, W)`.

**`SDFLoss(loss_type="l1")`**
L1 or L2 regression loss between predicted and ground truth SDF. L1 is the default because it does not over-penalize large errors at nucleus centers. Accepts `(B, 1, H, W)` tensors.

**`BoundaryLoss(pos_weight=5.0)`**
Weighted BCE for boundary prediction. Boundary pixels are rare (maybe 5% of a patch), so without weighting the network ignores them. The `pos_weight=5.0` default gives boundary pixels five times the loss weight of background pixels.

**`CombinedLoss(dice_weight=0.4, sdf_weight=0.4, boundary_weight=0.2, ...)`**
Weighted sum of the three losses above. Accepts a `predictions` dict (matching `UNetMultiHead` output) and a `targets` dict.

```python
loss_fn = CombinedLoss(dice_weight=0.4, sdf_weight=0.4, boundary_weight=0.2)
result = loss_fn(predictions, targets)

result["total"]     # scalar: the weighted sum used for backprop
result["dice"]      # scalar: unweighted Dice component (for monitoring)
result["sdf"]       # scalar: unweighted SDF component
result["boundary"]  # scalar: unweighted boundary component
```

Returning all components separately makes it easy to plot per-component training curves and diagnose which loss is dominating.

---

## src.training

```python
from src.training import (
    train_one_step, validate_one_step,
    train_one_epoch, validate,
    Trainer,
    EarlyStopping, ModelCheckpoint, LoggingCallback,
    get_scheduler,
)
```

### Low-level functions

These are publicly exposed so you can build custom training loops without reimplementing the basics.

**`train_one_step(model, batch, loss_fn, optimizer, device) -> dict`**
One forward pass, one backward pass, one optimizer step. Returns a dict of loss values as Python floats.

**`validate_one_step(model, batch, loss_fn, device) -> dict`**
One forward pass with `torch.no_grad()`. No gradients are stored. Same return format as `train_one_step`.

**`train_one_epoch(model, dataloader, loss_fn, optimizer, device, callbacks=None) -> dict`**
Runs `train_one_step` over the full dataloader and returns averaged loss values. Calls `callback.on_batch_end(losses)` after each step if callbacks are provided.

**`validate(model, dataloader, loss_fn, device) -> dict`**
Runs `validate_one_step` over the full dataloader and returns averaged loss values.

### Trainer class

**`Trainer(model, train_loader, val_loader, loss_fn, optimizer, config, callbacks=None, scheduler=None)`**
Orchestrates the full training loop. Internally calls `train_one_epoch` and `validate`; does not duplicate their logic.

```python
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    config=config,
    callbacks=[EarlyStopping(patience=20), LoggingCallback()],
    scheduler=scheduler,
)
history = trainer.train()
# history["train_total"] is a list of per-epoch total loss values
```

### Callbacks

**`EarlyStopping(patience=20, min_delta=1e-4, monitor="total", mode="min")`**
Stops training when the monitored metric has not improved by more than `min_delta` for `patience` consecutive epochs. Returns `"stop"` from `on_epoch_end` to signal the `Trainer`.

**`ModelCheckpoint(save_dir, save_best_only=True, monitor="total", mode="min")`**
Saves the model's state dict when the monitored metric improves. Set `save_best_only=False` to save every epoch.

**`LoggingCallback(log_every=1)`**
Prints a formatted line per epoch showing train and validation loss components.

### Scheduler factory

**`get_scheduler(optimizer, config)`**
Creates an LR scheduler based on `config["training"]["lr_scheduler"]`. Returns a `CosineAnnealingLR` for `"cosine"` and `ReduceLROnPlateau` for `"plateau"`. Returns `None` for unrecognized values, which the `Trainer` handles gracefully.

---

## src.inference

```python
from src.inference import (
    predict_single, predict_batch, Predictor,
    threshold_sdf, find_instance_seeds, apply_watershed,
    clean_small_instances, fill_holes_per_instance,
    postprocess_to_instances, predict_and_postprocess,
)
```

### Prediction

**`predict_single(model, image_tensor, device) -> dict`**
Forward pass on one image. Accepts `(C, H, W)` or `(1, C, H, W)`. Returns a dict of tensors on CPU.

**`predict_batch(model, image_batch, device) -> dict`**
Forward pass on a batched `(B, C, H, W)` tensor. Returns a dict of tensors on CPU.

**`Predictor(model, config)`**
Class wrapper around `predict_single`. Reads the device from `config["inference"]["device"]`.

### Post-processing pipeline

Each step is independently callable. The order below matches the pipeline:

**`threshold_sdf(sdf, threshold=0.0) -> np.ndarray`**
Returns a boolean mask where `sdf < threshold`. Pixels inside nuclei have negative SDF values, so the default threshold of 0.0 correctly separates foreground from background.

**`find_instance_seeds(sdf, min_distance=5, threshold_abs=0.3) -> np.ndarray`**
Finds local minima of the SDF (equivalently, local maxima of `-SDF`) as nucleus centroid seeds. Uses `skimage.feature.peak_local_max`. Returns a boolean array.

**`apply_watershed(sdf, seeds, mask) -> np.ndarray`**
Marker-based watershed using the SDF as the elevation map and the seeds as markers. Returns an integer instance map; 0 is background.

**`clean_small_instances(instance_map, min_area=10) -> np.ndarray`**
Removes instances with fewer pixels than `min_area`. Useful for filtering false positives from noisy predictions.

**`fill_holes_per_instance(instance_map) -> np.ndarray`**
Fills internal holes in each instance using `scipy.ndimage.binary_fill_holes`. Processed per-instance to avoid merging adjacent nuclei.

### High-level functions

**`postprocess_to_instances(predictions, config) -> np.ndarray`**
Runs the full five-step pipeline from a predictions dict to an integer instance map. Reads all parameters from `config["inference"]`.

**`predict_and_postprocess(model, image, config) -> np.ndarray`**
End-to-end: calls `predict_single` then `postprocess_to_instances`. The easiest way to go from a raw image tensor to instance labels.

```python
instance_map = predict_and_postprocess(model, image_tensor, config)
# instance_map.shape == (H, W), dtype int32
# unique values (excluding 0) are individual nucleus IDs
```

---

## src.evaluation

```python
from src.evaluation import (
    compute_aji_single,
    compute_pq_single,
    compute_dice_single,
    compute_jaccard_single,
    compute_boundary_f1_single,
    compute_all_metrics_single,
    compute_metrics_batch,
)
```

All single-image functions accept integer instance maps or binary masks as numpy arrays and return Python floats. They handle edge cases (empty predictions, empty ground truth) without raising exceptions.

**`compute_aji_single(pred_instance_map, gt_instance_map) -> float`**
Aggregated Jaccard Index. Greedily matches each GT nucleus to the predicted nucleus with the highest IoU. Unmatched predictions add their full area to the denominator. Returns a value in [0, 1].

**`compute_pq_single(pred_instance_map, gt_instance_map, iou_threshold=0.5) -> dict`**
Panoptic Quality. Returns `{"pq", "sq", "rq", "tp", "fp", "fn"}`.
- `sq` (Segmentation Quality): mean IoU of matched pairs
- `rq` (Recognition Quality): F1 of instance detection
- `pq = sq * rq`

**`compute_dice_single(pred_mask, gt_mask) -> float`**
Pixel-level Dice coefficient on binary masks. Returns 1.0 when both masks are empty.

**`compute_jaccard_single(pred_mask, gt_mask) -> float`**
Pixel-level Jaccard index (IoU) on binary masks. Returns 1.0 when both masks are empty.

**`compute_boundary_f1_single(pred_mask, gt_mask, tolerance=2) -> float`**
Boundary F1 score. A boundary pixel counts as correct if it falls within `tolerance` pixels of the other boundary. Sensitive to boundary localization quality; a good complement to Dice which measures overall overlap.

**`compute_all_metrics_single(pred_instance_map, gt_instance_map, ...) -> dict`**
Runs all five metrics in one call. Returns a dict with keys `"aji"`, `"pq"`, `"sq"`, `"rq"`, `"dice"`, `"jaccard"`, `"boundary_f1"`.

**`compute_metrics_batch(predictions, ground_truths, metric_names=None, ...) -> dict`**
Runs `compute_all_metrics_single` over a list of image pairs. Returns per-image lists and `"mean_*"` keys for the averages.

```python
results = compute_metrics_batch(pred_list, gt_list)
print(results["mean_aji"])    # average AJI over all images
print(results["aji"])         # per-image AJI scores as a list
```

---

## src.visualization

All functions return a `matplotlib.Figure` object. They save to a file when `save_path` is provided, with `bbox_inches="tight"` and `dpi=150`. Close figures with `plt.close(fig)` after saving to free memory.

```python
from src.visualization import (
    visualize_six_channels,
    visualize_prediction,
    visualize_instance_map,
    plot_learning_curves,
    plot_metric_comparison,
    plot_data_efficiency,
    plot_ablation_heatmap,
)
```

**`visualize_six_channels(channels, titles=None, save_path=None, figsize=(18, 6)) -> Figure`**
Displays all 6 input channels in a 2x3 grid. Channel 0 uses a grayscale colormap; the remaining channels use perceptually distinct colormaps to make feature activations easier to read.

```python
channels = build_six_channels(image, config=config)
fig = visualize_six_channels(channels, save_path="outputs/figures/pilot.png")
plt.close(fig)
```

**`visualize_prediction(image, prediction, ground_truth=None, save_path=None) -> Figure`**
Side-by-side view of the input image, semantic prediction, SDF map, and boundary map. Adds a ground truth column when `ground_truth` is provided.

**`visualize_instance_map(image, instance_map, save_path=None) -> Figure`**
Overlays a colored instance segmentation map on the grayscale image. Each nucleus gets a distinct color from the `tab20` colormap.

**`plot_learning_curves(history, metrics=None, save_path=None) -> Figure`**
Plots train and validation loss curves per epoch. Pass `metrics=["total", "dice"]` to show a subset.

**`plot_metric_comparison(results, metric, save_path=None) -> Figure`**
Bar chart comparing one metric across multiple methods. Expects `{"Method Name": value}`.

**`plot_data_efficiency(results, metric, save_path=None) -> Figure`**
Line plot of metric vs. training data fraction. Expects `{"Method Name": {0.25: val, 0.5: val, ...}}`.

**`plot_ablation_heatmap(results, save_path=None) -> Figure`**
Annotated heatmap for the loss ablation experiment. Expects `{"Config Name": {"aji": val, "pq": val, ...}}`.

---

## Design principles

**Composable API.** Every pipeline step is a standalone function with a clear input and output. The high-level functions (`build_six_channels`, `postprocess_to_instances`, `Trainer.train`) call the low-level ones; they do not reimplement the same logic.

**No magic numbers.** Thresholds, sizes, and weights come from the config dict. Notebooks load a config and pass it to functions; nothing is hardcoded.

**No installation side effects.** Import any module and it will not modify global state, write to disk, or start training. All side effects are explicit (you call `save_numpy`, you call `trainer.train()`).

**Synthetic-data-safe.** Every module works on in-memory arrays. The smoke tests never touch disk beyond what is strictly necessary and never load the real dataset.
