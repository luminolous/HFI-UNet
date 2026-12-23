"""Watershed-based instance segmentation from predicted SDF maps.

Pipeline (low-level steps, each independently callable):
    1. threshold_sdf       -> binary semantic mask (SDF < 0 = nucleus)
    2. find_instance_seeds -> local minima of SDF (= local maxima of -SDF)
    3. apply_watershed     -> marker-based watershed on SDF landscape
    4. clean_small_instances -> remove tiny false-positive instances
    5. fill_holes_per_instance -> morphological hole filling per instance

High-level:
    postprocess_to_instances  -> runs steps 1-5 from a predictions dict
    predict_and_postprocess   -> model inference + postprocessing end-to-end
"""

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import binary_fill_holes, find_objects, label

# Lazily imported to avoid hard import-time failure when scikit-image is not
# installed yet. Actual functions raise ImportError at call time if missing.
def _peak_local_max(*args, **kwargs):
    from skimage.feature import peak_local_max
    return peak_local_max(*args, **kwargs)

def _watershed(*args, **kwargs):
    from skimage.segmentation import watershed
    return watershed(*args, **kwargs)

__all__ = [
    "threshold_sdf",
    "find_instance_seeds",
    "apply_watershed",
    "clean_small_instances",
    "fill_holes_per_instance",
    "postprocess_to_instances",
    "semantic_to_instances",
    "predictions_to_instances",
    "predict_and_postprocess",
]


def threshold_sdf(
    sdf: np.ndarray, threshold: float = 0.0
) -> np.ndarray:
    """Convert a predicted SDF map to a binary semantic mask.

    Pixels where sdf < threshold are classified as foreground (nucleus).
    This is consistent with the SDF convention: negative inside nucleus.

    Args:
        sdf: 2D float array with shape (H, W), values in [-1, 1].
        threshold: Boundary between nucleus (below) and background (above).

    Returns:
        Boolean array with shape (H, W). True where sdf < threshold.

    Raises:
        ValueError: If sdf is not 2D.
    """
    if sdf.ndim != 2:
        raise ValueError(f"Expected 2D SDF, got shape {sdf.shape}")
    return (sdf < threshold).astype(bool)


def find_instance_seeds(
    sdf: np.ndarray,
    min_distance: int = 5,
    threshold_abs: float = 0.3,
) -> np.ndarray:
    """Detect nucleus centroid seeds as local minima of the SDF.

    Local minima of SDF correspond to nucleus centroids (the most negative
    values, deepest inside each nucleus). Equivalent to local maxima of -SDF.

    Args:
        sdf: 2D float SDF map with shape (H, W).
        min_distance: Minimum number of pixels separating detected peaks.
                      Prevents multiple seeds per nucleus.
        threshold_abs: Minimum absolute value of -SDF at which a peak is
                       accepted. Filters out near-boundary seeds.

    Returns:
        Boolean array with shape (H, W). True at seed pixel locations.
    """
    neg_sdf = -sdf.astype(np.float64)
    coordinates = _peak_local_max(
        neg_sdf,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        exclude_border=False,  # keep nuclei that the image border cuts
    )
    seed_map = np.zeros(sdf.shape, dtype=bool)
    if len(coordinates) > 0:
        seed_map[coordinates[:, 0], coordinates[:, 1]] = True
    return seed_map


def apply_watershed(
    sdf: np.ndarray,
    seeds: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Apply marker-based watershed to separate touching nucleus instances.

    Uses the predicted SDF as the elevation map: low values (deep inside
    nuclei) are basins, high values (boundaries/background) are ridges.
    The watershed fills from each seed outward, stopping at ridges and
    the semantic mask boundary.

    Args:
        sdf: 2D float SDF map with shape (H, W). Used as elevation.
        seeds: Boolean or integer seed map with shape (H, W). True/non-zero
               pixels become individual watershed markers.
        mask: Boolean or binary mask with shape (H, W). Watershed only
              fills within foreground (True) pixels.

    Returns:
        Integer array with shape (H, W). Each nucleus instance has a unique
        positive integer label. Background is 0.
    """
    seed_labels, _ = label(seeds.astype(np.uint8))
    instance_map = _watershed(sdf, markers=seed_labels, mask=mask.astype(bool))
    return instance_map.astype(np.int32)


def clean_small_instances(
    instance_map: np.ndarray, min_area: int = 10
) -> np.ndarray:
    """Remove instances smaller than a minimum area threshold.

    Instances with fewer than min_area pixels are set to background (0).
    Useful for removing small false positives from noisy SDF predictions.

    Args:
        instance_map: Integer array with shape (H, W). 0 = background,
                      positive integers = instance labels.
        min_area: Minimum number of pixels for an instance to be kept.

    Returns:
        Integer array with same shape, small instances zeroed out.
    """
    areas = np.bincount(instance_map.ravel())
    result = instance_map.copy()
    result[areas[instance_map] < min_area] = 0
    return result


def fill_holes_per_instance(instance_map: np.ndarray) -> np.ndarray:
    """Fill small holes within each instance using morphological hole filling.

    Holes within instances arise from thin boundaries in the SDF prediction.
    Each instance is processed independently to avoid merging adjacent instances.
    Only background pixels are filled: an instance that lies inside a hole of
    another one is kept.

    Args:
        instance_map: Integer array with shape (H, W). 0 = background.

    Returns:
        Integer array with same shape, holes within each instance filled.
    """
    result = instance_map.copy()
    # A hole never extends beyond the bounding box of its instance.
    for iid, box in enumerate(find_objects(instance_map), start=1):
        if box is None:
            continue
        filled = binary_fill_holes(instance_map[box] == iid)
        region = result[box]
        region[filled & (region == 0)] = iid
    return result


def postprocess_to_instances(
    predictions: Dict[str, torch.Tensor],
    config: dict,
) -> np.ndarray:
    """Convert network predictions dict to an integer instance segmentation map.

    Composes threshold_sdf, find_instance_seeds, apply_watershed,
    clean_small_instances, and fill_holes_per_instance in order.
    Does not duplicate any step logic.

    Args:
        predictions: Dict with key "sdf" - tensor of shape (1, 1, H, W)
                     or (H, W). Values in [-1, 1].
        config: Configuration dict. Reads from inference section:
                sdf_threshold, watershed_min_distance,
                watershed_threshold_abs, min_instance_area.

    Returns:
        Integer array with shape (H, W). Each nucleus is a unique label.
    """
    infer_cfg = config.get("inference", {})
    sdf_thresh = infer_cfg.get("sdf_threshold", 0.0)
    min_dist = infer_cfg.get("watershed_min_distance", 5)
    thresh_abs = infer_cfg.get("watershed_threshold_abs", 0.3)
    min_area = infer_cfg.get("min_instance_area", 10)

    sdf_tensor = predictions["sdf"]
    if isinstance(sdf_tensor, torch.Tensor):
        sdf_np = sdf_tensor.squeeze().cpu().numpy().astype(np.float32)
    else:
        sdf_np = np.squeeze(sdf_tensor).astype(np.float32)

    semantic_mask = threshold_sdf(sdf_np, threshold=sdf_thresh)
    seeds = find_instance_seeds(sdf_np, min_distance=min_dist, threshold_abs=thresh_abs)
    instance_map = apply_watershed(sdf_np, seeds, semantic_mask)
    instance_map = clean_small_instances(instance_map, min_area=min_area)
    instance_map = fill_holes_per_instance(instance_map)

    return instance_map


def semantic_to_instances(
    binary_mask: np.ndarray,
    config: dict,
) -> np.ndarray:
    """Convert binary semantic mask to instance map via distance-transform watershed.

    Used for baseline models (type="base") that output a semantic mask but no SDF.
    The distance transform of the binary mask serves as the elevation map for
    watershed, with local maxima of the DT as seeds.

    Args:
        binary_mask: 2D binary array with shape (H, W). 1 = nucleus, 0 = background.
        config: Configuration dict. Reads from inference section:
                watershed_min_distance, min_instance_area.

    Returns:
        Integer array with shape (H, W). Each nucleus is a unique label. Small
        instances are removed. Holes are filled before the watershed, because a
        hole would otherwise split its nucleus into several instances.
    """
    from scipy.ndimage import distance_transform_edt

    infer_cfg = config.get("inference", {})
    min_dist = infer_cfg.get("watershed_min_distance", 5)
    min_area = infer_cfg.get("min_instance_area", 10)

    binary = binary_mask.astype(bool)
    if not binary.any():
        return np.zeros_like(binary_mask, dtype=np.int32)

    binary = binary_fill_holes(binary)
    dt = distance_transform_edt(binary).astype(np.float64)
    # exclude_border=False: a nucleus cut by the image border has its peak at
    # the border and would otherwise get no seed and disappear.
    coordinates = _peak_local_max(dt, min_distance=min_dist, exclude_border=False)
    seeds = np.zeros(binary.shape, dtype=bool)
    if len(coordinates) > 0:
        seeds[coordinates[:, 0], coordinates[:, 1]] = True

    seed_labels, _ = label(seeds.astype(np.uint8))
    instance_map = _watershed(-dt, markers=seed_labels, mask=binary)
    instance_map = instance_map.astype(np.int32)

    instance_map = clean_small_instances(instance_map, min_area=min_area)
    return fill_holes_per_instance(instance_map)


def predictions_to_instances(
    predictions: dict,
    config: dict,
) -> np.ndarray:
    """Unified postprocessing that handles both SDF-based and semantic-only models.

    The branch is selected by inference.postprocess in config:
        "sdf":      always SDF-based watershed (postprocess_to_instances).
        "semantic": always distance-transform watershed on the semantic mask
                    (semantic_to_instances). Use for variants whose SDF head is
                    not trained (e.g. loss-ablation runs with sdf_weight=0),
                    where the SDF output is noise rather than zero.
        "auto"      (default): SDF-based if the SDF is non-trivial
                    (max abs > 1e-6), else semantic fallback. Safe for baseline
                    models whose SDF head emits exact zeros.

    Args:
        predictions: Dict with keys "sdf" and "semantic". Tensors of shape
                     (1, 1, H, W) or (1, H, W) or (H, W).
        config: Configuration dict with inference section.

    Returns:
        Integer array with shape (H, W). Each nucleus is a unique label.
    """
    mode = config.get("inference", {}).get("postprocess", "auto")

    sdf_t = predictions["sdf"]
    if isinstance(sdf_t, torch.Tensor):
        sdf_np = sdf_t.squeeze().cpu().numpy().astype(np.float32)
    else:
        sdf_np = np.squeeze(sdf_t).astype(np.float32)

    use_sdf = (
        mode == "sdf"
        or (mode == "auto" and np.abs(sdf_np).max() > 1e-6)
    )
    if use_sdf:
        return postprocess_to_instances(predictions, config)

    # Semantic-mask path (mode="semantic", or auto with zero SDF)
    sem_t = predictions["semantic"]
    if isinstance(sem_t, torch.Tensor):
        sem_np = sem_t.squeeze().cpu().numpy().astype(np.float32)
    else:
        sem_np = np.squeeze(sem_t).astype(np.float32)
    threshold = config.get("inference", {}).get("semantic_threshold", 0.5)
    binary = (sem_np > threshold).astype(np.uint8)
    return semantic_to_instances(binary, config)


def predict_and_postprocess(
    model: nn.Module,
    image: torch.Tensor,
    config: dict,
) -> np.ndarray:
    """End-to-end: raw image tensor to instance segmentation map.

    Internally calls predict_single then postprocess_to_instances.
    Does not duplicate either step's logic.

    Args:
        model: Trained UNetMultiHead.
        image: Input tensor with shape (C, H, W) or (1, C, H, W).
        config: Configuration dict with inference section.

    Returns:
        Integer array with shape (H, W). Each nucleus is a unique label.
    """
    from src.inference.predictor import predict_single

    infer_cfg = config.get("inference", {})
    device_str = infer_cfg.get("device", "cpu")
    device = torch.device(
        device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu"
    )
    predictions = predict_single(model, image, device)
    return postprocess_to_instances(predictions, config)
