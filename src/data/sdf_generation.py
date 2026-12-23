"""Signed Distance Function generation from segmentation masks.

All functions operate on numpy arrays and have no deep-learning dependencies.
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects

__all__ = [
    "mask_to_sdf",
    "instance_mask_to_sdf",
    "mask_to_boundary",
    "instance_mask_to_boundary",
]


def _normalize_sdf(sdf: np.ndarray, max_distance: float = None) -> np.ndarray:
    """Normalize a raw SDF (in pixels) to [-1, 1].

    Two modes:
      max_distance is None (per-image): divide by the per-image max absolute
          distance. Scale differs between patches (legacy behaviour).
      max_distance is a float (fixed-distance): divide by a fixed pixel
          distance, then clip. Scale is physically consistent across patches.
          A pixel that lies max_distance pixels from the nearest boundary
          maps to +-1. Interacts with inference.watershed_threshold_abs.

    Args:
        sdf: Raw SDF in pixels (negative inside, positive outside).
        max_distance: Fixed pixel distance mapping to +-1, or None for
                      per-image min-max scaling.

    Returns:
        Float32 array with values in [-1, 1].
    """
    if max_distance is not None:
        if max_distance < 1e-8:
            return np.zeros_like(sdf, dtype=np.float32)
        return np.clip(sdf / float(max_distance), -1.0, 1.0).astype(np.float32)

    max_abs = np.abs(sdf).max()
    if max_abs < 1e-8:
        return np.zeros_like(sdf, dtype=np.float32)
    return np.clip(sdf / max_abs, -1.0, 1.0).astype(np.float32)


def mask_to_sdf(binary_mask: np.ndarray, max_distance: float = None) -> np.ndarray:
    """Compute a normalized Signed Distance Function from a binary mask.

    The SDF is negative inside the foreground region, positive outside,
    and zero at the boundary. The final output is clipped and normalized
    to the range [-1, 1].

    Inside pixels: negative values proportional to distance from boundary.
    Outside pixels: positive values proportional to distance from boundary.

    Args:
        binary_mask: 2D boolean or integer array with shape (H, W).
                     Non-zero values are treated as foreground.
        max_distance: Fixed pixel distance mapping to +-1 (consistent scale
                      across patches). If None, uses per-image min-max scaling.

    Returns:
        Float32 array with shape (H, W) and values in [-1, 1].

    Raises:
        ValueError: If input is not 2D.
    """
    if binary_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D mask, got shape {binary_mask.shape}"
        )
    mask = (binary_mask > 0).astype(np.float32)

    dist_inside = distance_transform_edt(mask)
    dist_outside = distance_transform_edt(1.0 - mask)
    # negative inside nucleus, positive outside (SDF convention)
    sdf = dist_outside - dist_inside

    return _normalize_sdf(sdf, max_distance=max_distance)


def instance_mask_to_sdf(
    instance_mask: np.ndarray, max_distance: float = None
) -> np.ndarray:
    """Compute a combined SDF from an instance segmentation map.

    For each pixel: negative if inside any nucleus, positive if background.
    Magnitude equals distance to the nearest nucleus boundary, so touching
    nuclei retain a zero-crossing at their shared boundary.

    Definition (minimum aggregation, not sum):
        sdf_i = dist_outside_i - dist_inside_i   (negative inside, positive outside)
        combined = min over all instances i of sdf_i, normalized to [-1, 1]

    Computed without one full-image transform per instance: on background the
    minimum is the distance to the nearest foreground pixel, and inside a
    nucleus it is minus the inside distance of that nucleus. The latter only
    needs the bounding box plus one pixel, which always contains the nearest
    pixel outside the nucleus.

    This guarantees:
        - Interior pixels receive the negative SDF of their own instance.
        - Background pixels receive the distance to the nearest foreground.
        - Touching boundaries between instances have zero-crossing preserved.

    Args:
        instance_mask: 2D integer array with shape (H, W). Background is 0;
                       each nucleus has a unique positive integer label.
        max_distance: Fixed pixel distance mapping to +-1 (consistent scale
                      across patches). If None, uses per-image min-max scaling.

    Returns:
        Float32 array with shape (H, W) and values in [-1, 1].
        Negative inside any nucleus, positive outside all nuclei.

    Raises:
        ValueError: If input is not 2D.
    """
    if instance_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D instance mask, got shape {instance_mask.shape}"
        )

    instance_ids = np.unique(instance_mask)
    instance_ids = instance_ids[instance_ids != 0]

    if len(instance_ids) == 0:
        outside = distance_transform_edt(np.ones_like(instance_mask))
        return _normalize_sdf(outside.astype(np.float64), max_distance=max_distance)

    # Background: distance to the nearest nucleus. Foreground is filled below.
    combined = distance_transform_edt(instance_mask == 0)

    # Consecutive labels, so find_objects returns one bounding box per instance.
    consecutive = np.searchsorted(instance_ids, instance_mask) + 1
    consecutive[instance_mask == 0] = 0
    for index, box in enumerate(find_objects(consecutive), start=1):
        padded = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in box)
        inside = consecutive[padded] == index
        combined[padded][inside] = -distance_transform_edt(inside)[inside]

    return _normalize_sdf(combined, max_distance=max_distance)


def mask_to_boundary(
    binary_mask: np.ndarray, thickness: int = 1
) -> np.ndarray:
    """Extract a binary boundary map from a foreground mask.

    Computes the boundary using morphological erosion: a pixel is on the
    boundary if it is in the mask but not in the eroded mask.

    Args:
        binary_mask: 2D boolean or integer array with shape (H, W).
                     Non-zero values are treated as foreground.
        thickness: Number of erosion iterations, controlling boundary width.

    Returns:
        Float32 array with shape (H, W). Boundary pixels are 1.0, others 0.0.

    Raises:
        ValueError: If input is not 2D.
    """
    if binary_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D mask, got shape {binary_mask.shape}"
        )
    mask = (binary_mask > 0).astype(bool)
    eroded = binary_erosion(mask, iterations=thickness)
    boundary = mask & ~eroded
    return boundary.astype(np.float32)


def instance_mask_to_boundary(
    instance_mask: np.ndarray, thickness: int = 1
) -> np.ndarray:
    """Extract a boundary map that preserves seams between touching instances.

    Unlike mask_to_boundary (which collapses instances to a single semantic
    mask first), this erodes each instance independently and unions the
    results. The gap between two touching nuclei therefore appears as a
    boundary pixel for both, which is exactly the signal the boundary head
    and saddle-point channel are meant to learn.

    Args:
        instance_mask: 2D integer array with shape (H, W). Background is 0;
                       each nucleus has a unique positive integer label.
        thickness: Number of erosion iterations per instance, controlling
                   boundary width.

    Returns:
        Float32 array with shape (H, W). Boundary pixels are 1.0, others 0.0.

    Raises:
        ValueError: If input is not 2D.
    """
    if instance_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D instance mask, got shape {instance_mask.shape}"
        )

    instance_ids = np.unique(instance_mask)
    instance_ids = instance_ids[instance_ids != 0]

    boundary = np.zeros(instance_mask.shape, dtype=bool)
    for iid in instance_ids:
        inst = instance_mask == iid
        eroded = binary_erosion(inst, iterations=thickness)
        boundary |= inst & ~eroded

    return boundary.astype(np.float32)
