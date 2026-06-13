"""Signed Distance Function generation from segmentation masks.

All functions operate on numpy arrays and have no deep-learning dependencies.
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

__all__ = [
    "mask_to_sdf",
    "instance_mask_to_sdf",
    "mask_to_boundary",
]


def mask_to_sdf(binary_mask: np.ndarray) -> np.ndarray:
    """Compute a normalized Signed Distance Function from a binary mask.

    The SDF is negative inside the foreground region, positive outside,
    and zero at the boundary. The final output is clipped and normalized
    to the range [-1, 1].

    Inside pixels: negative values proportional to distance from boundary.
    Outside pixels: positive values proportional to distance from boundary.

    Args:
        binary_mask: 2D boolean or integer array with shape (H, W).
                     Non-zero values are treated as foreground.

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

    max_abs = np.abs(sdf).max()
    if max_abs < 1e-8:
        return np.zeros_like(sdf, dtype=np.float32)
    sdf = sdf / max_abs
    return np.clip(sdf, -1.0, 1.0).astype(np.float32)


def instance_mask_to_sdf(instance_mask: np.ndarray) -> np.ndarray:
    """Compute a combined SDF from an instance segmentation map.

    For each pixel: negative if inside any nucleus, positive if background.
    Magnitude equals distance to the nearest nucleus boundary, so touching
    nuclei retain a zero-crossing at their shared boundary.

    Algorithm (minimum aggregation, not sum):
        combined = +inf
        for each instance i:
            sdf_i = dist_outside_i - dist_inside_i   (negative inside, positive outside)
            combined = min(combined, sdf_i)
        normalize combined to [-1, 1]

    This guarantees:
        - Interior pixels receive the negative SDF of their own instance.
        - Background pixels receive the distance to the nearest foreground.
        - Touching boundaries between instances have zero-crossing preserved.

    Args:
        instance_mask: 2D integer array with shape (H, W). Background is 0;
                       each nucleus has a unique positive integer label.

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
        max_v = outside.max()
        if max_v < 1e-8:
            return np.zeros(instance_mask.shape, dtype=np.float32)
        return np.clip(outside / max_v, -1.0, 1.0).astype(np.float32)

    # Initialize to +inf so every per-instance SDF (which is finite) overwrites it.
    # Background pixels end up with the minimum positive distance to any nucleus.
    # Foreground pixels end up with the negative SDF of their own instance.
    combined = np.full(instance_mask.shape, np.inf, dtype=np.float64)

    for iid in instance_ids:
        binary = (instance_mask == iid).astype(np.float32)
        dist_in = distance_transform_edt(binary)       # positive inside, 0 outside
        dist_out = distance_transform_edt(1.0 - binary)  # 0 inside, positive outside
        sdf_i = dist_out - dist_in                     # negative inside, positive outside
        combined = np.minimum(combined, sdf_i)

    max_abs = np.abs(combined).max()
    if max_abs < 1e-8:
        return np.zeros_like(combined, dtype=np.float32)
    combined = combined / max_abs
    return np.clip(combined, -1.0, 1.0).astype(np.float32)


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
