"""Boundary F1 score with distance tolerance for boundary localization quality.

BF score measures how accurately predicted boundaries are positioned relative
to ground truth boundaries. A predicted boundary pixel is correct if it falls
within `tolerance` pixels of any GT boundary pixel, and vice versa.

Formula:
    BP = |{p in P_boundary | min_dist(p, G_boundary) <= d}| / |P_boundary|
    BR = |{g in G_boundary | min_dist(g, P_boundary) <= d}| / |G_boundary|
    BF = 2 * BP * BR / (BP + BR)
"""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

__all__ = ["compute_boundary_f1_single"]


def _extract_boundary(mask: np.ndarray, thickness: int = 1) -> np.ndarray:
    """Extract boundary pixels from a binary mask via morphological erosion.

    Args:
        mask: 2D binary array.
        thickness: Erosion iterations controlling boundary width.

    Returns:
        Boolean array with True at boundary pixels.
    """
    binary = (mask > 0).astype(bool)
    eroded = binary_erosion(binary, iterations=thickness)
    return binary & ~eroded


def compute_boundary_f1_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance: int = 2,
) -> float:
    """Compute the Boundary F1 score between two binary segmentation masks.

    Extracts boundaries from both masks, then measures what fraction of each
    boundary falls within `tolerance` pixels of the other boundary.

    Returns 1.0 when both masks (and thus boundaries) are identical.
    Returns 0.0 when predicted and GT boundaries have no overlap within tolerance.

    Edge cases:
        Both boundaries empty: returns 1.0.
        Only one boundary empty: returns 0.0.

    Args:
        pred_mask: Predicted binary mask (H, W). Non-zero = foreground.
        gt_mask: Ground truth binary mask (H, W). Non-zero = foreground.
        tolerance: Maximum pixel distance for a boundary pixel to count as
                   correctly localized.

    Returns:
        Boundary F1 score in [0, 1].
    """
    pred_boundary = _extract_boundary(pred_mask)
    gt_boundary = _extract_boundary(gt_mask)

    n_pred = pred_boundary.sum()
    n_gt = gt_boundary.sum()

    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    # Distance from each pixel to nearest GT boundary pixel
    gt_dist = distance_transform_edt(~gt_boundary)
    # Distance from each pixel to nearest pred boundary pixel
    pred_dist = distance_transform_edt(~pred_boundary)

    bp = float((gt_dist[pred_boundary] <= tolerance).sum()) / float(n_pred)
    br = float((pred_dist[gt_boundary] <= tolerance).sum()) / float(n_gt)

    if bp + br < 1e-8:
        return 0.0
    return float(2.0 * bp * br / (bp + br))
