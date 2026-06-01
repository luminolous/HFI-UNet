"""Pixel-level Dice coefficient and Jaccard index for semantic segmentation."""

import numpy as np

__all__ = ["compute_dice_single", "compute_jaccard_single"]


def compute_dice_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> float:
    """Compute the Dice coefficient (F1 score) between two binary masks.

    Dice = 2 * |P ∩ G| / (|P| + |G|)

    Args:
        pred_mask: Predicted binary mask (H, W). Non-zero = foreground.
        gt_mask: Ground truth binary mask (H, W). Non-zero = foreground.

    Returns:
        Dice coefficient in [0, 1]. Returns 1.0 when both masks are empty.
    """
    pred = (pred_mask > 0).astype(np.float32)
    gt = (gt_mask > 0).astype(np.float32)

    denom = pred.sum() + gt.sum()
    if denom < 1e-8:
        return 1.0
    intersection = (pred * gt).sum()
    return float(2.0 * intersection / denom)


def compute_jaccard_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> float:
    """Compute the Jaccard index (IoU) between two binary masks.

    Jaccard = |P ∩ G| / |P ∪ G|

    Args:
        pred_mask: Predicted binary mask (H, W). Non-zero = foreground.
        gt_mask: Ground truth binary mask (H, W). Non-zero = foreground.

    Returns:
        Jaccard index in [0, 1]. Returns 1.0 when both masks are empty.
    """
    pred = (pred_mask > 0).astype(bool)
    gt = (gt_mask > 0).astype(bool)

    union = (pred | gt).sum()
    if union < 1:
        return 1.0
    intersection = (pred & gt).sum()
    return float(intersection / union)
