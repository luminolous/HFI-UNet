"""Merge/split error and touching-nucleus separation metrics.

These finer-grained instance metrics test what the saddle-point channel is
specifically designed for: keeping ADJACENT (touching) nuclei separate. Global
AJI averages over all nuclei and dilutes this effect, so it is measured here
directly.

Definitions
-----------
merge error : one predicted instance that substantially contains >= 2 GT
              instances (under-segmentation; two nuclei fused into one).
split error : one GT instance substantially covered by >= 2 predicted instances
              (over-segmentation; one nucleus broken apart).
touching pair : two GT instances whose masks are adjacent (one lies within
              `dilation` pixels of the other).
touching-pair merge rate : fraction of touching GT pairs whose two members are
              assigned to the SAME predicted instance (the model failed to
              separate them). Lower is better; this is the direct saddle test.
"""

import numpy as np

from src.evaluation.overlap import instance_overlap_table

__all__ = [
    "instance_overlap_table",
    "find_touching_pairs",
    "compute_merge_split_errors",
    "compute_touching_merge_rate",
    "compute_touching_diagnostics",
]


def compute_merge_split_errors(
    pred: np.ndarray, gt: np.ndarray, overlap_thresh: float = 0.1
) -> dict:
    """Count merge (under-seg) and split (over-seg) errors.

    A GT instance is "substantially inside" a predicted instance when at least
    `overlap_thresh` of the GT's pixels fall in that prediction.

    Args:
        pred: Predicted instance map (H, W). 0 = background.
        gt: Ground-truth instance map (H, W). 0 = background.
        overlap_thresh: Minimum fraction of a GT instance inside a prediction
                        for that prediction to "claim" the GT.

    Returns:
        Dict: merge_errors, split_errors, n_gt, n_pred, merge_rate (per pred),
        split_rate (per GT).
    """
    gt_ids, pred_ids, inter, gt_area, _ = instance_overlap_table(gt, pred)
    n_gt, n_pred = len(gt_ids), len(pred_ids)
    if n_gt == 0 or n_pred == 0:
        return {
            "merge_errors": 0, "split_errors": 0, "n_gt": int(n_gt),
            "n_pred": int(n_pred), "merge_rate": 0.0, "split_rate": 0.0,
        }

    frac_in_pred = inter / gt_area[:, None]      # fraction of GT i inside pred j
    claims = frac_in_pred >= overlap_thresh
    split_errors = int((claims.sum(axis=1) >= 2).sum())   # GT covered by >=2 preds
    merge_errors = int((claims.sum(axis=0) >= 2).sum())   # pred holding >=2 GTs
    return {
        "merge_errors": merge_errors,
        "split_errors": split_errors,
        "n_gt": int(n_gt),
        "n_pred": int(n_pred),
        "merge_rate": merge_errors / max(1, n_pred),
        "split_rate": split_errors / max(1, n_gt),
    }


def find_touching_pairs(instance_map: np.ndarray, distance: int = 2) -> np.ndarray:
    """List pairs of instances that lie within a few pixels of each other.

    Compares the map with itself shifted by every offset up to `distance` in
    both directions, so the cost does not depend on the number of instances.

    Args:
        instance_map: Integer array (H, W). 0 = background.
        distance: Largest offset per axis (Chebyshev distance), in pixels.

    Returns:
        (K, 2) array of label pairs, each pair once with the smaller label first.
    """
    height, width = instance_map.shape
    found = [np.empty((0, 2), dtype=instance_map.dtype)]
    # Half of the offsets is enough: (dy, dx) and (-dy, -dx) give the same pairs.
    for dy in range(distance + 1):
        for dx in range(-distance if dy > 0 else 1, distance + 1):
            here = instance_map[: height - dy, max(0, -dx) : width - max(0, dx)]
            there = instance_map[dy:, max(0, dx) : width + min(0, dx)]
            touching = (here != there) & (here > 0) & (there > 0)
            found.append(np.stack([here[touching], there[touching]], axis=1))
    return np.unique(np.sort(np.concatenate(found), axis=1), axis=0)


def compute_touching_merge_rate(
    pred: np.ndarray,
    gt: np.ndarray,
    dilation: int = 2,
    match_thresh: float = 0.3,
) -> dict:
    """Fraction of touching GT pairs that the prediction fused into one instance.

    For each GT instance, its dominant prediction is the predicted label with
    the largest overlap (or 0 if even that covers < match_thresh of the GT). Two
    touching GT instances are "merged" when they share the same (non-zero)
    dominant prediction. This is the direct test of touching-nucleus separation.

    Args:
        pred: Predicted instance map (H, W).
        gt: Ground-truth instance map (H, W).
        dilation: Pixel radius used to decide GT adjacency (touching).
        match_thresh: Minimum GT coverage for a dominant prediction to count.

    Returns:
        Dict: touching_pairs, touching_merged, touching_merge_rate. To combine
        images, sum the two counts and divide; do not average the rate.
    """
    table = instance_overlap_table(gt, pred)

    # Column of the dominant prediction per GT instance, -1 if there is none.
    dominant = np.full(len(table.gt_ids), -1)
    if len(table.gt_ids) > 0 and len(table.pred_ids) > 0:
        best = table.inter.argmax(axis=1)
        covered = table.inter.max(axis=1) / table.gt_area >= match_thresh
        dominant[covered] = best[covered]

    rows = np.searchsorted(table.gt_ids, find_touching_pairs(gt, dilation))
    first, second = dominant[rows[:, 0]], dominant[rows[:, 1]]
    pairs = len(rows)
    merged = int(((first >= 0) & (first == second)).sum())

    return {
        "touching_pairs": int(pairs),
        "touching_merged": int(merged),
        "touching_merge_rate": merged / max(1, pairs),
    }


def compute_touching_diagnostics(
    pred: np.ndarray,
    gt: np.ndarray,
    overlap_thresh: float = 0.1,
    dilation: int = 2,
    match_thresh: float = 0.3,
) -> dict:
    """Convenience wrapper: merge/split errors + touching-pair merge rate."""
    out = compute_merge_split_errors(pred, gt, overlap_thresh=overlap_thresh)
    out.update(
        compute_touching_merge_rate(pred, gt, dilation=dilation, match_thresh=match_thresh)
    )
    return out
