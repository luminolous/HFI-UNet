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
from scipy.ndimage import binary_dilation

__all__ = [
    "instance_overlap_table",
    "compute_merge_split_errors",
    "compute_touching_merge_rate",
    "compute_touching_diagnostics",
]


def _fg_ids(m: np.ndarray) -> np.ndarray:
    ids = np.unique(m)
    return ids[ids != 0]


def instance_overlap_table(gt: np.ndarray, pred: np.ndarray):
    """Return (gt_ids, pred_ids, inter, gt_area, pred_area).

    inter[i, j] = number of pixels where gt == gt_ids[i] and pred == pred_ids[j].
    Vectorized via bincount over foreground-overlap pixels (same technique as
    aji.py), so no per-pair full-image boolean operations.
    """
    gt_ids = _fg_ids(gt)
    pred_ids = _fg_ids(pred)
    n_gt, n_pred = len(gt_ids), len(pred_ids)
    if n_gt == 0 or n_pred == 0:
        return gt_ids, pred_ids, np.zeros((n_gt, n_pred)), np.zeros(n_gt), np.zeros(n_pred)

    gt_remap = np.zeros(int(gt.max()) + 1, dtype=np.int64)
    gt_remap[gt_ids] = np.arange(1, n_gt + 1)
    pred_remap = np.zeros(int(pred.max()) + 1, dtype=np.int64)
    pred_remap[pred_ids] = np.arange(1, n_pred + 1)

    gi = gt_remap[gt]
    pi = pred_remap[pred]
    gt_area = np.bincount(gi.ravel(), minlength=n_gt + 1)[1:].astype(np.float64)
    pred_area = np.bincount(pi.ravel(), minlength=n_pred + 1)[1:].astype(np.float64)

    mask = (gi > 0) & (pi > 0)
    codes = (gi[mask] - 1) * n_pred + (pi[mask] - 1)
    inter = np.bincount(codes, minlength=n_gt * n_pred).reshape(n_gt, n_pred).astype(np.float64)
    return gt_ids, pred_ids, inter, gt_area, pred_area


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
        Dict: touching_pairs, touching_merged, touching_merge_rate.
    """
    gt_ids = _fg_ids(gt)
    n_gt = len(gt_ids)
    if n_gt < 2:
        return {"touching_pairs": 0, "touching_merged": 0, "touching_merge_rate": 0.0}

    _, pred_ids, inter, gt_area, _ = instance_overlap_table(gt, pred)

    dom = {}  # gt id -> dominant pred id (0 = unmatched)
    for i, gid in enumerate(gt_ids):
        if len(pred_ids) == 0:
            dom[gid] = 0
            continue
        j = int(np.argmax(inter[i]))
        dom[gid] = int(pred_ids[j]) if inter[i, j] / gt_area[i] >= match_thresh else 0

    masks = {gid: (gt == gid) for gid in gt_ids}
    struct = np.ones((3, 3), dtype=bool)
    dil = {
        gid: binary_dilation(masks[gid], structure=struct, iterations=dilation)
        for gid in gt_ids
    }

    pairs = 0
    merged = 0
    for a in range(n_gt):
        for b in range(a + 1, n_gt):
            ga, gb = gt_ids[a], gt_ids[b]
            if (dil[ga] & masks[gb]).any():       # adjacent => touching pair
                pairs += 1
                if dom[ga] != 0 and dom[ga] == dom[gb]:
                    merged += 1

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
