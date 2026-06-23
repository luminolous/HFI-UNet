"""Aggregated Jaccard Index for nucleus instance segmentation evaluation.

Reference: Kumar et al. (2017) "A Dataset and a Technique for Generalized
Nuclear Segmentation for Computational Pathology." IEEE TBME.

Formula:
    AJI = sum_i |G_i ∩ P_sigma(i)| / (sum_i |G_i ∪ P_sigma(i)| + sum_j |P_j|)

This implementation uses the "AJI+" variant (greedy, unique-prediction):
each GT instance is matched, in ascending-id order, to the available
predicted instance with the highest IoU, and a predicted instance can be
matched to at most one GT (it is then removed from the pool). This is the
matching used by HoVer-Net and most modern baselines, NOT the strictly
canonical Kumar 2017 rule (which may reuse a prediction across GTs). Report
this variant explicitly when comparing against other methods.

The computation is vectorized via a per-instance intersection table
(no per-pair full-image boolean ops), but the matching semantics and the
resulting score are identical to the straightforward greedy loop.
"""

import numpy as np

__all__ = ["compute_aji_single"]


def compute_aji_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
) -> float:
    """Compute Aggregated Jaccard Index between predicted and GT instance maps.

    Greedy "AJI+" matching: each GT instance (ascending id order) is matched to
    the unmatched predicted instance with the highest IoU. Ties go to the
    lowest predicted id. A matched prediction is removed from the pool.
    Unmatched predictions contribute their full area to the denominator as
    false positives; unmatched GTs contribute their full area as false
    negatives.

    Handles edge cases: empty predictions return 0.0; empty GT returns 0.0.

    Args:
        pred_instance_map: Integer array (H, W). 0 = background; each nucleus
                           has a unique positive integer label.
        gt_instance_map: Integer array (H, W) with the same convention.

    Returns:
        AJI score in [0, 1]. Higher is better. 1.0 for perfect prediction.
    """
    gt_ids = np.unique(gt_instance_map)
    gt_ids = gt_ids[gt_ids != 0]
    pred_ids = np.unique(pred_instance_map)
    pred_ids = pred_ids[pred_ids != 0]

    n_gt = len(gt_ids)
    n_pred = len(pred_ids)
    if n_gt == 0 or n_pred == 0:
        return 0.0

    # Relabel to contiguous 1..n indices (0 = background), preserving the
    # ascending id order so greedy tie-breaking matches the naive loop.
    gt_remap = np.zeros(int(gt_instance_map.max()) + 1, dtype=np.int64)
    gt_remap[gt_ids] = np.arange(1, n_gt + 1)
    pred_remap = np.zeros(int(pred_instance_map.max()) + 1, dtype=np.int64)
    pred_remap[pred_ids] = np.arange(1, n_pred + 1)

    gt_idx = gt_remap[gt_instance_map]      # (H, W) in 0..n_gt
    pred_idx = pred_remap[pred_instance_map]  # (H, W) in 0..n_pred

    gt_area = np.bincount(gt_idx.ravel(), minlength=n_gt + 1)[1:]      # (n_gt,)
    pred_area = np.bincount(pred_idx.ravel(), minlength=n_pred + 1)[1:]  # (n_pred,)

    # Intersection table over foreground-overlap pixels only.
    overlap = (gt_idx > 0) & (pred_idx > 0)
    pair_codes = (gt_idx[overlap] - 1) * n_pred + (pred_idx[overlap] - 1)
    inter_flat = np.bincount(pair_codes, minlength=n_gt * n_pred)
    inter = inter_flat.reshape(n_gt, n_pred).astype(np.float64)

    # Union table; IoU 0 where there is no intersection.
    union = gt_area[:, None] + pred_area[None, :] - inter
    iou = np.where(inter > 0, inter / union, 0.0)

    intersect_sum = 0.0
    union_sum = 0.0
    matched_pred = np.zeros(n_pred, dtype=bool)

    for g in range(n_gt):
        row_iou = iou[g].copy()
        row_iou[matched_pred] = 0.0          # only unmatched predictions
        best_p = int(np.argmax(row_iou))
        if row_iou[best_p] > 0.0:
            intersect_sum += inter[g, best_p]
            union_sum += union[g, best_p]
            matched_pred[best_p] = True
        else:
            # No overlapping prediction: GT counted as a false negative.
            union_sum += gt_area[g]

    # Unmatched predictions are false positives.
    union_sum += pred_area[~matched_pred].sum()

    if union_sum < 1e-8:
        return 0.0
    return float(intersect_sum / union_sum)
