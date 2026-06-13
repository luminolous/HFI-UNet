"""Aggregated Jaccard Index for nucleus instance segmentation evaluation.

Reference: Kumar et al. (2017) "A Dataset and a Technique for Generalized
Nuclear Segmentation for Computational Pathology." IEEE TBME.

Formula:
    AJI = sum_i |G_i ∩ P_sigma(i)| / (sum_i |G_i ∪ P_sigma(i)| + sum_j |P_j|)

where sigma(i) = argmax_j IoU(G_i, P_j) for each GT instance G_i,
and the trailing sum covers predicted instances not matched to any GT.

Canonical matching (Kumar et al. 2017): each predicted instance is used at
most once. Once matched to a GT, it is removed from the available pool.
"""

import numpy as np

__all__ = ["compute_aji_single"]


def compute_aji_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
) -> float:
    """Compute Aggregated Jaccard Index between predicted and GT instance maps.

    Canonical matching: each GT instance is greedily matched to the unmatched
    predicted instance with the highest IoU. Once a predicted instance is
    matched it is removed from the pool and cannot be reused for other GT
    instances. Unmatched predicted instances contribute their full area to the
    denominator as false positives.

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

    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    intersect_sum = 0.0
    union_sum = 0.0
    matched_pred = set()
    available_pred = list(pred_ids)  # shrinks as predictions are matched

    for gid in gt_ids:
        g_mask = gt_instance_map == gid
        g_area = g_mask.sum()

        best_iou = 0.0
        best_pid = -1
        best_intersect = 0.0
        best_union = 0.0

        for pid in available_pred:
            p_mask = pred_instance_map == pid
            intersect = (g_mask & p_mask).sum()
            if intersect == 0:
                continue
            union = (g_mask | p_mask).sum()
            iou = intersect / union
            if iou > best_iou:
                best_iou = iou
                best_pid = pid
                best_intersect = intersect
                best_union = union

        if best_pid != -1:
            intersect_sum += best_intersect
            union_sum += best_union
            matched_pred.add(best_pid)
            available_pred.remove(best_pid)  # canonical: each prediction used at most once
        else:
            # No matching prediction: GT instance area counted as false negative
            union_sum += g_area

    # Unmatched predictions are false positives
    for pid in pred_ids:
        if pid not in matched_pred:
            union_sum += (pred_instance_map == pid).sum()

    if union_sum < 1e-8:
        return 0.0
    return float(intersect_sum / union_sum)
