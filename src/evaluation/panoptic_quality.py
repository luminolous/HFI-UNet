"""Panoptic Quality metric for instance segmentation evaluation.

PQ = SQ * RQ

where:
    SQ (Segmentation Quality) = mean IoU of matched pairs
    RQ (Recognition Quality) = |TP| / (|TP| + 0.5*|FP| + 0.5*|FN|)

Two instances are matched when IoU > iou_threshold (default 0.5).
"""

from typing import Dict

import numpy as np

__all__ = ["compute_pq_single"]


def compute_pq_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Panoptic Quality and its components for a single image.

    Uses bipartite matching: each GT instance is matched to the predicted
    instance with the highest IoU, provided that IoU exceeds iou_threshold.
    Each predicted instance may be matched to at most one GT instance.

    Args:
        pred_instance_map: Integer array (H, W). 0 = background.
        gt_instance_map: Integer array (H, W). 0 = background.
        iou_threshold: IoU threshold for considering a match a TP.
                       Default 0.5 follows standard PQ convention.

    Returns:
        Dict with float values for:
            "pq": Panoptic Quality (SQ * RQ).
            "sq": Segmentation Quality (mean IoU of matched pairs).
            "rq": Recognition Quality (F1 of detection).
            "tp": True positive count.
            "fp": False positive count.
            "fn": False negative count.
    """
    gt_ids = np.unique(gt_instance_map)
    gt_ids = gt_ids[gt_ids != 0]
    pred_ids = np.unique(pred_instance_map)
    pred_ids = pred_ids[pred_ids != 0]

    tp_iou_sum = 0.0
    tp = 0
    matched_pred = set()
    matched_gt = set()

    for gid in gt_ids:
        g_mask = gt_instance_map == gid
        best_iou = 0.0
        best_pid = -1

        for pid in pred_ids:
            if pid in matched_pred:
                continue
            p_mask = pred_instance_map == pid
            intersect = (g_mask & p_mask).sum()
            if intersect == 0:
                continue
            union = (g_mask | p_mask).sum()
            iou = intersect / union
            if iou > best_iou:
                best_iou = iou
                best_pid = pid

        if best_iou >= iou_threshold and best_pid != -1:
            tp += 1
            tp_iou_sum += best_iou
            matched_pred.add(best_pid)
            matched_gt.add(gid)

    fn = len(gt_ids) - len(matched_gt)
    fp = len(pred_ids) - len(matched_pred)

    sq = tp_iou_sum / tp if tp > 0 else 0.0
    rq_denom = tp + 0.5 * fp + 0.5 * fn
    rq = tp / rq_denom if rq_denom > 1e-8 else 0.0
    pq = sq * rq

    return {
        "pq": float(pq),
        "sq": float(sq),
        "rq": float(rq),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }
