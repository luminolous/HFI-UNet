"""Panoptic Quality metric for instance segmentation evaluation.

PQ = SQ * RQ

where:
    SQ (Segmentation Quality) = mean IoU of matched pairs
    RQ (Recognition Quality) = |TP| / (|TP| + 0.5*|FP| + 0.5*|FN|)

Two instances are matched when IoU > iou_threshold (default 0.5). With a
threshold of at least 0.5 an instance can have only one such partner, so no
matching algorithm is needed.
"""

from typing import Dict

import numpy as np

from src.evaluation.overlap import instance_overlap_table

__all__ = ["compute_pq_single"]


def compute_pq_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Panoptic Quality and its components for a single image.

    Args:
        pred_instance_map: Integer array (H, W). 0 = background.
        gt_instance_map: Integer array (H, W). 0 = background.
        iou_threshold: IoU threshold for considering a match a TP.
                       The IoU must be strictly greater. At least 0.5.

    Returns:
        Dict with float values for:
            "pq": Panoptic Quality (SQ * RQ).
            "sq": Segmentation Quality (mean IoU of matched pairs).
            "rq": Recognition Quality (F1 of detection).
            "tp": True positive count.
            "fp": False positive count.
            "fn": False negative count.

    Raises:
        ValueError: If iou_threshold is below 0.5.
    """
    if iou_threshold < 0.5:
        raise ValueError(f"iou_threshold must be at least 0.5, got {iou_threshold}")

    table = instance_overlap_table(gt_instance_map, pred_instance_map)
    iou = table.iou()
    matched_iou = iou[iou > iou_threshold]
    tp = len(matched_iou)
    tp_iou_sum = matched_iou.sum()
    fn = len(table.gt_ids) - tp
    fp = len(table.pred_ids) - tp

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
