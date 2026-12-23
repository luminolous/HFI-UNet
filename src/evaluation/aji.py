"""Aggregated Jaccard Index (AJI+) for nucleus instance segmentation.

    AJI+ = sum |G_i & P_m(i)| / (sum |G_i | P_m(i)| + unmatched GT area
                                 + unmatched prediction area)

where m is the one-to-one matching that maximizes the summed IoU, restricted to
pairs that overlap. This is the AJI+ of HoVer-Net (Graham et al. 2019).

It differs from the original AJI of Kumar et al. (2017), which can use one
prediction for several ground-truth nuclei. The first round used a greedy
one-to-one matching in label order, whose score depended on the numbering of
the labels.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluation.overlap import instance_overlap_table

__all__ = ["compute_aji_single"]


def compute_aji_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
) -> float:
    """Compute AJI+ between predicted and ground-truth instance maps.

    Args:
        pred_instance_map: Integer array (H, W). 0 = background; each nucleus
                           has a unique positive integer label.
        gt_instance_map: Integer array (H, W) with the same convention.

    Returns:
        Score in [0, 1]; 1.0 for a perfect prediction. 0.0 if either map has
        no instance.
    """
    table = instance_overlap_table(gt_instance_map, pred_instance_map)
    if len(table.gt_ids) == 0 or len(table.pred_ids) == 0:
        return 0.0

    gt_match, pred_match = linear_sum_assignment(table.iou(), maximize=True)
    overlapping = table.inter[gt_match, pred_match] > 0
    gt_match, pred_match = gt_match[overlapping], pred_match[overlapping]

    # The matched union counts matched areas once; all other areas count fully.
    intersection = table.inter[gt_match, pred_match].sum()
    denominator = table.gt_area.sum() + table.pred_area.sum() - intersection
    return float(intersection / denominator)
