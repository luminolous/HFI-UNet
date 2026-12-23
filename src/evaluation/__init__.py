"""Evaluation module: AJI, PQ, Dice, Boundary F1 metrics.

All single-image functions are composable and independently callable.
Batch wrappers aggregate results across a list of images.
"""

from typing import Dict, List, Optional

import numpy as np

from src.evaluation.aji import compute_aji_single
from src.evaluation.boundary_f1 import compute_boundary_f1_single
from src.evaluation.dice_jaccard import compute_dice_single, compute_jaccard_single
from src.evaluation.merge_split import (
    compute_merge_split_errors,
    compute_touching_diagnostics,
    compute_touching_merge_rate,
)
from src.evaluation.overlap import instance_overlap_table
from src.evaluation.panoptic_quality import compute_pq_single

__all__ = [
    # per-image metrics
    "compute_aji_single",
    "compute_pq_single",
    "compute_dice_single",
    "compute_jaccard_single",
    "compute_boundary_f1_single",
    "instance_overlap_table",
    # touching-nucleus diagnostics
    "compute_merge_split_errors",
    "compute_touching_merge_rate",
    "compute_touching_diagnostics",
    # aggregated utilities
    "compute_all_metrics_single",
    "compute_metrics_batch",
]


def compute_all_metrics_single(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
    pred_semantic: Optional[np.ndarray] = None,
    gt_semantic: Optional[np.ndarray] = None,
    tolerance: int = 2,
    iou_threshold: float = 0.5,
    touching_distance: int = 2,
    touching_match_fraction: float = 0.3,
) -> Dict[str, float]:
    """Compute all evaluation metrics for a single image.

    Computes instance-level metrics (AJI, PQ) from instance maps, and
    pixel-level metrics (Dice, Jaccard, BF) from semantic masks. If semantic
    masks are not provided, they are derived from the instance maps.

    Args:
        pred_instance_map: Integer array (H, W). 0 = background.
        gt_instance_map: Integer array (H, W). 0 = background.
        pred_semantic: Optional binary mask (H, W). Derived from instance map
                       if not provided.
        gt_semantic: Optional binary mask (H, W). Derived from instance map
                     if not provided.
        tolerance: Pixel tolerance for boundary F1 score.
        iou_threshold: IoU threshold for PQ matching.
        touching_distance: Largest distance between touching GT nuclei.
        touching_match_fraction: Share of a GT nucleus that its dominant
                                 prediction must cover.

    Returns:
        Dict with keys: "aji", "pq", "sq", "rq", "dice", "jaccard",
        "boundary_f1", "touching_pairs", "touching_merged",
        "touching_merge_rate".
    """
    if pred_semantic is None:
        pred_semantic = (pred_instance_map > 0).astype(np.uint8)
    if gt_semantic is None:
        gt_semantic = (gt_instance_map > 0).astype(np.uint8)

    aji = compute_aji_single(pred_instance_map, gt_instance_map)
    pq_result = compute_pq_single(pred_instance_map, gt_instance_map, iou_threshold)
    dice = compute_dice_single(pred_semantic, gt_semantic)
    jaccard = compute_jaccard_single(pred_semantic, gt_semantic)
    bf = compute_boundary_f1_single(pred_semantic, gt_semantic, tolerance)
    touching = compute_touching_merge_rate(
        pred_instance_map, gt_instance_map,
        dilation=touching_distance, match_thresh=touching_match_fraction,
    )

    return {
        "aji": aji,
        "pq": pq_result["pq"],
        "sq": pq_result["sq"],
        "rq": pq_result["rq"],
        "dice": dice,
        "jaccard": jaccard,
        "boundary_f1": bf,
        **touching,
    }


def compute_metrics_batch(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
    metric_names: Optional[List[str]] = None,
    tolerance: int = 2,
    iou_threshold: float = 0.5,
) -> Dict[str, List[float]]:
    """Compute metrics over a list of predicted and GT instance maps.

    Returns per-image scores and their means.

    Args:
        predictions: List of predicted instance maps (H, W) each.
        ground_truths: List of GT instance maps (H, W) each.
        metric_names: Optional subset of metric names to compute. If None,
                      computes all metrics.
        tolerance: Pixel tolerance for boundary F1.
        iou_threshold: IoU threshold for PQ matching.

    Returns:
        Dict with each metric name mapping to a list of per-image scores,
        plus a "mean_{metric}" key for the average of each metric.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"predictions ({len(predictions)}) and ground_truths "
            f"({len(ground_truths)}) must have the same length."
        )

    all_keys = ["aji", "pq", "sq", "rq", "dice", "jaccard", "boundary_f1"]
    active = set(metric_names) if metric_names is not None else set(all_keys)

    results: Dict[str, List[float]] = {k: [] for k in all_keys if k in active}

    for pred, gt in zip(predictions, ground_truths):
        scores = compute_all_metrics_single(
            pred, gt, tolerance=tolerance, iou_threshold=iou_threshold
        )
        for k in results:
            results[k].append(scores[k])

    means = {f"mean_{k}": float(np.mean(v)) for k, v in results.items() if v}
    return {**results, **means}
