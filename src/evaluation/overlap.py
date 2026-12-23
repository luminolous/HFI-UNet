"""Shared overlap table between two instance maps."""

from typing import NamedTuple, Tuple

import numpy as np

__all__ = ["OverlapTable", "instance_overlap_table"]


class OverlapTable(NamedTuple):
    """Pixel overlaps between ground truth (rows) and predictions (columns)."""

    gt_ids: np.ndarray     # (G,) labels, ascending
    pred_ids: np.ndarray   # (P,) labels, ascending
    inter: np.ndarray      # (G, P) intersection areas
    gt_area: np.ndarray    # (G,)
    pred_area: np.ndarray  # (P,)

    def union(self) -> np.ndarray:
        """Return the (G, P) union areas."""
        return self.gt_area[:, None] + self.pred_area[None, :] - self.inter

    def iou(self) -> np.ndarray:
        """Return the (G, P) intersection over union."""
        return self.inter / self.union()


def _index_map(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ids, map), where the map holds 0 for background and 1..n for ids."""
    ids, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.reshape(labels.shape)
    if ids.size and ids[0] == 0:
        return ids[1:], inverse
    return ids, inverse + 1


def instance_overlap_table(gt: np.ndarray, pred: np.ndarray) -> OverlapTable:
    """Count shared pixels for every pair of instances with one histogram.

    Args:
        gt: Ground-truth instance map (H, W). 0 = background.
        pred: Predicted instance map (H, W). 0 = background.

    Raises:
        ValueError: If the shapes differ.
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape}, pred {pred.shape}")
    gt_ids, gt_index = _index_map(gt)
    pred_ids, pred_index = _index_map(pred)
    shape = (len(gt_ids) + 1, len(pred_ids) + 1)
    counts = np.bincount(
        (gt_index * shape[1] + pred_index).ravel(), minlength=shape[0] * shape[1]
    ).reshape(shape).astype(np.float64)
    return OverlapTable(
        gt_ids, pred_ids, counts[1:, 1:], counts[1:].sum(axis=1), counts[:, 1:].sum(axis=0)
    )
