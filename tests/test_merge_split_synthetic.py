"""Synthetic tests for merge/split + touching-nucleus diagnostics."""

import numpy as np


def _two_touching_gt(size: int = 10) -> np.ndarray:
    """Two adjacent GT instances sharing the central column boundary."""
    gt = np.zeros((size, size), dtype=np.int64)
    gt[:, : size // 2] = 1
    gt[:, size // 2 :] = 2
    return gt


def test_merge_detected_when_pred_fuses_two():
    from src.evaluation.merge_split import compute_merge_split_errors, compute_touching_merge_rate

    gt = _two_touching_gt()
    pred = (gt > 0).astype(np.int64)  # single instance over both GTs

    ms = compute_merge_split_errors(pred, gt)
    assert ms["merge_errors"] == 1, ms
    assert ms["split_errors"] == 0, ms

    tm = compute_touching_merge_rate(pred, gt)
    assert tm["touching_pairs"] == 1, tm
    assert tm["touching_merged"] == 1, tm
    assert tm["touching_merge_rate"] == 1.0, tm


def test_no_merge_when_pred_separates():
    from src.evaluation.merge_split import compute_merge_split_errors, compute_touching_merge_rate

    gt = _two_touching_gt()
    pred = gt.copy()  # perfect separation

    ms = compute_merge_split_errors(pred, gt)
    assert ms["merge_errors"] == 0, ms
    assert ms["split_errors"] == 0, ms

    tm = compute_touching_merge_rate(pred, gt)
    assert tm["touching_pairs"] == 1, tm
    assert tm["touching_merged"] == 0, tm
    assert tm["touching_merge_rate"] == 0.0, tm


def test_split_detected_when_pred_breaks_one_gt():
    from src.evaluation.merge_split import compute_merge_split_errors

    gt = np.zeros((10, 10), dtype=np.int64)
    gt[2:8, 2:8] = 1  # single GT block
    pred = np.zeros((10, 10), dtype=np.int64)
    pred[2:5, 2:8] = 1  # top half
    pred[5:8, 2:8] = 2  # bottom half

    ms = compute_merge_split_errors(pred, gt)
    assert ms["split_errors"] == 1, ms
    assert ms["merge_errors"] == 0, ms


def test_empty_inputs_are_safe():
    from src.evaluation.merge_split import compute_touching_diagnostics

    gt = np.zeros((8, 8), dtype=np.int64)
    pred = np.zeros((8, 8), dtype=np.int64)
    d = compute_touching_diagnostics(pred, gt)
    assert d["merge_errors"] == 0
    assert d["touching_pairs"] == 0
    assert d["touching_merge_rate"] == 0.0


def test_overlap_table_shapes():
    from src.evaluation.merge_split import instance_overlap_table

    gt = _two_touching_gt()
    pred = (gt > 0).astype(np.int64)
    gt_ids, pred_ids, inter, gt_area, pred_area = instance_overlap_table(gt, pred)
    assert len(gt_ids) == 2 and len(pred_ids) == 1
    assert inter.shape == (2, 1)
    # each GT fully inside the single prediction
    assert inter[0, 0] == gt_area[0]
    assert inter[1, 0] == gt_area[1]
