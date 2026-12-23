"""Category B smoke tests for the evaluation module using synthetic masks."""

import numpy as np
import pytest


def make_circle_instance_map(size: int = 64, radius: int = 12) -> np.ndarray:
    """Create an instance map with one circular nucleus."""
    y, x = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    mask = np.zeros((size, size), dtype=np.int32)
    mask[((x - cx) ** 2 + (y - cy) ** 2) <= radius ** 2] = 1
    return mask


def make_two_circle_instance_map(size: int = 64, radius: int = 10) -> np.ndarray:
    """Create an instance map with two non-overlapping nuclei."""
    y, x = np.ogrid[:size, :size]
    mask = np.zeros((size, size), dtype=np.int32)
    cx1, cy1 = size // 3, size // 2
    cx2, cy2 = 2 * size // 3, size // 2
    mask[((x - cx1) ** 2 + (y - cy1) ** 2) <= radius ** 2] = 1
    mask[((x - cx2) ** 2 + (y - cy2) ** 2) <= radius ** 2] = 2
    return mask


# ---- aji.py tests ----

def test_aji_perfect():
    """AJI is 1.0 when prediction equals ground truth exactly."""
    from src.evaluation.aji import compute_aji_single

    gt = make_two_circle_instance_map()
    score = compute_aji_single(gt, gt)
    assert abs(score - 1.0) < 1e-6, f"Expected 1.0, got {score}"


def test_aji_no_overlap():
    """AJI is 0 when prediction and ground truth do not overlap."""
    from src.evaluation.aji import compute_aji_single

    gt = np.zeros((64, 64), dtype=np.int32)
    gt[5:15, 5:15] = 1
    pred = np.zeros((64, 64), dtype=np.int32)
    pred[50:60, 50:60] = 1
    score = compute_aji_single(pred, gt)
    assert score == 0.0, f"Expected 0.0 for non-overlapping, got {score}"


def test_aji_empty_prediction():
    """AJI is 0 when prediction is empty."""
    from src.evaluation.aji import compute_aji_single

    gt = make_circle_instance_map()
    pred = np.zeros_like(gt)
    score = compute_aji_single(pred, gt)
    assert score == 0.0


def test_aji_empty_gt():
    """AJI is 0 when ground truth is empty."""
    from src.evaluation.aji import compute_aji_single

    pred = make_circle_instance_map()
    gt = np.zeros_like(pred)
    score = compute_aji_single(pred, gt)
    assert score == 0.0


def test_aji_range():
    """AJI is in [0, 1] for arbitrary non-empty inputs."""
    from src.evaluation.aji import compute_aji_single

    rng = np.random.default_rng(42)
    gt = (rng.integers(0, 4, (64, 64))).astype(np.int32)
    pred = (rng.integers(0, 4, (64, 64))).astype(np.int32)
    score = compute_aji_single(pred, gt)
    assert 0.0 <= score <= 1.0 + 1e-6


def test_aji_known_value():
    """Lock the AJI+ (greedy unique-prediction) value on a hand-built case.

    GT: one 10x10 instance (100 px). Pred: same region but 10x8 (80 px),
    fully inside GT. intersection = 80, union = 100. No false positives.
    AJI = 80 / 100 = 0.8.
    """
    from src.evaluation.aji import compute_aji_single

    gt = np.zeros((20, 20), dtype=np.int32)
    gt[5:15, 5:15] = 1
    pred = np.zeros((20, 20), dtype=np.int32)
    pred[5:15, 5:13] = 1
    score = compute_aji_single(pred, gt)
    assert abs(score - 0.8) < 1e-6, f"Expected 0.8, got {score}"


def test_aji_unique_prediction_matching():
    """One prediction overlapping two GTs is matched to only one (AJI+ rule).

    Pred 1 covers both GT 1 and GT 2. Greedy unique matching assigns it to
    the GT with higher IoU; the other GT becomes a false negative and the
    prediction is not reused.
    """
    from src.evaluation.aji import compute_aji_single

    gt = np.zeros((20, 30), dtype=np.int32)
    gt[5:15, 2:10] = 1    # 80 px
    gt[5:15, 12:16] = 2   # 40 px
    pred = np.zeros((20, 30), dtype=np.int32)
    pred[5:15, 2:16] = 1  # 140 px, covers both GTs

    # GT1: inter=80, union=140+80-80=140, iou=0.571 (best -> matched)
    # GT2: prediction already used -> unmatched -> FN, adds its 40 px
    # AJI = 80 / (140 + 40) = 80/180
    score = compute_aji_single(pred, gt)
    assert abs(score - (80.0 / 180.0)) < 1e-6, f"got {score}"


# ---- panoptic_quality.py tests ----

def test_pq_perfect():
    """PQ, SQ, RQ are 1.0 for identical predictions."""
    from src.evaluation.panoptic_quality import compute_pq_single

    gt = make_two_circle_instance_map()
    result = compute_pq_single(gt, gt)
    assert abs(result["pq"] - 1.0) < 1e-6, f"Expected PQ=1.0, got {result['pq']}"
    assert abs(result["sq"] - 1.0) < 1e-6, f"Expected SQ=1.0, got {result['sq']}"
    assert abs(result["rq"] - 1.0) < 1e-6, f"Expected RQ=1.0, got {result['rq']}"


def test_pq_empty_prediction():
    """PQ is 0 for empty prediction (all FN)."""
    from src.evaluation.panoptic_quality import compute_pq_single

    gt = make_circle_instance_map()
    pred = np.zeros_like(gt)
    result = compute_pq_single(pred, gt)
    assert result["pq"] == 0.0
    assert result["fn"] == 1.0


def test_pq_keys():
    """compute_pq_single returns all required keys."""
    from src.evaluation.panoptic_quality import compute_pq_single

    gt = make_circle_instance_map()
    result = compute_pq_single(gt, gt)
    for key in ["pq", "sq", "rq", "tp", "fp", "fn"]:
        assert key in result, f"Missing key: {key}"


def test_pq_range():
    """PQ is in [0, 1]."""
    from src.evaluation.panoptic_quality import compute_pq_single

    gt = make_two_circle_instance_map()
    # Slightly shifted prediction
    pred = np.roll(gt, shift=3, axis=0)
    result = compute_pq_single(pred, gt)
    assert 0.0 <= result["pq"] <= 1.0 + 1e-6


# ---- dice_jaccard.py tests ----

def test_dice_perfect():
    """Dice is 1.0 for identical masks."""
    from src.evaluation.dice_jaccard import compute_dice_single

    mask = (make_circle_instance_map() > 0).astype(np.uint8)
    score = compute_dice_single(mask, mask)
    assert abs(score - 1.0) < 1e-6


def test_dice_inverted():
    """Dice is 0.0 for complementary masks (no overlap, full coverage)."""
    from src.evaluation.dice_jaccard import compute_dice_single

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = 1
    inv = 1 - mask
    score = compute_dice_single(mask, inv)
    assert score == 0.0


def test_dice_both_empty():
    """Dice returns 1.0 when both masks are empty."""
    from src.evaluation.dice_jaccard import compute_dice_single

    score = compute_dice_single(np.zeros((32, 32)), np.zeros((32, 32)))
    assert score == 1.0


def test_jaccard_perfect():
    """Jaccard is 1.0 for identical masks."""
    from src.evaluation.dice_jaccard import compute_jaccard_single

    mask = (make_circle_instance_map() > 0).astype(np.uint8)
    score = compute_jaccard_single(mask, mask)
    assert abs(score - 1.0) < 1e-6


def test_jaccard_no_overlap():
    """Jaccard is 0.0 for non-overlapping masks."""
    from src.evaluation.dice_jaccard import compute_jaccard_single

    pred = np.zeros((64, 64), dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    pred[5:15, 5:15] = 1
    gt[50:60, 50:60] = 1
    score = compute_jaccard_single(pred, gt)
    assert score == 0.0


# ---- boundary_f1.py tests ----

def test_boundary_f1_perfect():
    """Boundary F1 is 1.0 for identical masks."""
    from src.evaluation.boundary_f1 import compute_boundary_f1_single

    mask = (make_circle_instance_map() > 0).astype(np.uint8)
    score = compute_boundary_f1_single(mask, mask, tolerance=2)
    assert abs(score - 1.0) < 1e-6


def test_boundary_f1_no_overlap():
    """Boundary F1 is 0.0 for masks with far-apart boundaries."""
    from src.evaluation.boundary_f1 import compute_boundary_f1_single

    pred = np.zeros((64, 64), dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    pred[5:15, 5:15] = 1
    gt[50:60, 50:60] = 1
    score = compute_boundary_f1_single(pred, gt, tolerance=2)
    assert score == 0.0


def test_boundary_f1_both_empty():
    """Boundary F1 is 1.0 when both masks are empty."""
    from src.evaluation.boundary_f1 import compute_boundary_f1_single

    score = compute_boundary_f1_single(np.zeros((32, 32)), np.zeros((32, 32)))
    assert score == 1.0


# ---- __init__.py aggregated functions tests ----

def test_compute_all_metrics_returns_all_keys():
    """compute_all_metrics_single returns all required metric keys."""
    from src.evaluation import compute_all_metrics_single

    gt = make_two_circle_instance_map()
    result = compute_all_metrics_single(gt, gt)
    for key in ["aji", "pq", "sq", "rq", "dice", "jaccard", "boundary_f1"]:
        assert key in result, f"Missing key: {key}"


def test_compute_all_metrics_perfect():
    """compute_all_metrics_single returns near-1.0 scores for perfect prediction."""
    from src.evaluation import compute_all_metrics_single

    gt = make_two_circle_instance_map()
    result = compute_all_metrics_single(gt, gt)
    assert abs(result["aji"] - 1.0) < 1e-6
    assert abs(result["pq"] - 1.0) < 1e-6
    assert abs(result["dice"] - 1.0) < 1e-6


def test_compute_metrics_batch_shape():
    """compute_metrics_batch returns per-image lists with correct length."""
    from src.evaluation import compute_metrics_batch

    gt = make_circle_instance_map()
    preds = [gt, gt, gt]
    gts = [gt, gt, gt]
    result = compute_metrics_batch(preds, gts)
    assert len(result["aji"]) == 3
    assert "mean_aji" in result


def test_evaluation_package_imports():
    """Evaluation package exports all expected symbols."""
    import src.evaluation as ev

    expected = [
        "compute_aji_single", "compute_pq_single",
        "compute_dice_single", "compute_jaccard_single",
        "compute_boundary_f1_single",
        "compute_all_metrics_single", "compute_metrics_batch",
    ]
    for name in expected:
        assert hasattr(ev, name), f"Missing export: {name}"
