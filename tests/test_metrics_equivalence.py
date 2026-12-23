"""New metrics against the first-round implementations and brute force."""

from itertools import permutations

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from src.evaluation import compute_all_metrics_single
from src.evaluation.aji import compute_aji_single
from src.evaluation.merge_split import compute_touching_merge_rate, find_touching_pairs
from src.evaluation.overlap import instance_overlap_table
from src.evaluation.panoptic_quality import compute_pq_single


def reference_pq(
    pred_instance_map: np.ndarray,
    gt_instance_map: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict:
    """First-round implementation: all pairs with full-image masks."""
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


def reference_touching(
    pred: np.ndarray,
    gt: np.ndarray,
    dilation: int = 2,
    match_thresh: float = 0.3,
) -> dict:
    """First-round implementation: every nucleus dilated, all pairs compared."""
    gt_ids = np.unique(gt[gt > 0])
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


def random_maps(seed: int, size: int = 64, count: int = 25):
    """Return (gt, pred): random discs, with pred a jittered copy of gt.

    Labels are not contiguous and not in spatial order.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.arange(1, 4 * count), size=count, replace=False)
    yy, xx = np.mgrid[:size, :size]
    gt = np.zeros((size, size), dtype=np.int32)
    pred = np.zeros_like(gt)
    for value in labels:
        y, x = rng.integers(0, size, 2)
        r = rng.integers(3, 8)
        gt[(yy - y) ** 2 + (xx - x) ** 2 <= r**2] = value
        if rng.random() < 0.85:
            y, x = y + rng.integers(-2, 3), x + rng.integers(-2, 3)
            r = r + rng.integers(-1, 2)
            pred[(yy - y) ** 2 + (xx - x) ** 2 <= r**2] = 4 * count - value
    return gt, pred


@pytest.mark.parametrize("seed", range(20))
def test_pq_equals_first_round_implementation(seed):
    gt, pred = random_maps(seed)
    # The old code accepted IoU >= threshold, the protocol asks for IoU > 0.5.
    # The next float above 0.5 makes the old comparison strict.
    old = reference_pq(pred, gt, iou_threshold=np.nextafter(0.5, 1.0))
    new = compute_pq_single(pred, gt)
    assert old["tp"] > 0 and old["fp"] > 0
    assert new == pytest.approx(old, abs=1e-12)


@pytest.mark.parametrize("distance", [1, 2, 3])
@pytest.mark.parametrize("seed", range(10))
def test_touching_equals_first_round_implementation(seed, distance):
    gt, pred = random_maps(seed)
    pred[pred % 3 == 0] = pred.max()  # fuse some predictions to get merges
    old = reference_touching(pred, gt, dilation=distance)
    assert old["touching_pairs"] > 0
    assert compute_touching_merge_rate(pred, gt, dilation=distance) == old


def test_touching_references_contain_merges():
    merged = 0
    for seed in range(10):
        gt, pred = random_maps(seed)
        pred[pred % 3 == 0] = pred.max()
        merged += compute_touching_merge_rate(pred, gt)["touching_merged"]
    assert merged > 0


def test_touching_distance_limit():
    gt = np.zeros((8, 12), dtype=np.int32)
    gt[2:4, 2:4] = 9
    gt[5:7, 5:7] = 4  # offset (2, 2) between the nearest corners
    assert find_touching_pairs(gt, 1).tolist() == []
    assert find_touching_pairs(gt, 2).tolist() == [[4, 9]]
    assert find_touching_pairs(gt[:, ::-1], 2).tolist() == [[4, 9]]


def test_pq_needs_iou_above_threshold():
    gt = np.zeros((4, 8), dtype=np.int32)
    pred = gt.copy()
    gt[0, :4] = 1
    pred[0, :2] = 1  # IoU is exactly 0.5
    assert compute_pq_single(pred, gt)["tp"] == 0
    pred[0, :3] = 1
    assert compute_pq_single(pred, gt)["tp"] == 1


def test_pq_rejects_threshold_below_half():
    gt = np.ones((4, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="at least 0.5"):
        compute_pq_single(gt, gt, iou_threshold=0.4)


def brute_force_aji(pred, gt):
    """AJI+ with the matching found by trying every assignment."""
    table = instance_overlap_table(gt, pred)
    iou, union = table.iou(), table.union()
    n_gt, n_pred = iou.shape
    best = (-1.0, None)
    # Padding with None lets a ground-truth nucleus stay unmatched.
    for columns in set(permutations([*range(n_pred), *[None] * n_gt], n_gt)):
        pairs = [(g, p) for g, p in enumerate(columns) if p is not None and iou[g, p] > 0]
        best = max(best, (sum(iou[g, p] for g, p in pairs), pairs), key=lambda item: item[0])
    pairs = best[1]
    inter = sum(table.inter[g, p] for g, p in pairs)
    total = sum(union[g, p] for g, p in pairs)
    total += sum(a for g, a in enumerate(table.gt_area) if g not in {g for g, _ in pairs})
    total += sum(a for p, a in enumerate(table.pred_area) if p not in {p for _, p in pairs})
    return inter / total


@pytest.mark.parametrize("seed", range(10))
def test_aji_equals_brute_force(seed):
    gt, pred = random_maps(seed, size=24, count=4)
    assert compute_aji_single(pred, gt) == pytest.approx(brute_force_aji(pred, gt), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_aji_does_not_depend_on_label_numbers(seed):
    gt, pred = random_maps(seed)
    order = np.random.default_rng(seed).permutation(np.arange(1, 101))
    relabel = np.concatenate([[0], order])
    expected = compute_aji_single(pred, gt)
    assert compute_aji_single(relabel[pred], relabel[gt]) == pytest.approx(expected, abs=1e-12)


def test_overlap_table_rejects_different_shapes():
    with pytest.raises(ValueError, match="Shape mismatch"):
        instance_overlap_table(np.zeros((4, 4), int), np.zeros((4, 5), int))


def test_all_metrics_include_poolable_touching_counts():
    gt, _ = random_maps(0)
    scores = compute_all_metrics_single(gt, gt)
    assert scores["aji"] == scores["pq"] == 1.0
    assert scores["touching_pairs"] > 0 and scores["touching_merged"] == 0
