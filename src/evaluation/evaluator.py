"""Whole-image evaluation of a model: one row of metrics per image.

This is the only place where the full metric set of the experiments is
computed. Any failure raises an error; no image is ever scored as zero because
something went wrong.
"""

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from src.data.folds import organ_label
from src.evaluation import compute_all_metrics_single
from src.inference.predictor import forward_whole_image, size_multiple
from src.inference.watershed_postprocess import predictions_to_instances

__all__ = [
    "SUMMARY_METRICS",
    "CSV_COLUMNS",
    "score_instances",
    "export_instances",
    "score_exported",
    "evaluate_loader",
    "pool_metrics",
    "write_per_image_csv",
    "read_per_image_csv",
]

_AVERAGED = ("aji", "pq", "sq", "rq", "dice", "boundary_f1")
_COUNTS = ("touching_pairs", "touching_merged")

SUMMARY_METRICS = (*_AVERAGED, "touching_merge_rate")
CSV_COLUMNS = (
    "variant", "fold", "seed", "split", "image", "organ",
    *_AVERAGED, *_COUNTS, "touching_merge_rate",
)


def score_instances(pred: np.ndarray, gt: np.ndarray, config: dict) -> Dict[str, float]:
    """Score one predicted instance map with the settings in config.evaluation."""
    eval_cfg = config["evaluation"]
    metrics = compute_all_metrics_single(
        pred, gt,
        tolerance=eval_cfg["boundary_tolerance"],
        iou_threshold=eval_cfg["pq_iou_threshold"],
        touching_distance=eval_cfg["touching_distance"],
        touching_match_fraction=eval_cfg["touching_match_fraction"],
    )
    return {k: metrics[k] for k in (*_AVERAGED, *_COUNTS, "touching_merge_rate")}


def export_instances(instances: np.ndarray, folder: Path, image: str) -> None:
    """Save an instance map as <folder>/<image>.npy, for score_exported()."""
    if instances.ndim != 2 or not np.issubdtype(instances.dtype, np.integer):
        raise ValueError(f"Expected a 2D integer map, got {instances.shape} {instances.dtype}.")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{image}.npy", instances.astype(np.int32))


def score_exported(
    pred_dir: Path, gt_dir: Path, images: Sequence[str], config: dict
) -> List[dict]:
    """Score instance maps saved by export_instances(), as evaluate_loader() does.

    Raises:
        FileNotFoundError: If pred_dir does not hold exactly the given images.
        ValueError: If a prediction and its ground truth differ in shape.
    """
    found = {path.stem for path in pred_dir.glob("*.npy")}
    if found != set(images):
        raise FileNotFoundError(
            f"{pred_dir}: missing {sorted(set(images) - found)}, "
            f"unexpected {sorted(found - set(images))}"
        )
    rows = []
    for image in images:
        pred, gt = np.load(pred_dir / f"{image}.npy"), np.load(gt_dir / f"{image}.npy")
        if pred.shape != gt.shape:
            raise ValueError(f"{image}: prediction {pred.shape}, ground truth {gt.shape}")
        rows.append({
            "image": image, "organ": organ_label(image), **score_instances(pred, gt, config),
        })
    return rows


def evaluate_loader(
    model: torch.nn.Module, loader, config: dict, device: torch.device
) -> List[dict]:
    """Predict and score every image of a loader.

    Args:
        model: Trained model. Moved to device and set to eval mode.
        loader: DataLoader over whole images.
        config: Full config.
        device: Computation device.

    Returns:
        One dict per image with "image", "organ" and the metrics.
    """
    model.to(device).eval()
    multiple = size_multiple(config)
    rows = []
    with torch.no_grad():
        for batch in loader:
            predictions = forward_whole_image(model, batch["image"].to(device), multiple)
            for i, name in enumerate(batch["image_name"]):
                pred = predictions_to_instances(
                    {k: v[i : i + 1] for k, v in predictions.items()}, config
                )
                gt = batch["instance_mask"][i].numpy()
                rows.append({
                    "image": name,
                    "organ": organ_label(name),
                    **score_instances(pred, gt, config),
                })
    return rows


def pool_metrics(rows: Sequence[dict]) -> Dict[str, float]:
    """Combine per-image rows: means, and the pooled touching merge rate.

    The touching merge rate is all merged pairs divided by all touching pairs.
    It is NaN if there is no touching pair.
    """
    if not rows:
        raise ValueError("No images to pool.")
    pooled = {k: float(np.mean([row[k] for row in rows])) for k in _AVERAGED}
    pooled.update({k: int(sum(row[k] for row in rows)) for k in _COUNTS})
    pairs = pooled["touching_pairs"]
    pooled["touching_merge_rate"] = (
        pooled["touching_merged"] / pairs if pairs > 0 else float("nan")
    )
    return pooled


def write_per_image_csv(rows: Sequence[dict], path: str) -> None:
    """Write rows holding exactly CSV_COLUMNS."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            missing = set(CSV_COLUMNS) - set(row)
            if missing:
                raise ValueError(f"Row lacks columns: {sorted(missing)}")
            writer.writerow(row)


def read_per_image_csv(path: str) -> List[dict]:
    """Read rows written by write_per_image_csv; values stay strings."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Per-image metrics not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
