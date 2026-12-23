"""Score the post-processing on perfect semantic masks.

The true foreground of every CryoNuSeg image goes through the same
distance-transform watershed as the model predictions. The result is the
ceiling that a model with a perfect semantic mask reaches. No model is
involved.

Writes one row per organ and one row "all" to results/oracle_ceiling.csv.
Metrics are means over images; the touching merge rate is pooled.

Usage:
    python scripts/oracle_ceiling.py
"""

import csv
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.folds import organ_of  # noqa: E402
from src.evaluation.evaluator import pool_metrics, score_instances  # noqa: E402
from src.inference.watershed_postprocess import semantic_to_instances  # noqa: E402
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("oracle_ceiling")

DATASET = "cryonuseg"
OUTPUT_PATH = Path("results/oracle_ceiling.csv")


def oracle_row(image: str, gt: np.ndarray, config: dict) -> dict:
    """Score the watershed of the true foreground of one image."""
    pred = semantic_to_instances((gt > 0).astype(np.uint8), config)
    return {
        "image": image,
        "organ": organ_of(image),
        "n_gt": len(np.unique(gt[gt > 0])),
        "n_pred": len(np.unique(pred[pred > 0])),
        **score_instances(pred, gt, config),
    }


def summarize(name: str, rows: List[dict]) -> dict:
    """Combine the images of one organ (or all images) into one table row."""
    return {
        "organ": name,
        "n_images": len(rows),
        "n_gt": sum(row["n_gt"] for row in rows),
        "n_pred": sum(row["n_pred"] for row in rows),
        **pool_metrics(rows),
    }


def main() -> int:
    """Score all images and write the CSV."""
    config = get_config()
    instance_dir = Path(config["data"]["processed_v2_dir"]) / DATASET / "instances"
    paths = sorted(instance_dir.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No instance maps in {instance_dir}. Run src.data.preprocess.")

    rows, seconds = [], []
    for path in paths:
        gt = np.load(path)
        start = time.perf_counter()
        rows.append(oracle_row(path.stem, gt, config))
        seconds.append(time.perf_counter() - start)

    organs = sorted({row["organ"] for row in rows})
    table = [summarize(o, [r for r in rows if r["organ"] == o]) for o in organs]
    table.append(summarize("all", rows))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)

    for row in table:
        logger.info(
            "%-14s AJI=%.4f PQ=%.4f Dice=%.4f TouchMerge=%.4f",
            row["organ"], row["aji"], row["pq"], row["dice"], row["touching_merge_rate"],
        )
    densest = max(range(len(rows)), key=lambda i: rows[i]["n_gt"])
    logger.info(
        "Densest image %s (%d nuclei): watershed and all metrics in %.2f s",
        rows[densest]["image"], rows[densest]["n_gt"], seconds[densest],
    )
    logger.info("Wrote %s", OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
