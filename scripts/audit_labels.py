"""Compare the CryoNuSeg label folders with the ImageJ ROI annotations.

For each image: number of labels in "label masks" and "label masks modify",
number of ROIs, and how the regions that differ between the two folders arise.
A region is an 8-connected group of differing pixels with one value in
"label masks". Its neighbours are the labels of "label masks modify" within
one pixel of the region.

Usage:
    python scripts/audit_labels.py
"""

import csv
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.folds import organ_of  # noqa: E402
from src.data.preprocess import (  # noqa: E402
    count_instances,
    count_rois,
    list_images,
    read_label_mask,
)
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("audit_labels")

SUMMED_LABEL_FOLDER = "label masks"
OUTPUT_PATH = Path("results/label_audit.csv")
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def classify_differing_regions(summed: np.ndarray, modified: np.ndarray) -> Dict[str, int]:
    """Count differing regions by how their value relates to neighbouring labels.

    Args:
        summed: Instance map from "label masks".
        modified: Instance map from "label masks modify".

    Returns:
        Dict with "differing_regions", "sum_of_two", "sum_of_three" and "other".
    """
    counts = {"differing_regions": 0, "sum_of_two": 0, "sum_of_three": 0, "other": 0}
    differs = summed != modified
    for value in np.unique(summed[differs]):
        regions, _ = label(differs & (summed == value), structure=_EIGHT_CONNECTED)
        for index, box in enumerate(find_objects(regions), start=1):
            padded = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in box)
            nearby = binary_dilation(regions[padded] == index, structure=_EIGHT_CONNECTED)
            neighbours = [int(v) for v in np.unique(modified[padded][nearby]) if v > 0]
            counts["differing_regions"] += 1
            if any(sum(c) == value for c in combinations(neighbours, 2)):
                counts["sum_of_two"] += 1
            elif any(sum(c) == value for c in combinations(neighbours, 3)):
                counts["sum_of_three"] += 1
            else:
                counts["other"] += 1
    return counts


def audit_image(image: str, summed_dir: Path, modified_dir: Path, roi_dir: Path) -> dict:
    """Return one row of the audit table."""
    summed = read_label_mask(summed_dir / f"{image}.tif")
    modified = read_label_mask(modified_dir / f"{image}.tif")
    return {
        "image": image,
        "organ": organ_of(image),
        "n_label_masks": count_instances(summed),
        "n_label_masks_modify": count_instances(modified),
        "n_rois": count_rois(roi_dir, image),
        "foreground_identical": bool(np.array_equal(summed > 0, modified > 0)),
        "differing_pixels": int((summed != modified).sum()),
        **classify_differing_regions(summed, modified),
    }


def main() -> int:
    """Audit all images and write the CSV."""
    dataset_cfg = get_config()["data"]["datasets"]["cryonuseg"]
    modified_dir = Path(dataset_cfg["label_dir"])
    summed_dir = modified_dir.parent / SUMMED_LABEL_FOLDER
    rows = [
        audit_image(image, summed_dir, modified_dir, Path(dataset_cfg["roi_dir"]))
        for image in list_images(Path(dataset_cfg["image_dir"]))
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    for key, value in rows[0].items():
        if isinstance(value, int):  # includes the boolean column
            logger.info("%-22s %d", key, sum(row[key] for row in rows))
    logger.info("Wrote %d images to %s", len(rows), OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
