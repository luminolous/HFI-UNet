"""Nucleus counts and contour overlays for the preprocessed MoNuSeg images.

Writes:
    results/monuseg_counts.csv                  counts per image
    outputs/figures/monuseg_contours.png        3 images with their contours

The figure stays in outputs/ because the licence of the images (CC BY-NC-SA
4.0) keeps them out of this repository. It shows the images with the fewest,
the median and the most nuclei, so the choice is not made by eye. The images
are the raw ones, not the stain-normalized arrays.

Usage:
    python scripts/audit_monuseg.py
"""

import csv
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.monuseg import list_monuseg_images  # noqa: E402
from src.data.preprocess import read_rgb  # noqa: E402
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.io import read_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("audit_monuseg")

COUNTS_PATH = Path("results/monuseg_counts.csv")
FIGURE_PATH = Path("outputs/figures/monuseg_contours.png")
COLUMNS = ("image", "split", "n_polygons", "n_degenerate", "n_empty", "n_overwritten",
           "n_instances", "overlap_pixels")
CONTOUR = (0, 255, 0)
CROP = 250


def pick_examples(entries: List[dict]) -> List[dict]:
    """Return the entries with the fewest, the median and the most nuclei."""
    ordered = sorted(entries, key=lambda e: (e["n_instances"], e["image"]))
    return [ordered[0], ordered[len(ordered) // 2], ordered[-1]]


def draw_contours(rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return the image with the inner border pixels of every nucleus marked."""
    marked = rgb.copy()
    marked[find_boundaries(labels, mode="inner")] = CONTOUR
    return marked


def main() -> int:
    """Write the table and the figure."""
    config = get_config()
    array_dir = Path(config["data"]["processed_v2_dir"]) / "monuseg"
    entries = read_json(str(array_dir / "manifest.json"))["images"]
    with open(COUNTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    for split in ("train", "test"):
        part = [e for e in entries if e["split"] == split]
        logger.info("%s: %d images, %s", split, len(part),
                    ", ".join(f"{c}={sum(e[c] for e in part)}" for c in COLUMNS[2:]))

    files = list_monuseg_images(config["data"]["datasets"]["monuseg"])
    paths = {**files["train"], **files["test"]}
    fig, axes = plt.subplots(3, 3, figsize=(15, 15.6))
    for row, entry in zip(axes, pick_examples(entries)):
        rgb = read_rgb(paths[entry["image"]][0])
        marked = draw_contours(rgb, np.load(array_dir / "instances" / f"{entry['image']}.npy"))
        y = (rgb.shape[0] - CROP) // 2
        x = (rgb.shape[1] - CROP) // 2
        centre = (slice(y, y + CROP), slice(x, x + CROP))
        row[0].imshow(marked)
        row[0].add_patch(plt.Rectangle((x, y), CROP, CROP, fill=False, color="yellow", lw=1.5))
        row[1].imshow(rgb[centre], interpolation="nearest")
        row[2].imshow(marked[centre], interpolation="nearest")
        row[0].set_title(f"{entry['image']} ({entry['split']}): {entry['n_instances']} nuclei",
                         fontsize=10)
        row[1].set_title(f"centre {CROP}x{CROP}, raw", fontsize=10)
        row[2].set_title("same crop with contours", fontsize=10)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=110)
    plt.close(fig)
    logger.info("Wrote %s and %s", COUNTS_PATH, FIGURE_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
