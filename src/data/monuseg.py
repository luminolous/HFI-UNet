"""MoNuSeg files: image lists and XML polygon annotations."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from skimage.draw import polygon

__all__ = ["list_monuseg_images", "read_annotation"]

_MIN_VERTICES = 3


def list_monuseg_images(dataset_cfg: dict) -> Dict[str, Dict[str, Tuple[Path, Path]]]:
    """Return {split: {image: (image file, annotation file)}} for train and test.

    Args:
        dataset_cfg: Entry data.datasets.monuseg of the config.

    Raises:
        FileNotFoundError: If an image has no annotation.
        ValueError: If an excluded image is absent, or the number of images is
            not the one in the config.
    """
    excluded = set(dataset_cfg["excluded_images"])
    found = {}
    for split in ("train", "test"):
        image_dir = Path(dataset_cfg[f"{split}_image_dir"])
        annotation_dir = Path(dataset_cfg[f"{split}_annotation_dir"])
        files = {
            path.stem: (path, annotation_dir / f"{path.stem}.xml")
            for path in sorted(image_dir.glob("*.tif"))
        }
        if split == "train":
            absent = excluded - set(files)
            if absent:
                raise ValueError(f"Excluded images are not in {image_dir}: {sorted(absent)}")
            files = {k: v for k, v in files.items() if k not in excluded}
        expected = dataset_cfg[f"n_{split}_images"]
        if len(files) != expected:
            raise ValueError(f"Expected {expected} {split} images in {image_dir}, got {len(files)}")
        for _, xml_path in files.values():
            if not xml_path.is_file():
                raise FileNotFoundError(f"Annotation not found: {xml_path}")
        found[split] = files
    return found


def read_annotation(path: Path, shape: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, int]]:
    """Draw the polygons of one annotation file into an instance map.

    Each polygon gets its own label, in file order. Where polygons overlap, the
    later one overwrites the earlier one; labels are never added together. A
    pixel belongs to a polygon if its centre lies inside. Annotation coordinates
    run from 0 to the image size, so the centre of pixel i is at i + 0.5.

    Args:
        path: XML file.
        shape: (H, W) of the image.

    Returns:
        (labels, counts): an (H, W) int32 map with labels 1..n in file order
        (with gaps), and the counts "n_polygons", "n_degenerate" (fewer than 3
        vertices), "n_empty" (covers no pixel centre inside the image),
        "n_overwritten" (fully covered by later polygons), "n_instances" and
        "overlap_pixels".
    """
    labels = np.zeros(shape, dtype=np.int32)
    n_polygons = n_degenerate = n_empty = overlap_pixels = 0
    for region in ET.parse(path).getroot().iter("Region"):
        n_polygons += 1
        vertices = np.array(
            [(float(v.get("Y")), float(v.get("X"))) for v in region.iter("Vertex")]
        )
        if len(vertices) < _MIN_VERTICES:
            n_degenerate += 1
            continue
        rows, cols = polygon(vertices[:, 0] - 0.5, vertices[:, 1] - 0.5, shape)
        if len(rows) == 0:
            n_empty += 1
            continue
        overlap_pixels += int((labels[rows, cols] > 0).sum())
        labels[rows, cols] = n_polygons
    n_instances = len(np.unique(labels[labels > 0]))
    return labels, {
        "n_polygons": n_polygons,
        "n_degenerate": n_degenerate,
        "n_empty": n_empty,
        "n_overwritten": n_polygons - n_degenerate - n_empty - n_instances,
        "n_instances": n_instances,
        "overlap_pixels": overlap_pixels,
    }
