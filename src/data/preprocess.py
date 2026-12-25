"""Whole-image preprocessing for the revision.

Stores each image once, uncropped, so that every fold can share the same files:

    data/processed_v2/<dataset>/rgb/<image>.npy        (H, W, 3) float32 in [0, 1]
    data/processed_v2/<dataset>/instances/<image>.npy  (H, W) int32
    data/processed_v2/<dataset>/sdf/<image>.npy        (H, W) float32 in [-1, 1]
    data/processed_v2/<dataset>/boundary/<image>.npy   (H, W) uint8 in {0, 1}
    data/processed_v2/<dataset>/manifest.json

Usage:
    python -m src.data.preprocess --dataset cryonuseg
    python -m src.data.preprocess --dataset monuseg
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.data.monuseg import list_monuseg_images, read_annotation
from src.data.preprocessing import apply_stain_normalization
from src.data.sdf_generation import instance_mask_to_boundary, instance_mask_to_sdf
from src.utils.config_loader import get_config
from src.utils.io import save_numpy
from src.utils.logger import get_logger

logger = get_logger("preprocess")

__all__ = [
    "ACCEPTED_LABEL_FOLDER",
    "list_images",
    "read_rgb",
    "read_label_mask",
    "count_instances",
    "count_rois",
    "check_label_source",
    "check_instance_count",
    "build_image_arrays",
    "check_output_dir",
    "write_arrays",
    "preprocess_cryonuseg",
    "preprocess_monuseg",
]

ACCEPTED_LABEL_FOLDER = "label masks modify"


def list_images(image_dir: Path) -> List[str]:
    """Return the sorted stems of all .tif images in a folder.

    Raises:
        FileNotFoundError: If the folder is missing or holds no .tif file.
    """
    stems = sorted(p.stem for p in Path(image_dir).glob("*.tif"))
    if not stems:
        raise FileNotFoundError(f"No .tif images found in: {image_dir}")
    return stems


def read_rgb(path: Path) -> np.ndarray:
    """Read an image as (H, W, 3) uint8 RGB."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_label_mask(path: Path) -> np.ndarray:
    """Read an instance label image as (H, W) int32."""
    labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if labels is None:
        raise FileNotFoundError(f"Cannot read label mask: {path}")
    if labels.ndim != 2:
        raise ValueError(f"Expected a 2D label mask, got shape {labels.shape}: {path}")
    return labels.astype(np.int32)


def count_instances(labels: np.ndarray) -> int:
    """Count the distinct positive labels in an instance map."""
    return int(np.unique(labels[labels > 0]).size)


def count_rois(roi_dir: Path, image: str) -> int:
    """Count the ImageJ .roi files of one image.

    Raises:
        FileNotFoundError: If the image has no ROI file.
    """
    n_rois = sum(1 for _ in (Path(roi_dir) / image).glob("*.roi"))
    if n_rois == 0:
        raise FileNotFoundError(f"No .roi files found in: {Path(roi_dir) / image}")
    return n_rois


def check_label_source(label_dir: Path) -> None:
    """Raise ValueError unless the label folder is the accepted one."""
    if Path(label_dir).name != ACCEPTED_LABEL_FOLDER:
        raise ValueError(
            f"Label folder must be '{ACCEPTED_LABEL_FOLDER}', got '{label_dir}'. "
            "Other folders store summed labels where nuclei overlap."
        )


def check_instance_count(
    image: str, n_instances: int, n_rois: int, max_difference: int
) -> None:
    """Raise ValueError if instance and ROI counts differ by more than max_difference."""
    if abs(n_instances - n_rois) > max_difference:
        raise ValueError(
            f"{image}: {n_instances} instances but {n_rois} ROIs "
            f"(largest accepted difference is {max_difference})."
        )


def build_image_arrays(
    rgb: np.ndarray,
    labels: np.ndarray,
    stain_reference: np.ndarray,
    stain_method: str,
    sdf_max_distance: Optional[float],
) -> Dict[str, np.ndarray]:
    """Compute all stored arrays for one whole image.

    Args:
        rgb: (H, W, 3) uint8 image.
        labels: (H, W) instance map.
        stain_reference: (H, W, 3) uint8 reference image.
        stain_method: Passed to apply_stain_normalization.
        sdf_max_distance: Passed to instance_mask_to_sdf.

    Returns:
        Dict with keys "rgb", "instances", "sdf" and "boundary".

    Raises:
        ValueError: If image and label sizes differ.
    """
    if rgb.shape[:2] != labels.shape:
        raise ValueError(f"Image {rgb.shape[:2]} and labels {labels.shape} differ in size.")
    normalized = apply_stain_normalization(rgb, stain_reference, method=stain_method)
    return {
        "rgb": normalized.astype(np.float32) / 255.0,
        "instances": labels.astype(np.int32),
        "sdf": instance_mask_to_sdf(labels, max_distance=sdf_max_distance),
        "boundary": instance_mask_to_boundary(labels).astype(np.uint8),
    }


def check_output_dir(output_dir: Path) -> None:
    """Raise FileExistsError if the output folder already holds files."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}. "
            "Existing data is never overwritten; choose another --output-dir."
        )


def write_arrays(
    config: dict,
    image_paths: Dict[str, Path],
    all_labels: Dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    """Compute and save the arrays of all images.

    Every dataset is matched to the same stain reference, a CryoNuSeg image.

    Args:
        config: Full config. Reads preprocessing and data.datasets.cryonuseg.
        image_paths: Image file per image name.
        all_labels: Instance map per image name.
        output_dir: Folder for the arrays.
    """
    reference_cfg = config["data"]["datasets"]["cryonuseg"]
    reference = read_rgb(
        Path(reference_cfg["image_dir"]) / f"{reference_cfg['stain_reference']}.tif"
    )
    for i, (image, path) in enumerate(image_paths.items(), start=1):
        arrays = build_image_arrays(
            read_rgb(path), all_labels[image], reference,
            config["preprocessing"]["stain_norm_method"],
            config["preprocessing"]["sdf_max_distance"],
        )
        for name, array in arrays.items():
            save_numpy(array, str(output_dir / name / f"{image}.npy"))
        logger.info("[%d/%d] %s", i, len(image_paths), image)


def _write_manifest(manifest: dict, output_dir: Path) -> dict:
    """Write manifest.json. Called last: its presence means a complete folder."""
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def preprocess_cryonuseg(config: dict, output_dir: Path) -> dict:
    """Preprocess all CryoNuSeg images and write the manifest.

    Labels of every image are checked before anything is written.

    Args:
        config: Full config. Reads data.datasets.cryonuseg and preprocessing.
        output_dir: New folder for the arrays. Must not exist or must be empty.

    Returns:
        The manifest that was written to <output_dir>/manifest.json.

    Raises:
        FileExistsError: If output_dir already holds files.
    """
    output_dir = Path(output_dir)
    check_output_dir(output_dir)

    dataset_cfg = config["data"]["datasets"]["cryonuseg"]
    image_dir = Path(dataset_cfg["image_dir"])
    label_dir = Path(dataset_cfg["label_dir"])
    roi_dir = Path(dataset_cfg["roi_dir"])
    max_difference = dataset_cfg["max_roi_count_difference"]

    check_label_source(label_dir)
    images = list_images(image_dir)
    all_labels, entries = {}, []
    for image in images:
        labels = read_label_mask(label_dir / f"{image}.tif")
        n_instances, n_rois = count_instances(labels), count_rois(roi_dir, image)
        check_instance_count(image, n_instances, n_rois, max_difference)
        all_labels[image] = labels
        entries.append({
            "image": image,
            "height": labels.shape[0],
            "width": labels.shape[1],
            "n_instances": n_instances,
            "n_rois": n_rois,
        })

    image_paths = {image: image_dir / f"{image}.tif" for image in images}
    write_arrays(config, image_paths, all_labels, output_dir)
    return _write_manifest({
        "dataset": "cryonuseg",
        "sources": {
            "images": image_dir.as_posix(),
            "labels": label_dir.as_posix(),
            "rois": roi_dir.as_posix(),
        },
        "settings": {
            "stain_norm_method": config["preprocessing"]["stain_norm_method"],
            "stain_reference": dataset_cfg["stain_reference"],
            "sdf_max_distance": config["preprocessing"]["sdf_max_distance"],
            "max_roi_count_difference": max_difference,
        },
        "n_images": len(images),
        "n_instances": sum(e["n_instances"] for e in entries),
        "images": entries,
    }, output_dir)


def preprocess_monuseg(config: dict, output_dir: Path) -> dict:
    """Preprocess the official MoNuSeg training and test images.

    Args:
        config: Full config. Reads data.datasets and preprocessing.
        output_dir: New folder for the arrays. Must not exist or must be empty.

    Returns:
        The manifest. Each image entry holds its split and the polygon counts
        of read_annotation().

    Raises:
        FileExistsError: If output_dir already holds files.
    """
    output_dir = Path(output_dir)
    check_output_dir(output_dir)
    dataset_cfg = config["data"]["datasets"]["monuseg"]
    image_paths, all_labels, entries = {}, {}, []
    for split, files in list_monuseg_images(dataset_cfg).items():
        for image, (image_path, xml_path) in files.items():
            height, width = read_rgb(image_path).shape[:2]
            labels, counts = read_annotation(xml_path, (height, width))
            image_paths[image], all_labels[image] = image_path, labels
            entries.append({
                "image": image, "split": split, "height": height, "width": width, **counts,
            })
    write_arrays(config, image_paths, all_labels, output_dir)
    return _write_manifest({
        "dataset": "monuseg",
        "licence": "CC BY-NC-SA 4.0",
        "sources": {k: dataset_cfg[k] for k in (
            "train_image_dir", "train_annotation_dir", "test_image_dir", "test_annotation_dir",
        )},
        "settings": {
            "stain_norm_method": config["preprocessing"]["stain_norm_method"],
            "stain_reference": config["data"]["datasets"]["cryonuseg"]["stain_reference"],
            "sdf_max_distance": config["preprocessing"]["sdf_max_distance"],
            "excluded_images": dataset_cfg["excluded_images"],
        },
        "n_images": len(entries),
        "n_instances": sum(e["n_instances"] for e in entries),
        "images": entries,
    }, output_dir)


_DATASETS = {"cryonuseg": preprocess_cryonuseg, "monuseg": preprocess_monuseg}


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Preprocess whole images.")
    parser.add_argument("--dataset", required=True, choices=sorted(_DATASETS))
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: <data.processed_v2_dir>/<dataset>.",
    )
    args = parser.parse_args()

    config = get_config()
    output_dir = args.output_dir or Path(config["data"]["processed_v2_dir"]) / args.dataset
    manifest = _DATASETS[args.dataset](config, output_dir)
    logger.info(
        "Done: %d images, %d instances -> %s",
        manifest["n_images"], manifest["n_instances"], output_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
