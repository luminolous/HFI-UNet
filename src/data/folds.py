"""Cross-organ folds: build, save and load.

Usage:
    python -m src.data.folds    # rewrite the CryoNuSeg fold file from the config
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from src.data.preprocess import list_images
from src.utils.config_loader import get_config
from src.utils.logger import get_logger

logger = get_logger("folds")

__all__ = ["organ_of", "build_cross_organ_folds", "load_fold_images"]


def organ_of(image: str) -> str:
    """Return the organ in an image name such as "Human_AdrenalGland_01"."""
    parts = image.split("_")
    if len(parts) != 3:
        raise ValueError(f"Expected a name like Human_<Organ>_<NN>, got '{image}'.")
    return parts[1]


def build_cross_organ_folds(
    images: Sequence[str], test_organs: Sequence[Sequence[str]]
) -> List[dict]:
    """Build folds in which every organ is tested exactly once.

    The validation organs of fold i are the test organs of fold i+1 (cyclic).
    All other organs are used for training.

    Args:
        images: Image names.
        test_organs: Test organs of each fold.

    Returns:
        One dict per fold with "fold", "organs" and "images"; the last two map
        "train", "val" and "test" to sorted lists.

    Raises:
        ValueError: If the listed organs do not match the organs in images.
    """
    listed = [organ for group in test_organs for organ in group]
    present = {organ_of(image) for image in images}
    if len(listed) != len(set(listed)) or set(listed) != present:
        raise ValueError(
            f"Each organ must be listed once. Listed: {sorted(listed)}, "
            f"present: {sorted(present)}"
        )

    folds = []
    for i, test in enumerate(test_organs):
        val = test_organs[(i + 1) % len(test_organs)]
        train = [organ for organ in listed if organ not in {*test, *val}]
        organs = {"train": sorted(train), "val": sorted(val), "test": sorted(test)}
        folds.append({
            "fold": i,
            "organs": organs,
            "images": {
                split: sorted(im for im in images if organ_of(im) in names)
                for split, names in organs.items()
            },
        })
    return folds


def load_fold_images(path: Path, fold: int, split: str) -> List[str]:
    """Return the image names of one split of one fold.

    Raises:
        KeyError: If the fold or the split does not exist in the file.
    """
    with open(path, "r", encoding="utf-8") as f:
        folds: Dict[int, dict] = {entry["fold"]: entry for entry in json.load(f)["folds"]}
    if fold not in folds:
        raise KeyError(f"Fold {fold} not found in {path}. Available: {sorted(folds)}")
    if split not in folds[fold]["images"]:
        raise KeyError(f"Split '{split}' not found in {path}.")
    return folds[fold]["images"][split]


def main() -> int:
    """Write the CryoNuSeg fold file."""
    dataset_cfg = get_config()["data"]["datasets"]["cryonuseg"]
    folds = build_cross_organ_folds(
        list_images(Path(dataset_cfg["image_dir"])), dataset_cfg["fold_test_organs"]
    )
    path = Path(dataset_cfg["folds_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"dataset": "cryonuseg", "folds": folds}, f, indent=2)
        f.write("\n")
    logger.info("Wrote %d folds to %s", len(folds), path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
