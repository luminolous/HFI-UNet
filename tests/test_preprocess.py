"""Tests for whole-image preprocessing, the instance SDF and stain normalization."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from src.data import preprocess
from src.data.preprocessing import apply_stain_normalization
from src.data.sdf_generation import instance_mask_to_sdf

_SIZE = 48


def _random_instances(seed: int, size: int = 64, count: int = 25) -> np.ndarray:
    """Overlapping random discs with non-consecutive labels, some at the border."""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:size, :size]
    labels = np.zeros((size, size), dtype=np.int32)
    for i in range(count):
        cy, cx = rng.integers(0, size, 2)
        labels[(x - cx) ** 2 + (y - cy) ** 2 <= rng.integers(1, 9) ** 2] = 3 * i + 2
    return labels


def _reference_sdf(labels: np.ndarray, max_distance: float) -> np.ndarray:
    """Definition of the instance SDF: two full transforms per instance."""
    combined = np.full(labels.shape, np.inf)
    for iid in np.unique(labels[labels > 0]):
        inside = labels == iid
        sdf = distance_transform_edt(~inside) - distance_transform_edt(inside)
        combined = np.minimum(combined, sdf)
    return np.clip(combined / max_distance, -1.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("seed", range(5))
def test_instance_sdf_equals_definition(seed: int) -> None:
    """The bounding-box computation equals the per-instance definition exactly."""
    labels = _random_instances(seed)
    np.testing.assert_array_equal(
        instance_mask_to_sdf(labels, max_distance=20), _reference_sdf(labels, 20)
    )


# ---- stain normalization ----

def test_stain_none_returns_equal_copy() -> None:
    """Method "none" leaves the image unchanged and does not alias it."""
    image = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    out = apply_stain_normalization(image, image[::-1], method="none")
    np.testing.assert_array_equal(out, image)
    assert out is not image


def test_stain_histogram_matches_skimage() -> None:
    """Method "histogram" keeps the first-round output: match_histograms as uint8."""
    from skimage.exposure import match_histograms

    rng = np.random.default_rng(0)
    source = rng.integers(0, 120, (32, 32, 3), dtype=np.uint8)
    reference = rng.integers(90, 256, (32, 32, 3), dtype=np.uint8)
    expected = match_histograms(source, reference, channel_axis=-1).astype(np.uint8)
    np.testing.assert_array_equal(
        apply_stain_normalization(source, reference, method="histogram"), expected
    )


def test_stain_macenko_without_library_raises(monkeypatch) -> None:
    """Method "macenko" never falls back when staintools is missing."""
    monkeypatch.setitem(sys.modules, "staintools", None)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ImportError, match="staintools"):
        apply_stain_normalization(image, image, method="macenko")


def test_stain_unknown_method_raises() -> None:
    """An unknown method name is an error."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="vahadane"):
        apply_stain_normalization(image, image, method="vahadane")


# ---- preprocessing ----

def _make_dataset(root: Path, n_rois: int = 2, label_folder: str = "label masks modify") -> dict:
    """Write a two-image dataset with two nuclei per image; return its config."""
    rng = np.random.default_rng(0)
    labels = np.zeros((_SIZE, _SIZE), dtype=np.uint16)
    labels[5:15, 5:15] = 1
    labels[5:15, 15:25] = 2
    for folder in ("images", label_folder):
        (root / folder).mkdir(parents=True)
    for image in ("Human_Skin_01", "Human_Skin_02"):
        rgb = rng.integers(0, 256, (_SIZE, _SIZE, 3), dtype=np.uint8)
        cv2.imwrite(str(root / "images" / f"{image}.tif"), rgb)
        cv2.imwrite(str(root / label_folder / f"{image}.tif"), labels)
        (root / "rois" / image).mkdir(parents=True)
        for i in range(n_rois):
            (root / "rois" / image / f"{i}.roi").touch()
    return {
        "data": {"datasets": {"cryonuseg": {
            "image_dir": str(root / "images"),
            "label_dir": str(root / label_folder),
            "roi_dir": str(root / "rois"),
            "stain_reference": "Human_Skin_01",
            "max_roi_count_difference": 2,
        }}},
        "preprocessing": {"stain_norm_method": "histogram", "sdf_max_distance": 20},
    }


def test_preprocess_writes_whole_images_and_manifest(tmp_path: Path) -> None:
    """Arrays are whole images with the documented types; the manifest matches them."""
    out = tmp_path / "out"
    preprocess.preprocess_cryonuseg(_make_dataset(tmp_path / "raw"), out)

    expected = {"rgb": np.float32, "instances": np.int32, "sdf": np.float32, "boundary": np.uint8}
    for name, dtype in expected.items():
        array = np.load(out / name / "Human_Skin_02.npy")
        assert array.shape[:2] == (_SIZE, _SIZE) and array.dtype == dtype, name
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [e["image"] for e in manifest["images"]] == ["Human_Skin_01", "Human_Skin_02"]
    assert manifest["n_instances"] == 4
    assert manifest["settings"]["stain_norm_method"] == "histogram"


def test_preprocess_never_overwrites(tmp_path: Path) -> None:
    """A second run into the same folder is refused."""
    config, out = _make_dataset(tmp_path / "raw"), tmp_path / "out"
    preprocess.preprocess_cryonuseg(config, out)
    with pytest.raises(FileExistsError):
        preprocess.preprocess_cryonuseg(config, out)


def test_preprocess_rejects_summed_label_folder(tmp_path: Path) -> None:
    """The folder with summed labels is refused and nothing is written."""
    config = _make_dataset(tmp_path / "raw", label_folder="label masks")
    with pytest.raises(ValueError, match="label masks modify"):
        preprocess.preprocess_cryonuseg(config, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("n_rois, accepted", [(4, True), (5, False)])
def test_preprocess_checks_roi_count(tmp_path: Path, n_rois: int, accepted: bool) -> None:
    """A difference of 2 between instances and ROIs passes, 3 raises."""
    config, out = _make_dataset(tmp_path / "raw", n_rois=n_rois), tmp_path / "out"
    if accepted:
        preprocess.preprocess_cryonuseg(config, out)
    else:
        with pytest.raises(ValueError, match="ROIs"):
            preprocess.preprocess_cryonuseg(config, out)
        assert not out.exists()
