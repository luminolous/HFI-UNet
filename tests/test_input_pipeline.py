"""Tests for the input pipeline: dataset, augmentation and input modes."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.augmentation import apply_geometric_to_stack, apply_photometric_to_raw
from src.data.dataset import CryoNuSegDataset
from src.data.preprocessing import extract_nucleus_channel, normalize_to_unit_range
from src.data.sdf_generation import instance_mask_to_boundary, instance_mask_to_sdf
from src.features.channel_builder import build_channel_1, build_six_channels
from src.features.input_builder import INPUT_MODES, build_input, make_noise_image
from src.training.train_pipeline import build_dataloader
from src.utils.config_loader import get_config
from src.utils.seed import set_seed

_IMAGE_SIZE, _PATCH, _STRIDE = 96, 64, 32
_IMAGES = {
    "train": ["Human_Skin_01", "Human_Skin_02"],
    "val": ["Human_Larynx_01"],
    "test": ["Human_Pleura_01"],
}
_ALL = [0, 1, 2, 3, 4, 5]


def _smooth_rgb(seed: int, size: int = _IMAGE_SIZE) -> np.ndarray:
    """Random (H, W, 3) image with smooth structure and stored-uint8 values."""
    from scipy.ndimage import gaussian_filter

    noise = np.random.default_rng(seed).random((size, size, 3))
    smooth = np.stack([gaussian_filter(noise[..., c], 2.0) for c in range(3)], axis=-1)
    smooth = 0.1 + 0.8 * (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (np.rint(smooth * 255) / 255).astype(np.float32)


def _labels(seed: int) -> np.ndarray:
    """Asymmetric layout of rectangular nuclei with large, non-consecutive labels."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((_IMAGE_SIZE, _IMAGE_SIZE), dtype=np.int32)
    for i in range(14):
        y, x = rng.integers(0, _IMAGE_SIZE - 14, 2)
        h, w = rng.integers(5, 14, 2)
        labels[y : y + h, x : x + w] = 101 * (i + 1)
    return labels


@pytest.fixture
def project(tmp_path: Path) -> tuple:
    """A small project folder in the processed_v2 layout; returns (root, config)."""
    config = get_config()
    config["data"].update(patch_size=_PATCH, patch_stride=_STRIDE)
    folds_path = tmp_path / config["data"]["datasets"]["cryonuseg"]["folds_file"]
    folds_path.parent.mkdir(parents=True)
    folds_path.write_text(json.dumps({"folds": [{"fold": 0, "images": _IMAGES}]}))

    arrays_dir = tmp_path / config["data"]["processed_v2_dir"] / "cryonuseg"
    names = [name for split in _IMAGES.values() for name in split]
    for seed, name in enumerate(names):
        labels = _labels(seed)
        arrays = {
            "rgb": _smooth_rgb(seed),
            "instances": labels,
            "sdf": instance_mask_to_sdf(labels, max_distance=20),
            "boundary": instance_mask_to_boundary(labels).astype(np.uint8),
        }
        for array_name, array in arrays.items():
            (arrays_dir / array_name).mkdir(parents=True, exist_ok=True)
            np.save(arrays_dir / array_name / f"{name}.npy", array)
    return tmp_path, config


def _dataset(project: tuple, split: str, input_mode: str = "rgb") -> CryoNuSegDataset:
    root, config = project
    return CryoNuSegDataset(str(root), split, config, channels=_ALL, input_mode=input_mode)


def _sample(dataset: CryoNuSegDataset, seed: int, index: int = 0) -> dict:
    torch.manual_seed(seed)
    return dataset[index]


# ---- samples ----

def test_train_returns_patches_and_eval_returns_whole_images(project) -> None:
    """Train lists every patch of its images; val and test keep whole images."""
    train = _dataset(project, "train")
    assert len(train) == 2 * 2 * 2
    assert train[0]["image"].shape == (3, _PATCH, _PATCH)
    for split in ("val", "test"):
        dataset = _dataset(project, split)
        assert [s["image_name"] for s in (dataset[i] for i in range(len(dataset)))] == _IMAGES[split]
        assert dataset[0]["image"].shape == (3, _IMAGE_SIZE, _IMAGE_SIZE)


def test_eval_rgb_is_the_stored_image(project) -> None:
    """Evaluation input is not augmented."""
    root, config = project
    stored = np.load(root / config["data"]["processed_v2_dir"] / "cryonuseg/rgb/Human_Larynx_01.npy")
    image = _dataset(project, "val")[0]["image"].numpy()
    np.testing.assert_array_equal(image, stored.transpose(2, 0, 1))


def test_missing_array_raises(project) -> None:
    """A missing file is reported when the dataset is built."""
    root, config = project
    (root / config["data"]["processed_v2_dir"] / "cryonuseg/sdf/Human_Skin_02.npy").unlink()
    with pytest.raises(FileNotFoundError, match="Human_Skin_02"):
        _dataset(project, "train")


def test_unknown_input_mode_raises(project) -> None:
    """An unknown input mode is an error, not a default."""
    with pytest.raises(ValueError, match="hessian"):
        _dataset(project, "train", "hessian")


# ---- one path for all input modes ----

@pytest.mark.parametrize("seed", range(6))
def test_rgb_planes_and_targets_are_identical_across_modes(project, seed: int) -> None:
    """With the same random state, only the extra planes differ between modes."""
    reference = _sample(_dataset(project, "train", "rgb"), seed)
    for mode in ("rgb_channels", "rgb_noise"):
        sample = _sample(_dataset(project, "train", mode), seed)
        assert sample["image"].shape[0] == 9
        assert torch.equal(sample["image"][:3], reference["image"]), mode
        for key in ("semantic_mask", "sdf", "boundary", "instance_mask"):
            assert torch.equal(sample[key], reference[key]), (mode, key)


def test_rgb_mode_gets_photometric_augmentation(project) -> None:
    """The RGB baseline is augmented too (defect 2)."""
    dataset = _dataset(project, "train", "rgb")
    values = {round(float(_sample(dataset, seed)["image"].mean()), 6) for seed in range(12)}
    assert len(values) > 6


def test_augmentation_follows_the_global_seed(project) -> None:
    """set_seed makes training samples repeatable; other seeds change them."""
    dataset = _dataset(project, "train", "rgb_noise")
    samples = []
    for seed in (7, 7, 8):
        set_seed(seed)
        samples.append(torch.stack([dataset[0]["image"] for _ in range(3)]))
    assert torch.equal(samples[0], samples[1])
    assert not torch.equal(samples[0], samples[2])


def test_extra_channels_come_from_the_augmented_rgb(project) -> None:
    """In training, Hessian channels equal those of the augmented RGB planes."""
    root, config = project
    config["augmentation"]["geometric"] = {"hflip_prob": 0, "vflip_prob": 0, "rotate90_prob": 0}
    image = _sample(_dataset((root, config), "train", "rgb_channels"), 3)["image"].numpy()
    rgb = image[:3].transpose(1, 2, 0)
    np.testing.assert_array_equal(image[3:].transpose(1, 2, 0), build_six_channels(rgb, config))


@pytest.mark.parametrize("mode", INPUT_MODES)
def test_dataloader_batches(project, mode: str, monkeypatch) -> None:
    """Every mode loads in batches; evaluation loaders yield single whole images."""
    root, config = project
    monkeypatch.chdir(root)
    config = copy.deepcopy(config)
    config["model"].update(input=mode, channels=_ALL)
    config["training"].update(batch_size=4, num_workers=0)
    n_channels = {"rgb": 3, "channels": 6}.get(mode, 9)
    batch = next(iter(build_dataloader(config, "train")))
    assert batch["image"].shape == (4, n_channels, _PATCH, _PATCH)
    batch = next(iter(build_dataloader(config, "val")))
    assert batch["image"].shape == (1, n_channels, _IMAGE_SIZE, _IMAGE_SIZE)


# ---- geometric augmentation ----

@pytest.mark.parametrize("seed", range(8))
def test_input_and_targets_stay_aligned(project, seed: int) -> None:
    """Targets still describe the same nuclei after augmentation."""
    root, config = project
    config["augmentation"]["photometric"].update(
        brightness_contrast_prob=0, gaussian_noise_prob=0, hue_sat_prob=0
    )
    arrays = root / config["data"]["processed_v2_dir"] / "cryonuseg"
    # Encode the labels in the image, so the image itself can be compared.
    for name in _IMAGES["train"]:
        foreground = np.load(arrays / "instances" / f"{name}.npy") > 0
        np.save(arrays / "rgb" / f"{name}.npy", np.dstack([foreground] * 3).astype(np.float32))

    sample = _sample(_dataset((root, config), "train", "rgb"), seed, index=seed % 8)
    instances = sample["instance_mask"].numpy()
    foreground = instances > 0
    assert foreground.any()
    np.testing.assert_array_equal(sample["image"][0].numpy() > 0.5, foreground)
    np.testing.assert_array_equal(sample["semantic_mask"][0].numpy() > 0.5, foreground)
    np.testing.assert_array_equal(sample["sdf"][0].numpy() < 0, foreground)
    # Boundaries of nuclei cut by the patch border differ, so compare inside.
    inner = (slice(1, -1), slice(1, -1))
    np.testing.assert_array_equal(
        sample["boundary"][0].numpy()[inner], instance_mask_to_boundary(instances)[inner]
    )
    assert set(np.unique(instances)) <= {0, *(101 * i for i in range(1, 15))}


def test_all_eight_orientations_occur() -> None:
    """Flips and rotation are independent; a shared seed gives only four."""
    stack = np.arange(32, dtype=np.float32).reshape(4, 4, 2)
    seen = {apply_geometric_to_stack(stack, seed=s).tobytes() for s in range(200)}
    assert len(seen) == 8


# ---- photometric augmentation ----

def test_gaussian_noise_std_is_the_configured_one() -> None:
    """Measured noise std lies in [0.02, 0.05] and spans that range (defect 12)."""
    config = get_config()
    photometric = config["augmentation"]["photometric"]
    assert (photometric["gaussian_noise_std_min"], photometric["gaussian_noise_std_max"]) == (0.02, 0.05)
    photometric.update(brightness_contrast_prob=0, hue_sat_prob=0, gaussian_noise_prob=1)
    gray = np.full((128, 128, 3), 0.5, dtype=np.float32)
    stds = [apply_photometric_to_raw(gray, config, seed=s).std() for s in range(60)]
    assert 0.0198 < min(stds) < 0.025
    assert 0.045 < max(stds) < 0.0505


def test_photometric_without_effect_keeps_every_stored_value() -> None:
    """With all transforms off, the image passes through unchanged."""
    config = get_config()
    config["augmentation"]["photometric"].update(
        brightness_contrast_prob=0, gaussian_noise_prob=0, hue_sat_prob=0
    )
    values = np.repeat((np.arange(256) / 255.0).astype(np.float32)[None, :, None], 3, axis=2)
    np.testing.assert_array_equal(apply_photometric_to_raw(values, config), values)


# ---- channels ----

@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_crop_channels_match_whole_image_channels(sigma: float) -> None:
    """Away from the crop border, channels do not depend on the crop."""
    config = get_config()
    config["features"]["hessian_scales"] = [sigma]
    rgb = _smooth_rgb(0, size=160)
    crop = (slice(20, 140), slice(30, 150))
    margin = int(4 * sigma) + 2  # Gaussian filter radius plus the Ch2 neighbourhood
    inner = (slice(margin, -margin), slice(margin, -margin))
    whole = build_six_channels(rgb, config)[crop][inner]
    np.testing.assert_allclose(build_six_channels(rgb[crop], config)[inner], whole, atol=1e-5)


def test_channel_1_has_a_fixed_scale() -> None:
    """Ch1 is the inverted grayscale itself, not stretched to the image range."""
    gray = np.full((8, 8, 3), 0.4, dtype=np.float32)
    gray[0, 0] = 0.6
    ch1 = build_channel_1(gray)
    np.testing.assert_allclose([ch1[0, 0], ch1[5, 5]], [0.4, 0.6], atol=1e-6)


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_channel_2_is_unaffected_by_the_channel_1_scale(sigma: float) -> None:
    """Min-max scaling of the grayscale image leaves the local maxima unchanged."""
    from src.data.preprocessing import apply_gaussian_smoothing
    from src.features.channel_builder import build_channel_2
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components

    config = get_config()
    config["features"]["hessian_scales"] = [sigma]
    rgb = _smooth_rgb(1)
    nucleus = extract_nucleus_channel(rgb)
    lambdas = compute_eigenvalues(*compute_hessian_components(nucleus, sigma=sigma))
    old = build_channel_2(
        *lambdas, apply_gaussian_smoothing(normalize_to_unit_range(nucleus), sigma)
    )
    new = build_six_channels(rgb, config, channels=[1])[..., 0]
    assert old.sum() > 0
    np.testing.assert_array_equal(new, old)


def test_grayscale_weights_come_from_the_config() -> None:
    """Changing the weights changes Ch1; weights must sum to 1 (defect 6)."""
    config = get_config()
    rgb = _smooth_rgb(2)
    default = build_six_channels(rgb, config, channels=[0])[..., 0]
    np.testing.assert_allclose(default, 1 - rgb @ np.float32([0.2, 0.1, 0.7]), atol=1e-6)

    config["preprocessing"].update(red_weight=1.0, green_weight=0.0, blue_weight=0.0)
    np.testing.assert_allclose(
        build_six_channels(rgb, config, channels=[0])[..., 0], 1 - rgb[..., 0], atol=1e-6
    )
    config["preprocessing"]["blue_weight"] = 0.5
    with pytest.raises(ValueError, match="sum to 1"):
        build_six_channels(rgb, config, channels=[0])


def test_magnitude_gate_is_off_by_default() -> None:
    """The gate is disabled for training and evaluation alike (defect 3)."""
    assert get_config()["features"]["magnitude_gate"] is False


# ---- rgb_noise ----

def test_noise_channels_are_repeatable_in_evaluation(project) -> None:
    """Evaluation noise depends on the image name only, not on the random state."""
    first = _sample(_dataset(project, "val", "rgb_noise"), seed=0)["image"]
    second = _sample(_dataset(project, "val", "rgb_noise"), seed=1)["image"]
    other = _sample(_dataset(project, "test", "rgb_noise"), seed=0)["image"]
    assert torch.equal(first, second)
    assert not torch.equal(first[3:], other[3:])


def test_noise_seed_is_stable_across_processes() -> None:
    """The name hash is a fixed value, unlike Python hash()."""
    import hashlib

    from src.features.input_builder import stable_name_seed

    digest = hashlib.sha256(b"Human_Skin_01").hexdigest()
    assert stable_name_seed("Human_Skin_01") == int(digest[:16], 16)


def test_noise_channels_vary_in_training(project) -> None:
    """Each time a training sample is loaded it gets new noise."""
    dataset = _dataset(project, "train", "rgb_noise")
    torch.manual_seed(0)
    assert not torch.equal(dataset[0]["image"][3:], dataset[0]["image"][3:])


def test_noise_channels_do_not_depend_on_image_content() -> None:
    """Two different images with the same noise seed get the same extra channels."""
    config = get_config()
    a, b = (build_input(_smooth_rgb(s), "rgb_noise", _ALL, config, noise_seed=5) for s in (0, 1))
    assert not np.array_equal(a[..., :3], b[..., :3])
    np.testing.assert_array_equal(a[..., 3:], b[..., 3:])
    noise = make_noise_image((_IMAGE_SIZE, _IMAGE_SIZE), 5, config)
    np.testing.assert_array_equal(a[..., 3:], build_six_channels(noise, config))
    with pytest.raises(ValueError, match="noise_seed"):
        build_input(_smooth_rgb(0), "rgb_noise", _ALL, config)
