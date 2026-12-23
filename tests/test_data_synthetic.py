"""Category B smoke tests for the data module using synthetic data."""

import numpy as np
import pytest


def make_circular_mask(size: int = 64, radius: int = 15) -> np.ndarray:
    """Create a binary circular mask centered in a square image."""
    y, x = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    mask = ((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2).astype(np.uint8)
    return mask


def make_two_instance_mask(size: int = 64, radius: int = 10) -> np.ndarray:
    """Create an instance mask with two non-overlapping circles."""
    mask = np.zeros((size, size), dtype=np.int32)
    y, x = np.ogrid[:size, :size]
    cx1, cy1 = size // 3, size // 2
    cx2, cy2 = 2 * size // 3, size // 2
    mask[((x - cx1) ** 2 + (y - cy1) ** 2 <= radius ** 2)] = 1
    mask[((x - cx2) ** 2 + (y - cy2) ** 2 <= radius ** 2)] = 2
    return mask


# ---- preprocessing tests ----

def test_extract_nucleus_channel_shape(synthetic_image):
    """extract_nucleus_channel returns 2D float32 array."""
    from src.data.preprocessing import extract_nucleus_channel

    result = extract_nucleus_channel(synthetic_image)
    assert result.shape == (64, 64)
    assert result.dtype == np.float32


def test_extract_nucleus_channel_range(synthetic_image):
    """extract_nucleus_channel output is in [0, 1]."""
    from src.data.preprocessing import extract_nucleus_channel

    result = extract_nucleus_channel(synthetic_image)
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_extract_nucleus_channel_invalid_input():
    """extract_nucleus_channel raises ValueError for non-3-channel input."""
    from src.data.preprocessing import extract_nucleus_channel

    with pytest.raises(ValueError):
        extract_nucleus_channel(np.zeros((64, 64)))


def test_apply_gaussian_smoothing_shape(synthetic_grayscale):
    """apply_gaussian_smoothing preserves shape."""
    from src.data.preprocessing import apply_gaussian_smoothing

    result = apply_gaussian_smoothing(synthetic_grayscale, sigma=1.0)
    assert result.shape == synthetic_grayscale.shape
    assert result.dtype == np.float32


def test_normalize_to_unit_range():
    """normalize_to_unit_range maps to [0, 1]."""
    from src.data.preprocessing import normalize_to_unit_range

    arr = np.array([[0.0, 5.0], [10.0, 15.0]], dtype=np.float32)
    result = normalize_to_unit_range(arr)
    assert abs(result.min()) < 1e-6
    assert abs(result.max() - 1.0) < 1e-6


def test_normalize_constant_array():
    """normalize_to_unit_range returns zeros for a constant array."""
    from src.data.preprocessing import normalize_to_unit_range

    arr = np.full((4, 4), 3.0, dtype=np.float32)
    result = normalize_to_unit_range(arr)
    np.testing.assert_array_equal(result, np.zeros((4, 4), dtype=np.float32))


def test_extract_patches_count():
    """extract_patches returns correct number of patches."""
    from src.data.preprocessing import extract_patches

    image = np.zeros((64, 64))
    patches = extract_patches(image, patch_size=32, stride=16)
    assert len(patches) > 0
    for p in patches:
        assert p.shape == (32, 32)


# ---- SDF generation tests ----

def test_mask_to_sdf_sign():
    """mask_to_sdf returns negative inside foreground, positive outside."""
    from src.data.sdf_generation import mask_to_sdf

    mask = make_circular_mask(size=64, radius=15)
    sdf = mask_to_sdf(mask)
    assert sdf.dtype == np.float32
    inside = sdf[32, 32]
    outside = sdf[0, 0]
    assert inside < 0, f"Expected negative inside, got {inside}"
    assert outside > 0, f"Expected positive outside, got {outside}"


def test_mask_to_sdf_range():
    """mask_to_sdf output is in [-1, 1]."""
    from src.data.sdf_generation import mask_to_sdf

    mask = make_circular_mask(size=64, radius=15)
    sdf = mask_to_sdf(mask)
    assert sdf.min() >= -1.0 - 1e-6
    assert sdf.max() <= 1.0 + 1e-6


def test_mask_to_sdf_zero_crossing():
    """mask_to_sdf has near-zero values at the boundary."""
    from src.data.sdf_generation import mask_to_sdf

    mask = make_circular_mask(size=64, radius=15)
    sdf = mask_to_sdf(mask)
    cy, cx = 32, 32
    r = 15
    boundary_val = sdf[cy, cx + r]
    assert abs(boundary_val) < 0.15, (
        f"Expected near-zero at boundary, got {boundary_val}"
    )


def test_instance_mask_to_sdf_shape():
    """instance_mask_to_sdf returns correct shape."""
    from src.data.sdf_generation import instance_mask_to_sdf

    mask = make_two_instance_mask(size=64, radius=10)
    sdf = instance_mask_to_sdf(mask)
    assert sdf.shape == (64, 64)
    assert sdf.dtype == np.float32


def test_instance_mask_to_sdf_range():
    """instance_mask_to_sdf output is in [-1, 1]."""
    from src.data.sdf_generation import instance_mask_to_sdf

    mask = make_two_instance_mask(size=64, radius=10)
    sdf = instance_mask_to_sdf(mask)
    assert sdf.min() >= -1.0 - 1e-6
    assert sdf.max() <= 1.0 + 1e-6


def test_mask_to_boundary_shape():
    """mask_to_boundary returns 2D float32 array."""
    from src.data.sdf_generation import mask_to_boundary

    mask = make_circular_mask(size=64, radius=15)
    boundary = mask_to_boundary(mask)
    assert boundary.shape == (64, 64)
    assert boundary.dtype == np.float32


def test_mask_to_boundary_values():
    """mask_to_boundary contains 1.0 at boundary, 0.0 at interior/exterior."""
    from src.data.sdf_generation import mask_to_boundary

    mask = make_circular_mask(size=64, radius=15)
    boundary = mask_to_boundary(mask)
    assert boundary.sum() > 0, "Expected non-empty boundary"
    assert boundary[32, 32] == 0.0, "Expected 0 at circle center (interior)"
    assert boundary[0, 0] == 0.0, "Expected 0 at corner (exterior)"


def make_two_touching_blocks(size: int = 64) -> np.ndarray:
    """Two rectangles sharing a vertical seam at the center column."""
    mask = np.zeros((size, size), dtype=np.int32)
    mid = size // 2
    mask[10 : size - 10, 10:mid] = 1          # left block
    mask[10 : size - 10, mid : size - 10] = 2  # right block (touches at col mid)
    return mask


def test_instance_mask_to_boundary_preserves_seam():
    """instance_mask_to_boundary marks the seam between touching instances."""
    from src.data.sdf_generation import instance_mask_to_boundary, mask_to_boundary

    mask = make_two_touching_blocks(size=64)
    mid = 32
    inst_b = instance_mask_to_boundary(mask)
    sem_b = mask_to_boundary((mask > 0).astype(np.uint8))

    # The shared seam (columns mid-1 and mid) must be boundary in the
    # instance-aware version but absent in the semantic version.
    seam_rows = slice(15, 64 - 15)
    assert inst_b[seam_rows, mid - 1].sum() > 0, "Expected seam on left block edge"
    assert inst_b[seam_rows, mid].sum() > 0, "Expected seam on right block edge"
    assert sem_b[seam_rows, mid - 1].sum() == 0, "Semantic version should miss seam"
    assert inst_b.dtype == np.float32


def test_instance_mask_to_sdf_fixed_distance():
    """Fixed max_distance keeps output in [-1, 1] and negative inside nuclei."""
    from src.data.sdf_generation import instance_mask_to_sdf

    mask = make_two_instance_mask(size=64, radius=10)
    sdf = instance_mask_to_sdf(mask, max_distance=20)
    assert sdf.min() >= -1.0 - 1e-6
    assert sdf.max() <= 1.0 + 1e-6
    # Center of the first nucleus is interior -> negative SDF.
    assert sdf[32, 64 // 3] < 0.0


def test_instance_mask_to_sdf_fixed_vs_perimage_scale():
    """Fixed-distance scaling differs from per-image scaling for small nuclei."""
    from src.data.sdf_generation import instance_mask_to_sdf

    mask = make_two_instance_mask(size=64, radius=10)
    per_image = instance_mask_to_sdf(mask)              # reaches +-1 somewhere
    fixed = instance_mask_to_sdf(mask, max_distance=200)  # never saturates
    assert abs(per_image).max() > abs(fixed).max()


# ---- augmentation tests ----

def test_geometric_transform_preserves_shapes(synthetic_image):
    """Geometric transform produces consistent output shapes across channels."""
    from src.data.augmentation import get_geometric_transform
    from src.data.preprocessing import extract_nucleus_channel

    ch1 = extract_nucleus_channel(synthetic_image)
    fake_ch = np.random.rand(64, 64).astype(np.float32)
    sdf = np.random.rand(64, 64).astype(np.float32)

    transform = get_geometric_transform()
    result = transform(
        image=ch1,
        ch2=fake_ch,
        ch3=fake_ch,
        ch4=fake_ch,
        ch5=fake_ch,
        ch6=fake_ch,
        sdf=sdf,
    )
    assert result["image"].shape == ch1.shape
    assert result["ch2"].shape == ch1.shape
    assert result["sdf"].shape == sdf.shape


def test_photometric_augmentation_output_range(synthetic_image):
    """apply_photometric_to_raw returns float32 in [0, 1]."""
    from src.data.augmentation import apply_photometric_to_raw

    result = apply_photometric_to_raw(synthetic_image)
    assert result.dtype == np.float32
    assert result.min() >= 0.0 - 1e-6
    assert result.max() <= 1.0 + 1e-6
    assert result.shape == synthetic_image.shape


# ---- dataset tests ----

def test_dataset_synthetic_mode_len():
    """CryoNuSegDataset in synthetic_mode has correct length."""
    from src.data.dataset import CryoNuSegDataset

    ds = CryoNuSegDataset(
        root=".", split="train", config={}, synthetic_mode=True, synthetic_count=5
    )
    assert len(ds) == 5


def test_dataset_synthetic_mode_sample_keys():
    """CryoNuSegDataset synthetic sample has all required keys."""
    from src.data.dataset import CryoNuSegDataset

    ds = CryoNuSegDataset(
        root=".", split="train", config={}, synthetic_mode=True
    )
    sample = ds[0]
    for key in ["image", "semantic_mask", "sdf", "boundary", "instance_mask"]:
        assert key in sample, f"Missing key: {key}"


def test_dataset_synthetic_mode_shapes():
    """CryoNuSegDataset synthetic sample has correct tensor shapes."""
    import torch

    from src.data.dataset import CryoNuSegDataset

    ds = CryoNuSegDataset(
        root=".", split="train", config={}, synthetic_mode=True, synthetic_size=64
    )
    sample = ds[0]
    assert sample["image"].shape == (6, 64, 64)
    assert sample["semantic_mask"].shape == (1, 64, 64)
    assert sample["sdf"].shape == (1, 64, 64)
    assert sample["boundary"].shape == (1, 64, 64)
    assert sample["instance_mask"].shape == (64, 64)
    assert sample["image"].dtype == torch.float32
    assert sample["instance_mask"].dtype == torch.int64


def test_dataset_real_mode_raises_without_data():
    """CryoNuSegDataset raises FileNotFoundError when data is absent."""
    from src.data.dataset import CryoNuSegDataset
    from src.utils.config_loader import get_config

    with pytest.raises(FileNotFoundError):
        CryoNuSegDataset(root="/nonexistent/path", split="train", config=get_config())
