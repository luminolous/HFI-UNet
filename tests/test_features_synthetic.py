"""Category B smoke tests for the features module using synthetic data."""

import numpy as np
import pytest


def make_gaussian_blob(size: int = 64, sigma: float = 8.0) -> np.ndarray:
    """Create a synthetic 2D Gaussian blob centered in the image."""
    y, x = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    blob = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    return blob.astype(np.float32)


def make_two_blob_image(size: int = 64, sigma: float = 6.0) -> np.ndarray:
    """Create a synthetic image with two adjacent Gaussian blobs."""
    y, x = np.ogrid[:size, :size]
    cx1, cy1 = size // 3, size // 2
    cx2, cy2 = 2 * size // 3, size // 2
    blob1 = np.exp(-((x - cx1) ** 2 + (y - cy1) ** 2) / (2 * sigma ** 2))
    blob2 = np.exp(-((x - cx2) ** 2 + (y - cy2) ** 2) / (2 * sigma ** 2))
    return (blob1 + blob2).astype(np.float32)


# ---- hessian.py tests ----

def test_hessian_components_shapes(synthetic_grayscale):
    """compute_hessian_components returns three (H, W) float32 arrays."""
    from src.features.hessian import compute_hessian_components

    Ixx, Ixy, Iyy = compute_hessian_components(synthetic_grayscale, sigma=1.0)
    h, w = synthetic_grayscale.shape
    assert Ixx.shape == (h, w)
    assert Ixy.shape == (h, w)
    assert Iyy.shape == (h, w)
    assert Ixx.dtype == np.float32
    assert Ixy.dtype == np.float32
    assert Iyy.dtype == np.float32


def test_hessian_components_invalid_input():
    """compute_hessian_components raises ValueError for non-2D input."""
    from src.features.hessian import compute_hessian_components

    with pytest.raises(ValueError):
        compute_hessian_components(np.zeros((64, 64, 3)))


# ---- eigenvalues.py tests ----

def test_eigenvalues_ordering():
    """compute_eigenvalues returns lambda_1 >= lambda_2 element-wise."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components

    blob = make_gaussian_blob(size=64)
    Ixx, Ixy, Iyy = compute_hessian_components(blob, sigma=1.0)
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    assert np.all(lambda_1 >= lambda_2 - 1e-5), (
        "lambda_1 must be >= lambda_2 at every pixel"
    )


def test_eigenvalues_shape():
    """compute_eigenvalues output shapes match input."""
    from src.features.eigenvalues import compute_eigenvalues

    Ixx = np.random.randn(64, 64).astype(np.float32)
    Ixy = np.random.randn(64, 64).astype(np.float32)
    Iyy = np.random.randn(64, 64).astype(np.float32)
    l1, l2 = compute_eigenvalues(Ixx, Ixy, Iyy)
    assert l1.shape == (64, 64)
    assert l2.shape == (64, 64)
    assert l1.dtype == np.float32


def test_eigenvalues_on_known_blob():
    """Both eigenvalues are negative at the center of a Gaussian blob."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components

    blob = make_gaussian_blob(size=64, sigma=8.0)
    Ixx, Ixy, Iyy = compute_hessian_components(blob, sigma=1.0)
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    cy, cx = 32, 32
    assert lambda_1[cy, cx] < 0, (
        f"Expected lambda_1 < 0 at blob center, got {lambda_1[cy, cx]}"
    )
    assert lambda_2[cy, cx] < 0, (
        f"Expected lambda_2 < 0 at blob center, got {lambda_2[cy, cx]}"
    )


# ---- morse_points.py tests ----

def test_local_maxima_detection():
    """detect_local_maxima finds the center of a single Gaussian blob."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components
    from src.features.morse_points import detect_local_maxima

    blob = make_gaussian_blob(size=64, sigma=8.0)
    Ixx, Ixy, Iyy = compute_hessian_components(blob, sigma=1.0)
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    maxima_map = detect_local_maxima(
        lambda_1, lambda_2, blob, neighborhood=5, threshold=0.0
    )

    assert maxima_map.dtype == np.float32
    assert maxima_map.shape == blob.shape
    assert maxima_map.sum() > 0, "Expected at least one detected maximum"

    # The blob center region should contain at least one detected maximum
    cy, cx = 32, 32
    region = maxima_map[cy - 5 : cy + 6, cx - 5 : cx + 6]
    assert region.sum() > 0, "Expected maximum near blob center"


def test_local_maxima_no_plateau_flood():
    """A flat plateau must not be flagged as all-maxima (strict comparison)."""
    from src.features.morse_points import detect_local_maxima

    # Constant concave eigenvalues + perfectly flat image: with a strict
    # regional-max test, no pixel is greater than its neighbors, so none
    # should be detected (the old image >= max bug flagged the whole plane).
    flat = np.ones((32, 32), dtype=np.float32)
    lam1 = np.full((32, 32), -1.0, dtype=np.float32)
    lam2 = np.full((32, 32), -1.0, dtype=np.float32)
    maxima = detect_local_maxima(lam1, lam2, flat, neighborhood=3, threshold=0.0)
    assert maxima.sum() == 0, "Flat plateau should yield no strict local maxima"


def test_saddle_point_detection():
    """detect_saddle_points finds saddle between two adjacent blobs."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components
    from src.features.morse_points import detect_saddle_points

    two_blobs = make_two_blob_image(size=64, sigma=6.0)
    Ixx, Ixy, Iyy = compute_hessian_components(two_blobs, sigma=1.0)
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    saddle_map = detect_saddle_points(lambda_1, lambda_2, soft=True)

    assert saddle_map.dtype == np.float32
    assert saddle_map.shape == two_blobs.shape
    assert saddle_map.sum() > 0, "Expected non-zero saddle map for two-blob image"

    # Saddle should be near the midpoint between the two blobs
    cy = 32
    midx = 32
    region = saddle_map[cy - 8 : cy + 9, midx - 8 : midx + 9]
    assert region.sum() > 0, "Expected saddle point near midpoint between blobs"


def test_saddle_binary_mode():
    """detect_saddle_points in binary mode returns only 0.0 and 1.0."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components
    from src.features.morse_points import detect_saddle_points

    two_blobs = make_two_blob_image(size=64, sigma=6.0)
    Ixx, Ixy, Iyy = compute_hessian_components(two_blobs, sigma=1.0)
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    saddle_binary = detect_saddle_points(lambda_1, lambda_2, soft=False)
    unique_vals = np.unique(saddle_binary)
    for v in unique_vals:
        assert v in (0.0, 1.0), f"Expected only 0.0 or 1.0, found {v}"


# ---- sdf_approximation.py tests ----

def test_hessian_determinant_shape():
    """compute_hessian_determinant returns (H, W) float32."""
    from src.features.sdf_approximation import compute_hessian_determinant

    l1 = np.random.randn(64, 64).astype(np.float32)
    l2 = np.random.randn(64, 64).astype(np.float32)
    det = compute_hessian_determinant(l1, l2)
    assert det.shape == (64, 64)
    assert det.dtype == np.float32


def test_sdf_approximation_range():
    """compute_sdf_approximation output is within (-1, 1) (from tanh)."""
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components
    from src.features.sdf_approximation import compute_sdf_approximation

    blob = make_gaussian_blob(size=64)
    Ixx, Ixy, Iyy = compute_hessian_components(blob, sigma=1.0)
    l1, l2 = compute_eigenvalues(Ixx, Ixy, Iyy)
    sdf_approx = compute_sdf_approximation(l1, l2, scale=1.0)
    assert sdf_approx.min() > -1.0 - 1e-6
    assert sdf_approx.max() < 1.0 + 1e-6


def test_eigenvalue_ratio_range():
    """compute_eigenvalue_ratio output is in [0, 1]."""
    from src.features.sdf_approximation import compute_eigenvalue_ratio

    l1 = np.random.randn(64, 64).astype(np.float32)
    l2 = np.random.randn(64, 64).astype(np.float32)
    ratio = compute_eigenvalue_ratio(l1, l2, epsilon=1e-6)
    assert ratio.min() >= 0.0 - 1e-6
    assert ratio.max() <= 1.0 + 1e-6


# ---- channel_builder.py tests ----

def test_build_six_channels_shape(synthetic_grayscale):
    """build_six_channels returns (H, W, 6) float32 array."""
    from src.features.channel_builder import build_six_channels

    result = build_six_channels(synthetic_grayscale)
    h, w = synthetic_grayscale.shape
    assert result.shape == (h, w, 6), f"Expected ({h}, {w}, 6), got {result.shape}"
    assert result.dtype == np.float32


def test_build_six_channels_value_range(synthetic_grayscale):
    """All channels in build_six_channels output are in [0, 1]."""
    from src.features.channel_builder import build_six_channels

    result = build_six_channels(synthetic_grayscale)
    assert result.min() >= 0.0 - 1e-5, f"Min value {result.min()} below 0"
    assert result.max() <= 1.0 + 1e-5, f"Max value {result.max()} above 1"


def test_build_six_channels_from_rgb(synthetic_image):
    """build_six_channels accepts (H, W, 3) RGB input."""
    from src.features.channel_builder import build_six_channels

    result = build_six_channels(synthetic_image)
    assert result.shape == (64, 64, 6)


def test_build_six_channels_with_config(synthetic_grayscale):
    """build_six_channels respects config parameters."""
    from src.features.channel_builder import build_six_channels

    config = {"features": {"hessian_sigma": 2.0, "saddle_soft": True}}
    result = build_six_channels(synthetic_grayscale, config=config)
    assert result.shape == (64, 64, 6)


def test_composable_api_imports():
    """All low-level functions are importable directly from src.features."""
    from src.features import (
        build_channel_1,
        build_channel_2,
        build_channel_3,
        build_channel_4,
        build_channel_5,
        build_channel_6,
        build_six_channels,
        compute_eigenvalue_ratio,
        compute_eigenvalues,
        compute_hessian_components,
        compute_hessian_determinant,
        compute_sdf_approximation,
        detect_local_maxima,
        detect_saddle_points,
    )
    for fn in [
        build_channel_1, build_channel_2, build_channel_3,
        build_channel_4, build_channel_5, build_channel_6,
        build_six_channels, compute_eigenvalue_ratio,
        compute_eigenvalues, compute_hessian_components,
        compute_hessian_determinant, compute_sdf_approximation,
        detect_local_maxima, detect_saddle_points,
    ]:
        assert callable(fn)


def test_individual_channel_builders_callable(synthetic_grayscale):
    """Each build_channel_* function executes independently."""
    from src.features.channel_builder import (
        build_channel_1,
        build_channel_2,
        build_channel_3,
        build_channel_4,
        build_channel_5,
        build_channel_6,
    )
    from src.features.eigenvalues import compute_eigenvalues
    from src.features.hessian import compute_hessian_components

    Ixx, Ixy, Iyy = compute_hessian_components(synthetic_grayscale, sigma=1.0)
    l1, l2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    ch1 = build_channel_1(synthetic_grayscale)
    ch2 = build_channel_2(l1, l2, synthetic_grayscale)
    ch3 = build_channel_3(l1, l2)
    ch4 = build_channel_4(l1, l2)
    ch5 = build_channel_5(l1, l2)
    ch6 = build_channel_6(l1, l2)

    for i, ch in enumerate([ch1, ch2, ch3, ch4, ch5, ch6], start=1):
        assert ch.shape == synthetic_grayscale.shape, f"Ch{i} shape mismatch"
        assert ch.dtype == np.float32, f"Ch{i} dtype is not float32"
