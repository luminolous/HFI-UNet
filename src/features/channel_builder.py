"""High-level orchestrator for building the 6-channel Hessian input tensor.

This module composes all low-level feature functions into a single
build_six_channels() call. Individual channel builders are also exposed
for EDA, debugging, and paper figure generation.

Channel layout:
    Ch1 - Original H&E (normalized inverted blue-weighted grayscale)
    Ch2 - Local Maxima Map (nucleus centroid candidates)
    Ch3 - Saddle Point Map (touching boundary candidates - most novel)
    Ch4 - Hessian Determinant (topological character per pixel)
    Ch5 - Classical SDF Approximation (level set initialization)
    Ch6 - Eigenvalue Ratio (blobiness measure)
"""

import numpy as np

from src.data.preprocessing import (
    apply_gaussian_smoothing,
    extract_nucleus_channel,
    normalize_to_unit_range,
)
from src.features.eigenvalues import compute_eigenvalues
from src.features.hessian import compute_hessian_components
from src.features.morse_points import detect_local_maxima, detect_saddle_points
from src.features.sdf_approximation import (
    compute_eigenvalue_ratio,
    compute_hessian_determinant,
    compute_sdf_approximation,
)

__all__ = [
    "build_six_channels",
    "build_channel_1",
    "build_channel_2",
    "build_channel_3",
    "build_channel_4",
    "build_channel_5",
    "build_channel_6",
]


def build_channel_1(image: np.ndarray) -> np.ndarray:
    """Build Ch1: normalized inverted blue-weighted grayscale from H&E image.

    If image is already 2D (grayscale), normalizes it directly.
    If image is 3-channel (H, W, 3), extracts the nucleus channel first.

    Args:
        image: Input array, either (H, W, 3) RGB or (H, W) grayscale,
               float32 in [0, 1] or uint8 in [0, 255].

    Returns:
        Float32 array with shape (H, W) and values in [0, 1].
    """
    if image.ndim == 3:
        ch1 = extract_nucleus_channel(image)
    else:
        ch1 = image.astype(np.float32)
    return normalize_to_unit_range(ch1)


def build_channel_2(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    image: np.ndarray,
    neighborhood: int = 3,
    threshold: float = 0.0,
) -> np.ndarray:
    """Build Ch2: local maxima map (nucleus centroid candidates).

    Calls detect_local_maxima internally.

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        image: Grayscale intensity image used for regional maximum detection,
               shape (H, W).
        neighborhood: Side length of the square neighborhood for detection.
        threshold: Eigenvalue threshold; both must be strictly below this.

    Returns:
        Float32 array with shape (H, W), values in {0.0, 1.0}.
    """
    return detect_local_maxima(
        lambda_1, lambda_2, image, neighborhood=neighborhood, threshold=threshold
    )


def build_channel_3(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    soft: bool = True,
) -> np.ndarray:
    """Build Ch3: saddle point map (touching boundary candidates).

    Calls detect_saddle_points internally. In soft mode returns the
    continuous saddle strength |lambda_1 * lambda_2|, normalized to [0, 1].

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        soft: If True, returns normalized continuous saddle strength.

    Returns:
        Float32 array with shape (H, W), values in [0, 1].
    """
    raw = detect_saddle_points(lambda_1, lambda_2, soft=soft)
    return normalize_to_unit_range(raw)


def build_channel_4(
    lambda_1: np.ndarray, lambda_2: np.ndarray
) -> np.ndarray:
    """Build Ch4: normalized Hessian determinant.

    Calls compute_hessian_determinant internally, then normalizes to [0, 1].

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).

    Returns:
        Float32 array with shape (H, W), values in [0, 1].
    """
    det = compute_hessian_determinant(lambda_1, lambda_2)
    return normalize_to_unit_range(det)


def build_channel_5(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Build Ch5: normalized classical SDF approximation.

    Calls compute_sdf_approximation internally, then normalizes to [0, 1].

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        scale: Scaling factor for the tanh computation.

    Returns:
        Float32 array with shape (H, W), values in [0, 1].
    """
    sdf_approx = compute_sdf_approximation(lambda_1, lambda_2, scale=scale)
    return normalize_to_unit_range(sdf_approx)


def build_channel_6(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Build Ch6: eigenvalue ratio (blobiness measure).

    Calls compute_eigenvalue_ratio internally. Already in [0, 1] by definition.

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        epsilon: Stability constant for division.

    Returns:
        Float32 array with shape (H, W), values in [0, 1].
    """
    return compute_eigenvalue_ratio(lambda_1, lambda_2, epsilon=epsilon)


def build_six_channels(image: np.ndarray, config: dict = None) -> np.ndarray:
    """Build the complete 6-channel Hessian input tensor from a raw H&E image.

    This high-level function composes all low-level feature functions.
    It does NOT duplicate any logic from the individual channel builders.

    Pipeline:
        1. Extract nucleus channel (Ch1 base)
        2. Apply Gaussian smoothing
        3. Compute Hessian components (Ixx, Ixy, Iyy)
        4. Compute eigenvalues (lambda_1, lambda_2)
        5. Build each of the 6 channels via individual build_channel_* functions
        6. Stack into (H, W, 6) tensor

    Args:
        image: Input image, shape (H, W, 3) RGB or (H, W) grayscale.
               Float32 in [0, 1] or uint8 in [0, 255].
        config: Optional configuration dict. Reads from the "features"
                and "preprocessing" sections. Uses defaults if None.

    Returns:
        Float32 array with shape (H, W, 6). All channels normalized to [0, 1].
    """
    if config is None:
        config = {}

    feat_cfg = config.get("features", {})
    pre_cfg = config.get("preprocessing", {})

    sigma = feat_cfg.get("hessian_sigma", pre_cfg.get("gaussian_sigma", 1.0))
    neighborhood = feat_cfg.get("local_maxima_neighborhood", 3)
    eig_threshold = feat_cfg.get("eigenvalue_threshold", 0.0)
    sdf_scale = feat_cfg.get("sdf_approx_scale", 1.0)
    epsilon = feat_cfg.get("eigenvalue_ratio_epsilon", 1e-6)
    soft_saddle = feat_cfg.get("saddle_soft", True)
    hessian_method = feat_cfg.get("hessian_derivative_method", "gaussian")

    # Step 1: nucleus channel extraction
    if image.ndim == 3:
        nucleus_ch = extract_nucleus_channel(image)
    else:
        nucleus_ch = image.astype(np.float32)

    ch1 = normalize_to_unit_range(nucleus_ch)

    # Step 2+3: Hessian components.
    # Gaussian method: fuses smoothing + differentiation in one pass (recommended).
    # Sobel method: pre-smooth separately, then apply Sobel-of-Sobel.
    if hessian_method == "gaussian":
        Ixx, Ixy, Iyy = compute_hessian_components(nucleus_ch, sigma=sigma, method="gaussian")
        smoothed = apply_gaussian_smoothing(ch1, sigma=sigma)  # still needed for local maxima
    else:
        smoothed = apply_gaussian_smoothing(ch1, sigma=sigma)
        Ixx, Ixy, Iyy = compute_hessian_components(smoothed, sigma=0.0, method="sobel")

    # Step 4: eigenvalues
    lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    # Step 5: build each channel via individual builders (no logic duplication)
    ch1_out = ch1
    ch2_out = build_channel_2(lambda_1, lambda_2, smoothed, neighborhood, eig_threshold)
    ch3_out = build_channel_3(lambda_1, lambda_2, soft=soft_saddle)
    ch4_out = build_channel_4(lambda_1, lambda_2)
    ch5_out = build_channel_5(lambda_1, lambda_2, scale=sdf_scale)
    ch6_out = build_channel_6(lambda_1, lambda_2, epsilon=epsilon)

    # Step 6: stack to (H, W, 6)
    return np.stack([ch1_out, ch2_out, ch3_out, ch4_out, ch5_out, ch6_out], axis=-1)
