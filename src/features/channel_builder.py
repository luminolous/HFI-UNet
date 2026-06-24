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
from src.features.sdf_approximation import compute_eigenvalue_ratio


# ---------------------------------------------------------------------------
# Scale-invariant channel normalization (replaces per-patch min-max).
#
# Per-patch min-max scaling was a bug: it mapped each patch's own [min, max]
# to [0, 1], so (a) the meaningful zero-crossing of the determinant / SDF
# approximation landed at a different value in every patch, destroying the
# topological sign signal, and (b) the same physical curvature produced
# different channel values across patches and between train (recomputed
# on-the-fly) and val/test (precomputed). Both effects specifically degraded
# the Hessian channels the proposed method relies on.
#
# The fix normalizes each eigenvalue-derived channel by the local curvature
# energy (lambda_1^2 + lambda_2^2). This is parameter-free, intensity-scale
# invariant, deterministic, and keeps a FIXED, physically meaningful zero
# point identical across all patches. It mirrors the ratio structure already
# used by Ch6 (eigenvalue ratio), giving all eigenvalue channels a coherent,
# comparable [0, 1] scale.
# ---------------------------------------------------------------------------

_RATIO_EPS = 1e-6


def _curvature_energy(lambda_1: np.ndarray, lambda_2: np.ndarray) -> tuple:
    """Return (l1, l2, denom) as float64 with denom = l1^2 + l2^2 + eps."""
    l1 = lambda_1.astype(np.float64)
    l2 = lambda_2.astype(np.float64)
    denom = l1 * l1 + l2 * l2 + _RATIO_EPS
    return l1, l2, denom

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

    Saddle pixels have eigenvalues of opposite sign. In soft mode the channel
    is the scale-invariant saddle strength 2*|l1*l2| / (l1^2 + l2^2) where the
    signs differ (0 elsewhere). A perfect saddle (l1 = -l2) maps to 1.0, a pure
    blob/flat region to 0.0. This is intensity-scale invariant and consistent
    across patches, unlike the old per-patch min-max which made the same
    physical saddle strength map to different values in different patches.

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        soft: If True, returns the continuous scale-invariant saddle strength.
              If False, returns a binary {0, 1} saddle mask.

    Returns:
        Float32 array with shape (H, W), values in [0, 1].
    """
    if not soft:
        return detect_saddle_points(lambda_1, lambda_2, soft=False)

    l1, l2, denom = _curvature_energy(lambda_1, lambda_2)
    signs_differ = (l1 * l2) < 0.0
    strength = 2.0 * np.abs(l1 * l2) / denom
    out = np.where(signs_differ, strength, 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_channel_4(
    lambda_1: np.ndarray, lambda_2: np.ndarray
) -> np.ndarray:
    """Build Ch4: scale-invariant Hessian determinant character.

    Defined as 0.5 + (l1*l2) / (l1^2 + l2^2). The sign of det(H) is the
    topological signal (negative = saddle/boundary, positive = blob/flat), so
    the channel keeps a FIXED zero point: det = 0 maps to 0.5 in every patch.
    Strong blob -> toward 1.0, strong saddle -> toward 0.0. This replaces the
    old per-patch min-max, which scrambled the location of det = 0 from patch
    to patch and so destroyed the sign signal the network needs.

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).

    Returns:
        Float32 array with shape (H, W), values in [0, 1] (0.5 = det zero).
    """
    l1, l2, denom = _curvature_energy(lambda_1, lambda_2)
    out = 0.5 + (l1 * l2) / denom
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_channel_5(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Build Ch5: scale-invariant classical SDF approximation.

    Uses the normalized mean curvature nmc = (l1 + l2) / (|l1| + |l2|), which
    lies in [-1, 1] and is intensity-scale invariant. Following the original
    -tanh(mean_curvature) sign convention (interior of a blob has strongly
    negative curvature -> approximation toward +1), the channel is
    0.5 * (1 - nmc), so flat regions map to 0.5 and blob interiors toward 1.0.
    This replaces the old per-patch min-max that shifted the meaningful zero
    arbitrarily between patches.

    Args:
        lambda_1: Larger Hessian eigenvalue array with shape (H, W).
        lambda_2: Smaller Hessian eigenvalue array with shape (H, W).
        scale: Retained for signature compatibility; unused now that the
               channel is scale-invariant (kept so callers passing
               sdf_approx_scale do not break).

    Returns:
        Float32 array with shape (H, W), values in [0, 1] (0.5 = flat region).
    """
    del scale  # no longer used; channel is intensity-scale invariant
    l1, l2, _ = _curvature_energy(lambda_1, lambda_2)
    nmc = (l1 + l2) / (np.abs(l1) + np.abs(l2) + _RATIO_EPS)
    out = 0.5 * (1.0 - nmc)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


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


def build_six_channels(
    image: np.ndarray,
    config: dict = None,
    channels: list = None,
) -> np.ndarray:
    """Build the Hessian input tensor from a raw H&E image.

    This high-level function composes all low-level feature functions.
    It does NOT duplicate any logic from the individual channel builders.

    Pipeline:
        1. Extract nucleus channel (Ch1 base)
        2. Apply Gaussian smoothing
        3. Compute Hessian components (Ixx, Ixy, Iyy)
        4. Compute eigenvalues (lambda_1, lambda_2)
        5. Build each requested channel via individual build_channel_* functions
        6. Stack into (H, W, C) tensor

    The expensive Hessian work (3 Gaussian-derivative convolutions + the
    local-maxima maximum_filter) is only done when a channel that needs it is
    requested. For the grayscale-only variant (channels=[0]) the whole Hessian
    stage is skipped; the maximum_filter (Ch2) is skipped unless Ch2 is asked
    for. This matters because channels are recomputed on-the-fly per training
    sample, so subset variants used to pay the full 6-channel cost and starve
    the GPU.

    Args:
        image: Input image, shape (H, W, 3) RGB or (H, W) grayscale.
               Float32 in [0, 1] or uint8 in [0, 255].
        config: Optional configuration dict. Reads from the "features"
                and "preprocessing" sections. Uses defaults if None.
        channels: Optional list of channel indices (0..5) to build, in the
                  given order. None (default) builds all six -> (H, W, 6).

    Returns:
        Float32 array with shape (H, W, C) where C = len(channels)
        (or 6 if channels is None). All channels normalized to [0, 1].
    """
    if config is None:
        config = {}
    if channels is None:
        channels = [0, 1, 2, 3, 4, 5]
    wanted = set(channels)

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

    # Only ch0 (grayscale) requested -> skip the entire Hessian stage.
    need_hessian = any(c >= 1 for c in wanted)
    need_smoothed = 1 in wanted  # Ch2 (local maxima) uses the smoothed image

    lambda_1 = lambda_2 = smoothed = None
    if need_hessian:
        # Step 2+3: Hessian components.
        # Gaussian method fuses smoothing + differentiation in one pass.
        # Sobel method pre-smooths separately, then applies Sobel-of-Sobel.
        if hessian_method == "gaussian":
            Ixx, Ixy, Iyy = compute_hessian_components(nucleus_ch, sigma=sigma, method="gaussian")
            if need_smoothed:
                smoothed = apply_gaussian_smoothing(ch1, sigma=sigma)
        else:
            smoothed = apply_gaussian_smoothing(ch1, sigma=sigma)
            Ixx, Ixy, Iyy = compute_hessian_components(smoothed, sigma=0.0, method="sobel")

        # Step 4: eigenvalues
        lambda_1, lambda_2 = compute_eigenvalues(Ixx, Ixy, Iyy)

    # Step 5: build only the requested channels (in requested order)
    builders = {
        0: lambda: ch1,
        1: lambda: build_channel_2(lambda_1, lambda_2, smoothed, neighborhood, eig_threshold),
        2: lambda: build_channel_3(lambda_1, lambda_2, soft=soft_saddle),
        3: lambda: build_channel_4(lambda_1, lambda_2),
        4: lambda: build_channel_5(lambda_1, lambda_2, scale=sdf_scale),
        5: lambda: build_channel_6(lambda_1, lambda_2, epsilon=epsilon),
    }
    planes = [builders[c]() for c in channels]

    # Step 6: stack to (H, W, C)
    return np.stack(planes, axis=-1)
