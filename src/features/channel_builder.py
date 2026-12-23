"""High-level orchestrator for building the 6-channel Hessian input tensor.

This module composes all low-level feature functions into a single
build_six_channels() call. Individual channel builders are also exposed
for EDA, debugging, and paper figure generation.

Channel layout:
    Ch1 - Original H&E (inverted blue-weighted grayscale, fixed scale)
    Ch2 - Local Maxima Map (nucleus centroid candidates)
    Ch3 - Saddle Point Map (touching boundary candidates - most novel)
    Ch4 - Hessian Determinant (topological character per pixel)
    Ch5 - Classical SDF Approximation (level set initialization)
    Ch6 - Eigenvalue Ratio (blobiness measure)
"""

import numpy as np

from src.data.preprocessing import (
    DEFAULT_GRAY_WEIGHTS,
    apply_gaussian_smoothing,
    extract_nucleus_channel,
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


def _multiscale_eigenvalues(
    nucleus_ch: np.ndarray,
    scales: list,
    method: str,
    gamma: float = 1.0,
) -> tuple:
    """Per-pixel scale-selected Hessian eigenvalues (Lindeberg auto-scale).

    For each scale s the second derivatives are gamma-normalized by s^(2*gamma)
    so responses are comparable across scales, the eigenvalues are computed, and
    at each pixel the scale with the largest curvature energy (l1^2 + l2^2) is
    kept. Nuclei of different sizes are thus each captured at their matching
    scale -- single-scale (sigma=1) only responds well to one nucleus size.

    The scale-invariant channels (Ch3-6) are ratios of eigenvalues, so the
    gamma factor cancels for a single scale; it only affects WHICH scale wins
    the per-pixel selection. With one scale this reduces exactly to the
    single-scale eigenvalues.

    Returns:
        (lambda_1, lambda_2) float32 arrays, lambda_1 >= lambda_2 element-wise.
    """
    best_l1 = best_l2 = best_energy = None
    for s in scales:
        Ixx, Ixy, Iyy = compute_hessian_components(nucleus_ch, sigma=float(s), method=method)
        norm = float(s) ** (2.0 * gamma)
        l1, l2 = compute_eigenvalues(Ixx * norm, Ixy * norm, Iyy * norm)
        energy = l1.astype(np.float64) ** 2 + l2.astype(np.float64) ** 2
        if best_energy is None:
            best_l1, best_l2, best_energy = l1, l2, energy
        else:
            take = energy > best_energy
            best_l1 = np.where(take, l1, best_l1)
            best_l2 = np.where(take, l2, best_l2)
            best_energy = np.where(take, energy, best_energy)
    return best_l1.astype(np.float32), best_l2.astype(np.float32)

__all__ = [
    "build_six_channels",
    "build_channel_1",
    "build_channel_2",
    "build_channel_3",
    "build_channel_4",
    "build_channel_5",
    "build_channel_6",
]


def build_channel_1(
    image: np.ndarray, weights: tuple = DEFAULT_GRAY_WEIGHTS
) -> np.ndarray:
    """Build Ch1: inverted blue-weighted grayscale from H&E image.

    The scale is fixed: a pixel value never depends on the rest of the image,
    so a crop gives the same values as the whole image.

    Args:
        image: Either (H, W, 3) RGB, float32 in [0, 1] or uint8 in [0, 255],
               or (H, W) grayscale in [0, 1], which is returned as float32.
        weights: Grayscale weights of (red, green, blue).

    Returns:
        Float32 array with shape (H, W) and values in [0, 1].
    """
    if image.ndim == 3:
        return extract_nucleus_channel(image, weights)
    return image.astype(np.float32)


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
               RGB is float32 in [0, 1] or uint8 in [0, 255]; grayscale
               is in [0, 1].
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

    # Hessian scales: list -> multi-scale auto-selection; single value -> legacy
    # single scale. Falls back to hessian_sigma for backward compatibility.
    scales = feat_cfg.get("hessian_scales")
    if not scales:
        scales = [feat_cfg.get("hessian_sigma", pre_cfg.get("gaussian_sigma", 1.0))]
    gamma = feat_cfg.get("hessian_scale_gamma", 1.0)
    base_sigma = min(float(s) for s in scales)  # smoothing for Ch2 local maxima
    neighborhood = feat_cfg.get("local_maxima_neighborhood", 3)
    eig_threshold = feat_cfg.get("eigenvalue_threshold", 0.0)
    sdf_scale = feat_cfg.get("sdf_approx_scale", 1.0)
    epsilon = feat_cfg.get("eigenvalue_ratio_epsilon", 1e-6)
    soft_saddle = feat_cfg.get("saddle_soft", True)
    hessian_method = feat_cfg.get("hessian_derivative_method", "gaussian")
    gate_on = feat_cfg.get("magnitude_gate", False)
    gate_eps = feat_cfg.get("gate_eps", 0.01)

    gray_weights = tuple(
        pre_cfg.get(f"{color}_weight", default)
        for color, default in zip(("red", "green", "blue"), DEFAULT_GRAY_WEIGHTS)
    )

    # Step 1: nucleus channel extraction (this is Ch1)
    ch1 = build_channel_1(image, gray_weights)

    # Only ch0 (grayscale) requested -> skip the entire Hessian stage.
    need_hessian = any(c >= 1 for c in wanted)
    need_smoothed = 1 in wanted  # Ch2 (local maxima) uses the smoothed image

    lambda_1 = lambda_2 = smoothed = None
    if need_hessian:
        # Steps 2-4: multi-scale Hessian + per-pixel scale-selected eigenvalues.
        lambda_1, lambda_2 = _multiscale_eigenvalues(
            ch1, scales, hessian_method, gamma
        )
        if need_smoothed:
            smoothed = apply_gaussian_smoothing(ch1, sigma=base_sigma)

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

    # Optional magnitude gate: in flat/background regions the eigenvalues are
    # tiny noise, so the scale-invariant ratio channels (Ch3-6) emit random
    # values there. Gate them toward their neutral value (0 for the saddle map,
    # 0.5 for the centred-at-zero channels) by the curvature energy, suppressing
    # background noise while leaving strong-curvature pixels intact.
    if gate_on and lambda_1 is not None:
        l1 = lambda_1.astype(np.float64)
        l2 = lambda_2.astype(np.float64)
        energy = l1 * l1 + l2 * l2
        g = (energy / (energy + gate_eps)).astype(np.float32)  # (H, W) in [0, 1)
        neutral = {2: 0.0, 3: 0.5, 4: 0.5, 5: 0.5}  # by channel index
        for k, c in enumerate(channels):
            if c in neutral:
                nv = neutral[c]
                planes[k] = np.clip(nv + g * (planes[k] - nv), 0.0, 1.0).astype(np.float32)

    # Step 6: stack to (H, W, C)
    return np.stack(planes, axis=-1)
