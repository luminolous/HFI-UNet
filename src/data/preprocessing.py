"""Preprocessing functions for H&E histopathology images.

All functions are standalone and composable. Call them individually for EDA
or chain them via a higher-level pipeline.
"""

from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

__all__ = [
    "extract_nucleus_channel",
    "apply_gaussian_smoothing",
    "normalize_to_unit_range",
    "patch_origins",
    "extract_patches",
    "apply_stain_normalization",
    "STAIN_METHODS",
    "DEFAULT_GRAY_WEIGHTS",
]

# (red, green, blue); used when no weights are given.
DEFAULT_GRAY_WEIGHTS = (0.2, 0.1, 0.7)

STAIN_METHODS = ("none", "histogram", "macenko")


def extract_nucleus_channel(
    rgb_image: np.ndarray,
    weights: Tuple[float, float, float] = DEFAULT_GRAY_WEIGHTS,
) -> np.ndarray:
    """Extract a grayscale channel that emphasizes nucleus regions.

    Nuclei in H&E staining absorb hematoxylin (blue-purple), so the blue
    channel carries the strongest signal. Computes a weighted grayscale
    then inverts so nuclei appear bright.

    Args:
        rgb_image: Input image with shape (H, W, 3), dtype float32 in [0, 1]
                   or uint8 in [0, 255].
        weights: Weights of (red, green, blue). Must sum to 1, so that the
                 output keeps the fixed [0, 1] scale.

    Returns:
        Float32 array with shape (H, W) and values in [0, 1], where
        bright regions correspond to nucleus candidates.

    Raises:
        ValueError: If input is not a 3-channel image or the weights do not
            sum to 1.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel image, got shape {rgb_image.shape}"
        )
    if not np.isclose(sum(weights), 1.0):
        raise ValueError(f"Grayscale weights must sum to 1, got {tuple(weights)}")
    img = rgb_image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    red, green, blue = weights
    nucleus = red * img[:, :, 0] + green * img[:, :, 1] + blue * img[:, :, 2]
    inverted = 1.0 - nucleus
    return inverted.astype(np.float32)


def apply_gaussian_smoothing(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian smoothing to suppress noise before Hessian analysis.

    Args:
        image: 2D grayscale array with shape (H, W).
        sigma: Standard deviation of the Gaussian kernel in pixels.

    Returns:
        Smoothed float32 array with the same shape as input.

    Raises:
        ValueError: If input is not 2D.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")
    return gaussian_filter(image.astype(np.float32), sigma=sigma)


def normalize_to_unit_range(array: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1] using min-max scaling.

    If min equals max (constant array), returns a zero array of the same shape.

    Args:
        array: Input numpy array of any shape.

    Returns:
        Float32 array with same shape, values in [0, 1].
    """
    arr = array.astype(np.float32)
    vmin, vmax = arr.min(), arr.max()
    if vmax - vmin < 1e-8:
        return np.zeros_like(arr)
    return (arr - vmin) / (vmax - vmin)


def patch_origins(
    height: int, width: int, patch_size: int, stride: int, cover_edges: bool = False
) -> List[Tuple[int, int]]:
    """List the (y, x) corners of all patches that fit, in row-major order.

    With cover_edges, a last patch flush with the bottom and right border is
    added where the stride leaves pixels unused.

    Raises:
        ValueError: If the image is smaller than patch_size in either dimension.
    """
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"Image ({height}x{width}) is smaller than patch_size ({patch_size})"
        )

    def starts(length: int) -> List[int]:
        positions = list(range(0, length - patch_size + 1, stride))
        if cover_edges and positions[-1] != length - patch_size:
            positions.append(length - patch_size)
        return positions

    return [(y, x) for y in starts(height) for x in starts(width)]


def extract_patches(
    image: np.ndarray, patch_size: int, stride: int
) -> List[np.ndarray]:
    """Extract overlapping patches from an image.

    Patches are extracted in row-major order. Patches that would extend
    beyond the image boundary are skipped.

    Args:
        image: Input array with shape (H, W) or (H, W, C).
        patch_size: Height and width of each square patch in pixels.
        stride: Step size between patch origins in pixels.

    Returns:
        List of patches, each with shape (patch_size, patch_size) or
        (patch_size, patch_size, C) matching input dimensionality.

    Raises:
        ValueError: If image is smaller than patch_size in either dimension.
    """
    return [
        image[y : y + patch_size, x : x + patch_size]
        for y, x in patch_origins(*image.shape[:2], patch_size, stride)
    ]


def apply_stain_normalization(
    rgb_image: np.ndarray,
    reference: np.ndarray,
    method: str = "histogram",
) -> np.ndarray:
    """Normalize stain appearance of an H&E image toward a reference image.

    Methods:
        "none":      return a copy of the input.
        "histogram": match the histogram of each RGB channel to the reference.
        "macenko":   Macenko stain normalization. Needs the staintools library;
                     there is no fallback to another method.

    Args:
        rgb_image: Source image to normalize, shape (H, W, 3), uint8 or float32.
        reference: Reference image with target stain profile, shape (H, W, 3).
        method: One of STAIN_METHODS.

    Returns:
        Normalized image with same dtype and shape as rgb_image.

    Raises:
        ValueError: If method is unknown.
        ImportError: If method is "macenko" and staintools is not installed.
    """
    if method not in STAIN_METHODS:
        raise ValueError(
            f"Unknown stain normalization method '{method}'. Supported: {STAIN_METHODS}"
        )
    if method == "none":
        return rgb_image.copy()

    src_u8 = _to_uint8(rgb_image)
    ref_u8 = _to_uint8(reference)

    if method == "macenko":
        try:
            import staintools
        except ImportError as exc:
            raise ImportError(
                "Stain normalization 'macenko' requires the staintools library. "
                "Install it or set preprocessing.stain_norm_method to 'histogram'."
            ) from exc
        normalizer = staintools.StainNormalizer(method="macenko")
        normalizer.fit(ref_u8)
        result_u8 = normalizer.transform(src_u8)
    else:
        result_u8 = _histogram_match_rgb(src_u8, ref_u8)

    if rgb_image.dtype != np.uint8:
        return (result_u8 / 255.0).astype(np.float32)
    return result_u8


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Return a uint8 copy of an image given as uint8 or as float in [0, 1]."""
    if image.dtype == np.uint8:
        return image.copy()
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def _histogram_match_rgb(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match per-channel histograms of source to reference (uint8 images).

    Args:
        source: Source uint8 RGB image.
        reference: Reference uint8 RGB image.

    Returns:
        Histogram-matched uint8 RGB image.
    """
    from skimage.exposure import match_histograms

    matched = match_histograms(source, reference, channel_axis=-1)
    return matched.astype(np.uint8)
