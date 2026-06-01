"""Preprocessing functions for H&E histopathology images.

All functions are standalone and composable. Call them individually for EDA
or chain them via a higher-level pipeline.
"""

from typing import List, Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

__all__ = [
    "extract_nucleus_channel",
    "apply_gaussian_smoothing",
    "normalize_to_unit_range",
    "extract_patches",
    "apply_stain_normalization",
]


def extract_nucleus_channel(rgb_image: np.ndarray) -> np.ndarray:
    """Extract a grayscale channel that emphasizes nucleus regions.

    Nuclei in H&E staining absorb hematoxylin (blue-purple), so the blue
    channel carries the strongest signal. Computes a weighted grayscale
    (0.2*R + 0.1*G + 0.7*B) then inverts so nuclei appear bright.

    Args:
        rgb_image: Input image with shape (H, W, 3), dtype float32 in [0, 1]
                   or uint8 in [0, 255].

    Returns:
        Float32 array with shape (H, W) and values in [0, 1], where
        bright regions correspond to nucleus candidates.

    Raises:
        ValueError: If input is not a 3-channel image.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel image, got shape {rgb_image.shape}"
        )
    img = rgb_image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    nucleus = 0.2 * img[:, :, 0] + 0.1 * img[:, :, 1] + 0.7 * img[:, :, 2]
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
    h, w = image.shape[:2]
    if h < patch_size or w < patch_size:
        raise ValueError(
            f"Image ({h}x{w}) is smaller than patch_size ({patch_size})"
        )
    patches = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = image[y : y + patch_size, x : x + patch_size]
            patches.append(patch)
    return patches


def apply_stain_normalization(
    rgb_image: np.ndarray,
    reference: np.ndarray,
    method: str = "macenko",
) -> np.ndarray:
    """Normalize stain appearance of an H&E image toward a reference image.

    Reduces inter-slide staining variability by mapping the stain vectors
    of the source image toward those of the reference. Uses a simplified
    optical density based approach compatible with standard numpy/scipy.

    When the staintools library is available, it is used for Macenko or
    Vahadane normalization. Otherwise, falls back to a histogram-matching
    approximation per channel.

    Args:
        rgb_image: Source image to normalize, shape (H, W, 3), uint8 or float32.
        reference: Reference image with target stain profile, shape (H, W, 3).
        method: Normalization method. Accepts "macenko" or "vahadane".
                Both fall back to histogram matching if staintools is absent.

    Returns:
        Normalized image with same dtype and shape as rgb_image.
    """
    src = rgb_image
    ref = reference

    if src.dtype != np.uint8:
        src_u8 = (np.clip(src, 0, 1) * 255).astype(np.uint8)
    else:
        src_u8 = src.copy()

    if ref.dtype != np.uint8:
        ref_u8 = (np.clip(ref, 0, 1) * 255).astype(np.uint8)
    else:
        ref_u8 = ref.copy()

    try:
        import staintools

        normalizer = staintools.StainNormalizer(method=method)
        normalizer.fit(ref_u8)
        result_u8 = normalizer.transform(src_u8)
    except ImportError:
        result_u8 = _histogram_match_rgb(src_u8, ref_u8)

    if rgb_image.dtype != np.uint8:
        return (result_u8 / 255.0).astype(np.float32)
    return result_u8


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
