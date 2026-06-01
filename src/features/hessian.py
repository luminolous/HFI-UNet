"""Hessian matrix computation via second-order partial derivatives."""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

__all__ = ["compute_hessian_components"]


def compute_hessian_components(
    image: np.ndarray, sigma: float = 1.0
) -> tuple:
    """Compute second-order partial derivatives of an image.

    Smooths the image with a Gaussian kernel and computes Ixx, Ixy, Iyy
    using repeated Sobel operators.

    Args:
        image: 2D grayscale array with shape (H, W).
        sigma: Standard deviation of the Gaussian smoothing kernel.
               Use the same sigma as in preprocessing for consistency.

    Returns:
        Tuple of (Ixx, Ixy, Iyy), each a float32 2D array with shape (H, W).
        Ixx = d2I/dx2, Ixy = d2I/dxdy, Iyy = d2I/dy2.

    Raises:
        ValueError: If image is not 2D.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")

    img = gaussian_filter(image.astype(np.float64), sigma=sigma)

    # First-order derivatives
    Ix = sobel(img, axis=1)   # d/dx
    Iy = sobel(img, axis=0)   # d/dy

    # Second-order derivatives
    Ixx = sobel(Ix, axis=1)   # d2/dx2
    Iyy = sobel(Iy, axis=0)   # d2/dy2
    Ixy = sobel(Ix, axis=0)   # d2/dxdy

    return Ixx.astype(np.float32), Ixy.astype(np.float32), Iyy.astype(np.float32)
