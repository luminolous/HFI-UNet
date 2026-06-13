"""Hessian matrix computation via second-order partial derivatives.

Two methods are supported, selected via the 'method' argument:

  "gaussian" (default, recommended):
      Uses scipy.ndimage.gaussian_filter with derivative orders (order parameter).
      Computes Ixx, Iyy, Ixy directly in one pass by convolving the image with
      second-order Gaussian derivatives. This is more accurate than Sobel-of-Sobel
      and reduces noise amplification because smoothing and differentiation are
      fused into a single well-conditioned operation.

  "sobel" (legacy):
      Applies Gaussian smoothing first, then computes first derivatives via Sobel
      operators, then applies Sobel again for the second derivatives. This is
      noisier (Sobel amplifies high-frequency noise) but may be useful for
      comparisons with prior work.

Both methods preserve:
  - lambda_1 >= lambda_2 property (sorting is done in compute_eigenvalues).
  - Saddle point detection between touching blobs (mixed eigenvalue signs).
"""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

__all__ = ["compute_hessian_components"]


def compute_hessian_components(
    image: np.ndarray,
    sigma: float = 1.0,
    method: str = "gaussian",
) -> tuple:
    """Compute second-order partial derivatives of an image.

    Args:
        image: 2D grayscale array with shape (H, W).
        sigma: Standard deviation of the Gaussian kernel.
               For method="gaussian": sigma is used directly in the derivative filter.
               For method="sobel": sigma is used for pre-smoothing; pass 0.0 if the
               image is already smoothed.
        method: Derivative method. "gaussian" (default, recommended) or "sobel".
                "gaussian" fuses smoothing + differentiation for less noise.
                "sobel" applies Sobel after separate Gaussian smoothing.

    Returns:
        Tuple of (Ixx, Ixy, Iyy), each a float32 2D array with shape (H, W).
        Ixx = d2I/dx2, Ixy = d2I/dxdy, Iyy = d2I/dy2.

    Raises:
        ValueError: If image is not 2D.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")

    img = image.astype(np.float64)

    if method == "gaussian":
        # Fused Gaussian smoothing + second-order differentiation.
        # gaussian_filter order=(r, c) computes the r-th derivative in rows and
        # c-th in columns, all in one convolution. sigma controls the kernel width.
        Ixx = gaussian_filter(img, sigma=sigma, order=(0, 2))  # d2/dx2
        Iyy = gaussian_filter(img, sigma=sigma, order=(2, 0))  # d2/dy2
        Ixy = gaussian_filter(img, sigma=sigma, order=(1, 1))  # d2/dxdy
    else:
        # Legacy Sobel-of-Sobel method.
        if sigma > 0.0:
            img = gaussian_filter(img, sigma=sigma)
        Ix = sobel(img, axis=1)    # d/dx
        Iy = sobel(img, axis=0)    # d/dy
        Ixx = sobel(Ix, axis=1)    # d2/dx2
        Iyy = sobel(Iy, axis=0)    # d2/dy2
        Ixy = sobel(Ix, axis=0)    # d2/dxdy

    return Ixx.astype(np.float32), Ixy.astype(np.float32), Iyy.astype(np.float32)
