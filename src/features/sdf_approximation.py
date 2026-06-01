"""Hessian-derived scalar feature maps for the 6-channel input.

Channels 4, 5, and 6 are computed directly from the eigenvalues without
requiring additional morphological operations.
"""

import numpy as np

__all__ = [
    "compute_hessian_determinant",
    "compute_sdf_approximation",
    "compute_eigenvalue_ratio",
]


def compute_hessian_determinant(
    lambda_1: np.ndarray, lambda_2: np.ndarray
) -> np.ndarray:
    """Compute the Hessian matrix determinant at each pixel.

    det(H) = lambda_1 * lambda_2. The sign encodes topological character:
    positive (both same sign) for blob interiors or flat background,
    negative (mixed signs) for saddle/boundary regions.

    Args:
        lambda_1: Larger eigenvalue array with shape (H, W).
        lambda_2: Smaller eigenvalue array with shape (H, W).

    Returns:
        Float32 array with shape (H, W).

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if lambda_1.shape != lambda_2.shape:
        raise ValueError(
            f"Shape mismatch: {lambda_1.shape} vs {lambda_2.shape}"
        )
    det = lambda_1.astype(np.float64) * lambda_2.astype(np.float64)
    return det.astype(np.float32)


def compute_sdf_approximation(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Compute a classical SDF approximation from mean Hessian curvature.

    Mean curvature kappa = (lambda_1 + lambda_2) / 2 is large and negative
    at blob interiors (nucleus centers) and near zero at flat regions. The
    approximation inverts and saturates this to mimic the signed distance:

        sdf_approx = -tanh(kappa * scale)

    This provides the network with a geometrically informed initial guess
    for the SDF prediction task.

    Args:
        lambda_1: Larger eigenvalue array with shape (H, W).
        lambda_2: Smaller eigenvalue array with shape (H, W).
        scale: Scaling factor applied to mean curvature before tanh.

    Returns:
        Float32 array with shape (H, W) and values in (-1, 1).

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if lambda_1.shape != lambda_2.shape:
        raise ValueError(
            f"Shape mismatch: {lambda_1.shape} vs {lambda_2.shape}"
        )
    mean_curvature = (lambda_1.astype(np.float64) + lambda_2.astype(np.float64)) * 0.5
    sdf_approx = -np.tanh(mean_curvature * scale)
    return sdf_approx.astype(np.float32)


def compute_eigenvalue_ratio(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Compute the eigenvalue ratio as a blobiness measure.

    Defined as |lambda_1| / (|lambda_1| + |lambda_2| + epsilon).
    Near 0.5 for isotropic structures (circular nuclei); skewed toward
    0 or 1 for elongated structures (vessels, fibers).

    Args:
        lambda_1: Larger eigenvalue array with shape (H, W).
        lambda_2: Smaller eigenvalue array with shape (H, W).
        epsilon: Small constant to prevent division by zero.

    Returns:
        Float32 array with shape (H, W) and values in [0, 1].

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if lambda_1.shape != lambda_2.shape:
        raise ValueError(
            f"Shape mismatch: {lambda_1.shape} vs {lambda_2.shape}"
        )
    abs1 = np.abs(lambda_1.astype(np.float64))
    abs2 = np.abs(lambda_2.astype(np.float64))
    ratio = abs1 / (abs1 + abs2 + epsilon)
    return ratio.astype(np.float32)
