"""Morse critical point detection from Hessian eigenvalues.

Morse theory classifies critical points of a smooth function by the signs
of its Hessian eigenvalues:
    Both negative  -> local maximum (nucleus centroid candidate)
    Both positive  -> local minimum (background)
    Mixed signs    -> saddle point (touching nucleus boundary candidate)

This module provides vectorized detection for each type.
"""

import numpy as np
from scipy.ndimage import maximum_filter

__all__ = ["detect_local_maxima", "detect_saddle_points"]


def detect_local_maxima(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    image: np.ndarray,
    neighborhood: int = 3,
    threshold: float = 0.0,
) -> np.ndarray:
    """Detect local maxima corresponding to nucleus centroid candidates.

    A pixel is a local maximum candidate when both Hessian eigenvalues are
    strictly below the threshold (indicating concavity in all directions)
    AND the pixel is a strict regional maximum of the image within its
    neighborhood (greater than every neighbor, excluding itself). The strict
    comparison avoids flagging entire flat plateaus as maxima.

    Args:
        lambda_1: Larger eigenvalue array with shape (H, W).
        lambda_2: Smaller eigenvalue array with shape (H, W).
        image: 2D grayscale intensity array with shape (H, W). Used to
               determine regional maxima within the neighborhood.
        neighborhood: Side length of the square neighborhood for regional
                      maximum detection. Must be an odd integer >= 3.
        threshold: Eigenvalue threshold. Both eigenvalues must be strictly
                   below this value for the pixel to qualify.

    Returns:
        Float32 array with shape (H, W). Value 1.0 at detected local maxima,
        0.0 elsewhere.

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if not (lambda_1.shape == lambda_2.shape == image.shape):
        raise ValueError("All input arrays must have the same shape.")

    concave = (lambda_1 < threshold) & (lambda_2 < threshold)
    # Strict regional maximum: compare against the max of the neighborhood
    # EXCLUDING the center pixel, so flat regions are not all flagged.
    footprint = np.ones((neighborhood, neighborhood), dtype=bool)
    footprint[neighborhood // 2, neighborhood // 2] = False
    neighbor_max = maximum_filter(image, footprint=footprint)
    is_regional_max = image > neighbor_max
    result = (concave & is_regional_max).astype(np.float32)
    return result


def detect_saddle_points(
    lambda_1: np.ndarray,
    lambda_2: np.ndarray,
    soft: bool = True,
) -> np.ndarray:
    """Detect saddle points corresponding to touching nucleus boundary candidates.

    A saddle point occurs when the two eigenvalues have opposite signs,
    indicating that the intensity surface curves upward in one direction
    and downward in another. These appear at the narrow bridge between
    two adjacent nuclei that touch or nearly touch.

    Args:
        lambda_1: Larger eigenvalue array with shape (H, W).
        lambda_2: Smaller eigenvalue array with shape (H, W).
        soft: If True, returns a continuous map of saddle strength
              (|lambda_1 * lambda_2| where signs differ, else 0). This
              provides a gradient for the network to use.
              If False, returns a binary {0.0, 1.0} mask.

    Returns:
        Float32 array with shape (H, W). In soft mode, higher values indicate
        stronger saddle-point character. In binary mode, 1.0 at saddle points.

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if lambda_1.shape != lambda_2.shape:
        raise ValueError(
            f"Shape mismatch: lambda_1={lambda_1.shape}, lambda_2={lambda_2.shape}"
        )

    signs_differ = (lambda_1 * lambda_2) < 0.0

    if soft:
        strength = np.abs(lambda_1.astype(np.float64) * lambda_2.astype(np.float64))
        result = np.where(signs_differ, strength, 0.0)
    else:
        result = signs_differ.astype(np.float64)

    return result.astype(np.float32)
