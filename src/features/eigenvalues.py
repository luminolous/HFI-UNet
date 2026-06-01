"""Analytical eigenvalue decomposition for 2x2 symmetric Hessian matrices.

For a 2x2 symmetric matrix:
    H = [[Ixx, Ixy],
         [Ixy, Iyy]]

The eigenvalues are computed via the analytical formula:
    trace = Ixx + Iyy
    det   = Ixx * Iyy - Ixy^2
    disc  = sqrt(max(0, (trace/2)^2 - det))
    lambda_1 = trace/2 + disc  (larger eigenvalue)
    lambda_2 = trace/2 - disc  (smaller eigenvalue)
"""

import numpy as np

__all__ = ["compute_eigenvalues"]


def compute_eigenvalues(
    Ixx: np.ndarray, Ixy: np.ndarray, Iyy: np.ndarray
) -> tuple:
    """Compute per-pixel eigenvalues of the 2x2 Hessian matrix.

    Uses the analytical formula for 2x2 symmetric matrices. Guaranteed
    to satisfy lambda_1 >= lambda_2 element-wise.

    Args:
        Ixx: Second derivative d2I/dx2 with shape (H, W).
        Ixy: Mixed derivative d2I/dxdy with shape (H, W).
        Iyy: Second derivative d2I/dy2 with shape (H, W).

    Returns:
        Tuple (lambda_1, lambda_2) of float32 arrays with shape (H, W).
        lambda_1 >= lambda_2 element-wise.

    Raises:
        ValueError: If input arrays have different shapes.
    """
    if not (Ixx.shape == Ixy.shape == Iyy.shape):
        raise ValueError(
            f"Shape mismatch: Ixx={Ixx.shape}, Ixy={Ixy.shape}, Iyy={Iyy.shape}"
        )

    Ixx = Ixx.astype(np.float64)
    Ixy = Ixy.astype(np.float64)
    Iyy = Iyy.astype(np.float64)

    trace = Ixx + Iyy
    det = Ixx * Iyy - Ixy * Ixy
    half_trace = trace * 0.5
    discriminant = np.sqrt(np.maximum(0.0, half_trace ** 2 - det))

    lambda_1 = half_trace + discriminant  # larger eigenvalue
    lambda_2 = half_trace - discriminant  # smaller eigenvalue

    return lambda_1.astype(np.float32), lambda_2.astype(np.float32)
