"""Features module: Hessian-derived 6-channel feature extraction (core novelty).

All low-level functions are publicly accessible for EDA, debugging,
and paper figure generation. The high-level build_six_channels() orchestrates
them without duplicating logic.
"""

from src.features.channel_builder import (
    build_channel_1,
    build_channel_2,
    build_channel_3,
    build_channel_4,
    build_channel_5,
    build_channel_6,
    build_six_channels,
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
    # Low-level: hessian
    "compute_hessian_components",
    # Low-level: eigenvalues
    "compute_eigenvalues",
    # Low-level: morse points
    "detect_local_maxima",
    "detect_saddle_points",
    # Low-level: scalar features
    "compute_hessian_determinant",
    "compute_sdf_approximation",
    "compute_eigenvalue_ratio",
    # High-level: channel builder
    "build_six_channels",
    "build_channel_1",
    "build_channel_2",
    "build_channel_3",
    "build_channel_4",
    "build_channel_5",
    "build_channel_6",
]
