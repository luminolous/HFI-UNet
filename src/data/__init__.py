"""Data module: dataset loading, preprocessing, augmentation, and SDF generation."""

from src.data.augmentation import apply_photometric_to_raw, get_geometric_transform
from src.data.dataset import CryoNuSegDataset
from src.data.preprocessing import (
    apply_gaussian_smoothing,
    apply_stain_normalization,
    extract_nucleus_channel,
    extract_patches,
    normalize_to_unit_range,
)
from src.data.sdf_generation import (
    instance_mask_to_boundary,
    instance_mask_to_sdf,
    mask_to_boundary,
    mask_to_sdf,
)

__all__ = [
    # preprocessing
    "extract_nucleus_channel",
    "apply_gaussian_smoothing",
    "normalize_to_unit_range",
    "extract_patches",
    "apply_stain_normalization",
    # sdf_generation
    "mask_to_sdf",
    "instance_mask_to_sdf",
    "mask_to_boundary",
    "instance_mask_to_boundary",
    # augmentation
    "get_geometric_transform",
    "apply_photometric_to_raw",
    # dataset
    "CryoNuSegDataset",
]
