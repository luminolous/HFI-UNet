"""Shared pytest fixtures for all smoke test modules."""

import numpy as np
import pytest
import torch

__all__ = [
    "synthetic_image",
    "synthetic_grayscale",
    "synthetic_instance_mask",
    "synthetic_predictions_dict",
    "synthetic_six_channels",
]


@pytest.fixture
def synthetic_image() -> np.ndarray:
    """Random RGB array (64x64x3) in [0, 1].

    Returns:
        Float32 array with shape (64, 64, 3).
    """
    rng = np.random.default_rng(42)
    return rng.random((64, 64, 3)).astype(np.float32)


@pytest.fixture
def synthetic_grayscale() -> np.ndarray:
    """Random grayscale array (64x64) in [0, 1].

    Returns:
        Float32 array with shape (64, 64).
    """
    rng = np.random.default_rng(42)
    return rng.random((64, 64)).astype(np.float32)


@pytest.fixture
def synthetic_instance_mask() -> np.ndarray:
    """Integer instance segmentation map with 3 non-overlapping circular instances.

    Returns:
        Int32 array with shape (64, 64). 0 = background; labels 1, 2, 3.
    """
    mask = np.zeros((64, 64), dtype=np.int32)
    y, x = np.ogrid[:64, :64]
    # Instance 1: circle at (16, 16)
    mask[((x - 16) ** 2 + (y - 16) ** 2) <= 8 ** 2] = 1
    # Instance 2: circle at (48, 16)
    mask[((x - 48) ** 2 + (y - 16) ** 2) <= 8 ** 2] = 2
    # Instance 3: circle at (32, 48)
    mask[((x - 32) ** 2 + (y - 48) ** 2) <= 8 ** 2] = 3
    return mask


@pytest.fixture
def synthetic_predictions_dict() -> dict:
    """Dict matching the multi-head UNetMultiHead output format.

    All tensors have shape (2, 1, 64, 64) to simulate a batch of 2.

    Returns:
        Dict with keys "semantic" (sigmoid), "sdf" (tanh), "boundary" (sigmoid).
    """
    rng = torch.Generator().manual_seed(0)
    return {
        "semantic": torch.sigmoid(torch.randn(2, 1, 64, 64, generator=rng)),
        "sdf": torch.tanh(torch.randn(2, 1, 64, 64, generator=rng)),
        "boundary": torch.sigmoid(torch.randn(2, 1, 64, 64, generator=rng)),
    }


@pytest.fixture
def synthetic_six_channels() -> np.ndarray:
    """Pre-computed 6-channel Hessian input tensor built from a synthetic image.

    Returns:
        Float32 array with shape (64, 64, 6), values in [0, 1].
    """
    from src.features import build_six_channels

    rng = np.random.default_rng(0)
    image = rng.random((64, 64)).astype(np.float32)
    return build_six_channels(image)
