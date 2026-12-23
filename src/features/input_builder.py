"""Network input tensors for every input mode.

One code path for all modes and splits: the caller loads (and in training
augments) the RGB image, and this module derives everything else from it.
"""

import hashlib
from typing import List, Optional

import numpy as np

from src.features.channel_builder import build_six_channels

__all__ = [
    "INPUT_MODES",
    "count_input_channels",
    "stable_name_seed",
    "make_noise_image",
    "build_input",
]

# "rgb":          RGB only.
# "rgb_channels": RGB + Hessian channels of the image.
# "rgb_noise":    RGB + the same channels computed on Gaussian noise (control).
# "channels":     Hessian channels only (first-round variants).
INPUT_MODES = ("rgb", "rgb_channels", "rgb_noise", "channels")


def _check_mode(input_mode: str) -> None:
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode '{input_mode}'. Supported: {INPUT_MODES}")


def count_input_channels(input_mode: str, channels: List[int]) -> int:
    """Return the number of input planes of a mode."""
    _check_mode(input_mode)
    if input_mode == "rgb":
        return 3
    if input_mode == "channels":
        return len(channels)
    return 3 + len(channels)


def stable_name_seed(name: str) -> int:
    """Return a seed that depends only on the name, in every process and run."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")


def make_noise_image(shape: tuple, seed: int, config: dict) -> np.ndarray:
    """Return a grayscale Gaussian noise image clipped to [0, 1].

    Args:
        shape: (H, W).
        seed: Seed of the noise.
        config: Reads features.noise_control.mean and .std.

    Returns:
        (H, W) float32 array.
    """
    noise_cfg = config["features"]["noise_control"]
    rng = np.random.default_rng(seed)
    noise = rng.normal(noise_cfg["mean"], noise_cfg["std"], size=shape)
    return np.clip(noise, 0.0, 1.0).astype(np.float32)


def build_input(
    rgb: np.ndarray,
    input_mode: str,
    channels: List[int],
    config: dict,
    noise_seed: Optional[int] = None,
) -> np.ndarray:
    """Build the network input from an RGB image.

    Args:
        rgb: (H, W, 3) float32 image in [0, 1], already augmented if needed.
        input_mode: One of INPUT_MODES.
        channels: Indices (0 to 5) of the six-channel builder. Unused for "rgb".
        config: Full config, passed to the channel builder.
        noise_seed: Seed of the noise image. Required for "rgb_noise".

    Returns:
        (H, W, C) float32 array, RGB planes first.
    """
    _check_mode(input_mode)
    if input_mode == "rgb":
        return rgb.astype(np.float32)
    if input_mode == "channels":
        return build_six_channels(rgb, config, channels=channels)
    if input_mode == "rgb_noise":
        if noise_seed is None:
            raise ValueError("Input mode 'rgb_noise' needs a noise_seed.")
        source = make_noise_image(rgb.shape[:2], noise_seed, config)
    else:
        source = rgb
    extra = build_six_channels(source, config, channels=channels)
    return np.concatenate([rgb, extra], axis=-1).astype(np.float32)
