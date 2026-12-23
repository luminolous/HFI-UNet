"""Two-tier augmentation strategy for H&E histopathology images.

Tier 1 (geometric): Applied uniformly to all 6 channels and ground truth SDF.
Eigenvalues are invariant under orthogonal transforms, so no recomputation needed.

Tier 2 (photometric): Applied to the raw image ONLY. After photometric
augmentation, ALL Hessian channels must be recomputed from the modified
raw image to maintain mathematical consistency between channels.
"""

from typing import Optional

import numpy as np

__all__ = [
    "seed_transforms",
    "get_geometric_transform",
    "apply_geometric_to_stack",
    "apply_photometric_to_raw",
]


def seed_transforms(compose, seed: int) -> None:
    """Give every transform in an albumentations Compose its own seed.

    albumentations 1.4.24 ignores the global NumPy seed, and
    Compose.set_random_seed() gives all transforms the same seed, which makes
    their decisions identical (for example, both flips always occur together).

    Args:
        compose: Albumentations Compose, seeded in place.
        seed: Seed from which one seed per transform is derived.
    """
    states = np.random.SeedSequence(seed).generate_state(len(compose.transforms))
    for transform, state in zip(compose.transforms, states):
        transform.set_random_seed(int(state))


def get_geometric_transform(config: dict = None):
    """Build the Tier 1 geometric augmentation pipeline.

    The returned transform supports additional_targets so it can be applied
    to all 6 channels and the ground truth SDF simultaneously.

    Supported additional_targets keys: "ch2", "ch3", "ch4", "ch5", "ch6",
    "sdf", "semantic_mask", "boundary". Each is treated as an "image" target
    so albumentations applies identical spatial transforms to all.

    Args:
        config: Optional dict with augmentation.geometric section. If None,
                uses default probabilities (hflip=0.5, vflip=0.5, rotate90=0.5).

    Returns:
        Albumentations Compose transform with additional_targets defined.
    """
    import albumentations as A

    if config is not None:
        geo = config.get("augmentation", {}).get("geometric", {})
        hflip_p = geo.get("hflip_prob", 0.5)
        vflip_p = geo.get("vflip_prob", 0.5)
        rot_p = geo.get("rotate90_prob", 0.5)
    else:
        hflip_p, vflip_p, rot_p = 0.5, 0.5, 0.5

    additional_targets = {
        "ch2": "image",
        "ch3": "image",
        "ch4": "image",
        "ch5": "image",
        "ch6": "image",
        "sdf": "image",
        "semantic_mask": "image",
        "boundary": "image",
    }

    transform = A.Compose(
        [
            A.HorizontalFlip(p=hflip_p),
            A.VerticalFlip(p=vflip_p),
            A.RandomRotate90(p=rot_p),
        ],
        additional_targets=additional_targets,
    )
    return transform


def apply_geometric_to_stack(
    stack: np.ndarray, config: dict = None, seed: Optional[int] = None
) -> np.ndarray:
    """Apply one Tier 1 transform to all planes of an array.

    Args:
        stack: (H, W, C) float32 array holding input planes and targets.
        config: Optional dict with augmentation.geometric section.
        seed: Seed of the transform. None gives a non-repeatable result.

    Returns:
        Transformed array. Flips and 90-degree rotations copy pixel values exactly.
    """
    transform = get_geometric_transform(config)
    if seed is not None:
        seed_transforms(transform, seed)
    return transform(image=stack)["image"]


def apply_photometric_to_raw(
    raw_image: np.ndarray, config: dict = None, seed: Optional[int] = None
) -> np.ndarray:
    """Apply Tier 2 photometric augmentation to a raw H&E image.

    Call this BEFORE computing Hessian features. After calling this function,
    recompute all 6 channels from the returned augmented image to keep the
    channels mathematically consistent.

    Applies: random brightness/contrast, Gaussian noise, and HED stain
    augmentation (modeled via HueSaturationValue in RGB space).

    Args:
        raw_image: Input RGB image with shape (H, W, 3), float32 in [0, 1]
                   or uint8 in [0, 255].
        config: Optional dict with augmentation.photometric section.
        seed: Seed of the augmentation. None gives a non-repeatable result.

    Returns:
        Augmented float32 image with same shape, values in [0, 1].
    """
    if config is not None:
        ph = config.get("augmentation", {}).get("photometric", {})
        bc_limit = ph.get("brightness_limit", 0.2)
        contrast_limit = ph.get("contrast_limit", 0.2)
        bc_prob = ph.get("brightness_contrast_prob", 0.5)
        noise_std_min = ph.get("gaussian_noise_std_min", 0.02)
        noise_std_max = ph.get("gaussian_noise_std_max", 0.05)
        noise_prob = ph.get("gaussian_noise_prob", 0.3)
        hue_limit = ph.get("hue_shift_limit", 10)
        sat_limit = ph.get("sat_shift_limit", 20)
        hue_prob = ph.get("hue_sat_prob", 0.4)
    else:
        bc_limit = contrast_limit = 0.2
        bc_prob = 0.5
        noise_std_min, noise_std_max = 0.02, 0.05
        noise_prob = 0.3
        hue_limit, sat_limit = 10, 20
        hue_prob = 0.4

    import albumentations as A

    img = raw_image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    # Stay in float32: on uint8 images albumentations truncates the noise to
    # whole levels, which lowers its standard deviation.
    img = np.clip(img, 0.0, 1.0)

    transform = A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=bc_limit,
                contrast_limit=contrast_limit,
                p=bc_prob,
            ),
            A.GaussNoise(
                # Fraction of the value range. Do not use var_limit: 1.4.24
                # replaces any value above 1 by a fixed std of 0.20 to 0.44.
                std_range=(noise_std_min, noise_std_max),
                p=noise_prob,
            ),
            A.HueSaturationValue(
                hue_shift_limit=hue_limit,
                sat_shift_limit=sat_limit,
                val_shift_limit=0,
                p=hue_prob,
            ),
        ]
    )
    if seed is not None:
        seed_transforms(transform, seed)
    augmented = transform(image=img)["image"]
    return np.clip(augmented, 0.0, 1.0).astype(np.float32)
