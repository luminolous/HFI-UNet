"""Nucleus segmentation dataset reading whole images from data/processed_v2."""

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.augmentation import apply_geometric_to_stack, apply_photometric_to_raw
from src.data.folds import load_fold_images
from src.data.preprocessing import patch_origins
from src.features.input_builder import build_input, count_input_channels, stable_name_seed

__all__ = ["CryoNuSegDataset"]

_ALL_CHANNELS = list(range(6))
_SPLITS = ("train", "val", "test")
_ARRAYS = ("rgb", "instances", "sdf", "boundary")


class CryoNuSegDataset(Dataset):
    """Dataset over one split of one fold.

    "train" returns augmented patches (data.patch_size, data.patch_stride).
    "val" and "test" return whole images without augmentation.

    Every input mode follows the same path:
        1. load RGB (and crop, in training),
        2. photometric augmentation of the RGB (training only),
        3. extra channels computed from the augmented RGB,
        4. geometric augmentation of input and targets together (training only).

    Training randomness comes from one torch random number per sample, so it
    follows set_seed() and differs between DataLoader workers. Each step gets
    its own seed derived from that number: input modes never shift each other's
    random state.

    Returns per-sample dicts with keys:
        "image":          (C, H, W) float32 tensor.
        "semantic_mask":  (1, H, W) float32 tensor, binary nucleus mask.
        "sdf":            (1, H, W) float32 tensor, signed distance function.
        "boundary":       (1, H, W) float32 tensor, boundary map.
        "instance_mask":  (H, W) int64 tensor, integer label per nucleus.
        "image_name":     str, name of the source image.

    Args:
        root: Repository root; the paths in the config are relative to it.
        split: "train", "val", or "test".
        config: Full config. Reads data, preprocessing, features, augmentation.
            data.dataset and data.fold select the images.
        channels: Channel indices for all modes but "rgb". Default: all six.
        input_mode: One of src.features.input_builder.INPUT_MODES.
        transform: Optional callable applied to the sample dict.
        synthetic_mode: If True, generates random data (smoke test).
        synthetic_size: Spatial size of synthetic patches.
        synthetic_count: Number of synthetic samples.
        data_fraction: Fraction of training patches to use (train split only).
        subset_seed: Seed for choosing that fraction.
    """

    def __init__(
        self,
        root: str,
        split: str,
        config: dict,
        channels: Optional[List[int]] = None,
        input_mode: str = "channels",
        transform: Optional[Callable] = None,
        synthetic_mode: bool = False,
        synthetic_size: int = 64,
        synthetic_count: int = 8,
        data_fraction: float = 1.0,
        subset_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got '{split}'")

        self.split = split
        self.config = config
        self.channels = channels if channels is not None else _ALL_CHANNELS
        self.input_mode = input_mode
        self.n_input_channels = count_input_channels(input_mode, self.channels)
        self.transform = transform
        self.synthetic_mode = synthetic_mode
        self.synthetic_size = synthetic_size
        self.synthetic_count = synthetic_count

        if synthetic_mode:
            self.samples = list(range(synthetic_count))
            return

        data_cfg = config["data"]
        name = data_cfg["dataset"]
        self.array_dir = Path(root) / data_cfg["processed_v2_dir"] / name
        folds_path = Path(root) / data_cfg["datasets"][name]["folds_file"]
        self._require(folds_path)
        self.image_names = load_fold_images(folds_path, data_cfg["fold"], split)
        for image in self.image_names:
            for array in _ARRAYS:
                self._require(self._array_path(array, image))

        # A sample is (image name, crop); crop is None for a whole image.
        if split == "train":
            self.samples = self._list_patches(
                data_cfg["patch_size"], data_cfg["patch_stride"],
                data_cfg.get("patch_cover_edges", False),
            )
            if data_fraction < 1.0:
                self.samples = _subsample(self.samples, data_fraction, subset_seed)
        else:
            self.samples = [(image, None) for image in self.image_names]

    def _array_path(self, array: str, image: str) -> Path:
        return self.array_dir / array / f"{image}.npy"

    @staticmethod
    def _require(path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "Create the arrays with: python -m src.data.preprocess --dataset <name>"
            )

    def _list_patches(self, size: int, stride: int, cover_edges: bool) -> list:
        """List (image, crop) for all training patches."""
        samples = []
        for image in self.image_names:
            height, width = np.load(self._array_path("instances", image), mmap_mode="r").shape
            samples.extend(
                (image, (slice(y, y + size), slice(x, x + size)))
                for y, x in patch_origins(height, width, size, stride, cover_edges)
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.synthetic_mode:
            return self._generate_synthetic_sample(idx)
        return self._load_real_sample(*self.samples[idx])

    def _generate_synthetic_sample(self, idx: int) -> Dict[str, torch.Tensor]:
        """Random synthetic sample for smoke testing."""
        rng = np.random.default_rng()
        h = w = self.synthetic_size

        image = rng.random((self.n_input_channels, h, w)).astype(np.float32)
        semantic_mask = (rng.random((1, h, w)) > 0.5).astype(np.float32)
        sdf = rng.random((1, h, w)).astype(np.float32) * 2.0 - 1.0
        boundary = (rng.random((1, h, w)) > 0.8).astype(np.float32)
        instance_mask = np.zeros((h, w), dtype=np.int64)
        instance_mask[h // 4 : h // 2, w // 4 : w // 2] = 1
        instance_mask[h // 2 : 3 * h // 4, w // 2 : 3 * w // 4] = 2

        return {
            "image": torch.from_numpy(image),
            "semantic_mask": torch.from_numpy(semantic_mask),
            "sdf": torch.from_numpy(sdf),
            "boundary": torch.from_numpy(boundary),
            "instance_mask": torch.from_numpy(instance_mask),
            "image_name": f"Human_Synthetic_{idx:02d}",
        }

    def _load_real_sample(self, name: str, crop: Optional[tuple]) -> Dict[str, torch.Tensor]:
        """Load, augment (training only) and convert one sample."""
        region = crop if crop is not None else (slice(None), slice(None))
        rgb, instances, sdf, boundary = (
            np.array(np.load(self._array_path(array, name), mmap_mode="r")[region])
            for array in _ARRAYS
        )

        training = self.split == "train"
        if training:
            sample_seed = int(torch.randint(2**62, (1,)).item())
            photometric_seed, noise_seed, geometric_seed = (
                int(s) for s in np.random.SeedSequence(sample_seed).generate_state(3)
            )
            rgb = apply_photometric_to_raw(rgb, self.config, seed=photometric_seed)
        else:
            noise_seed = stable_name_seed(name)

        image = build_input(rgb, self.input_mode, self.channels, self.config, noise_seed)

        # One stack, so input and targets cannot get different transforms.
        # float32 represents instance labels exactly up to 2**24.
        stack = np.dstack([image, sdf, boundary, instances]).astype(np.float32)
        if training:
            stack = apply_geometric_to_stack(stack, self.config, seed=geometric_seed)
        planes = np.ascontiguousarray(stack.transpose(2, 0, 1))
        instances = planes[-1].astype(np.int64)

        sample = {
            "image": torch.from_numpy(planes[:-3].copy()),
            "semantic_mask": torch.from_numpy((instances > 0)[None].astype(np.float32)),
            "sdf": torch.from_numpy(planes[-3:-2].copy()),
            "boundary": torch.from_numpy(planes[-2:-1].copy()),
            "instance_mask": torch.from_numpy(instances),
            "image_name": name,
        }
        return self.transform(sample) if self.transform is not None else sample


def _subsample(samples: list, fraction: float, seed: Optional[int]) -> list:
    """Return a random subset in the original order, resampled per seed."""
    count = max(1, int(len(samples) * fraction))
    chosen = np.random.default_rng(seed).choice(len(samples), size=count, replace=False)
    return [samples[i] for i in np.sort(chosen)]
