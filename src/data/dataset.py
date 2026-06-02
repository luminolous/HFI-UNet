"""CryoNuSeg dataset class for nucleus instance segmentation."""

import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["CryoNuSegDataset"]

# All 6 channel indices, used as the default when no selection is specified
_ALL_CHANNELS = list(range(6))


class CryoNuSegDataset(Dataset):
    """PyTorch Dataset for CryoNuSeg H&E nucleus segmentation.

    In normal mode, loads pre-computed 6-channel tensors, SDF, boundary,
    and instance masks from data/processed/. Set synthetic_mode=True to
    generate random tensors for smoke testing without real data.

    The 'channels' parameter controls which of the 6 Hessian channels are
    returned. Indices map to:
        0 = Original H&E
        1 = Local Maxima Map
        2 = Saddle Point Map
        3 = Hessian Determinant
        4 = SDF Approximation
        5 = Eigenvalue Ratio

    Returns per-sample dicts with keys:
        "image": (C, H, W) float32 tensor where C = len(channels).
        "semantic_mask": (1, H, W) float32 tensor - binary nucleus mask.
        "sdf": (1, H, W) float32 tensor - signed distance function.
        "boundary": (1, H, W) float32 tensor - boundary probability map.
        "instance_mask": (H, W) int64 tensor - per-instance integer labels.

    Args:
        root: Repository root directory containing data/ and configs/.
        split: Dataset split, either "train" or "test".
        config: Configuration dictionary (from get_config()).
        channels: List of channel indices to return. Defaults to all 6.
        transform: Optional callable applied to the sample dict.
        synthetic_mode: If True, generates random data for testing.
                        Ignores root and split.
        synthetic_size: Spatial size of synthetic patches (H=W).
        synthetic_count: Number of synthetic samples to generate.
        data_fraction: Fraction of training samples to use (0.0, 1.0].
                       Only applied to the "train" split.
    """

    SPLIT_FILES = {
        "train": "train_ids.txt",
        "test": "test_ids.txt",
    }

    def __init__(
        self,
        root: str,
        split: str,
        config: dict,
        channels: Optional[List[int]] = None,
        transform: Optional[Callable] = None,
        synthetic_mode: bool = False,
        synthetic_size: int = 64,
        synthetic_count: int = 8,
        data_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        self.root = root
        self.split = split
        self.config = config
        self.channels = channels if channels is not None else _ALL_CHANNELS
        self.transform = transform
        self.synthetic_mode = synthetic_mode
        self.synthetic_size = synthetic_size
        self.synthetic_count = synthetic_count
        self.data_fraction = max(0.0, min(1.0, data_fraction))

        if not synthetic_mode:
            self._validate_data_dir()
            all_ids = self._load_split_ids()
            if split == "train" and self.data_fraction < 1.0:
                n = max(1, int(len(all_ids) * self.data_fraction))
                all_ids = all_ids[:n]
            self.sample_ids = all_ids
        else:
            self.sample_ids = list(range(synthetic_count))

    def _validate_data_dir(self) -> None:
        """Raise FileNotFoundError with a helpful message if data is missing."""
        processed_dir = os.path.join(self.root, "data", "processed")
        splits_dir = os.path.join(self.root, "data", "splits")
        split_file = os.path.join(splits_dir, self.SPLIT_FILES[self.split])

        if not os.path.isdir(processed_dir):
            raise FileNotFoundError(
                f"Processed data directory not found: {processed_dir}\n"
                "Run notebook 02_preprocess_dataset.ipynb to generate it."
            )
        if not os.path.isfile(split_file):
            raise FileNotFoundError(
                f"Split file not found: {split_file}\n"
                "Expected file listing sample IDs, one per line.\n"
                "Place the CryoNuSeg dataset in data/raw/cryonuseg/ "
                "and run notebook 02_preprocess_dataset.ipynb."
            )

    def _load_split_ids(self) -> list:
        """Load sample IDs from the split file."""
        splits_dir = os.path.join(self.root, "data", "splits")
        split_file = os.path.join(splits_dir, self.SPLIT_FILES[self.split])
        with open(split_file, "r", encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        return ids

    def __len__(self) -> int:
        """Return number of samples in the split."""
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return one sample as a dict of tensors.

        Args:
            idx: Integer index in [0, len(self)).

        Returns:
            Dict with keys "image", "semantic_mask", "sdf", "boundary",
            "instance_mask".
        """
        if self.synthetic_mode:
            return self._generate_synthetic_sample()
        return self._load_real_sample(self.sample_ids[idx])

    def _generate_synthetic_sample(self) -> Dict[str, torch.Tensor]:
        """Create a random synthetic sample for smoke testing.

        Returns:
            Dict of tensors. Image shape is (len(channels), H, W).
        """
        rng = np.random.default_rng()
        h = w = self.synthetic_size

        # Generate all 6 channels then select the requested subset
        image_full = rng.random((6, h, w)).astype(np.float32)
        image = image_full[self.channels]

        semantic_mask = (rng.random((1, h, w)) > 0.5).astype(np.float32)
        sdf = (rng.random((1, h, w)).astype(np.float32) * 2.0 - 1.0)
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
        }

    def _load_real_sample(self, sample_id: str) -> Dict[str, torch.Tensor]:
        """Load a real pre-processed sample from disk.

        Args:
            sample_id: String identifier for the sample (matches filename).

        Returns:
            Dict of tensors.
        """
        processed_dir = os.path.join(self.root, "data", "processed")
        channels_dir = os.path.join(processed_dir, "channels")
        sdf_dir = os.path.join(processed_dir, "sdf")
        boundary_dir = os.path.join(processed_dir, "boundary")
        instance_dir = os.path.join(processed_dir, "instances")

        image = np.load(os.path.join(channels_dir, f"{sample_id}.npy"))
        sdf = np.load(os.path.join(sdf_dir, f"{sample_id}.npy"))
        boundary = np.load(os.path.join(boundary_dir, f"{sample_id}.npy"))
        instance_mask = np.load(os.path.join(instance_dir, f"{sample_id}.npy"))

        semantic_mask = (instance_mask > 0).astype(np.float32)

        if image.ndim == 3 and image.shape[-1] == 6:
            image = image.transpose(2, 0, 1)   # HWC -> CHW

        # Select only the requested channels
        image = image[self.channels]

        sample = {
            "image": torch.from_numpy(image.astype(np.float32)),
            "semantic_mask": torch.from_numpy(semantic_mask[None]),
            "sdf": torch.from_numpy(sdf[None].astype(np.float32)),
            "boundary": torch.from_numpy(boundary[None].astype(np.float32)),
            "instance_mask": torch.from_numpy(instance_mask.astype(np.int64)),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
