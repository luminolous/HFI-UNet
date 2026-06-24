"""CryoNuSeg dataset class for nucleus instance segmentation."""

import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["CryoNuSegDataset"]

_ALL_CHANNELS = list(range(6))


class CryoNuSegDataset(Dataset):
    """PyTorch Dataset for CryoNuSeg H&E nucleus segmentation.

    Supports two storage layouts on disk:

      on_the_fly=True (default, recommended):
          Preprocessing saves normalized RGB patches to data/processed/rgb/.
          __getitem__ applies Tier-2 photometric augmentation to the raw RGB,
          then computes 6-channel Hessian features on-the-fly, then applies
          Tier-1 geometric augmentation to all channels + GT simultaneously.
          Only active for the "train" split; val/test get deterministic channels.

      on_the_fly=False:
          Preprocessing saves pre-computed 6-channel tensors to
          data/processed/channels/. __getitem__ loads them and applies only
          Tier-1 geometric augmentation. No Tier-2 augmentation.

    input_mode controls what the image tensor contains:
      "channels" (default): C = len(channels) Hessian channels selected by index.
      "rgb":                 C = 3 raw normalized RGB channels (no Hessian).

    Splits:
      "train": training images (24 images from 7 organs after val carve-out).
      "val":   validation images (3 images from 1 held-out training organ).
      "test":  test images (6 images from 2 unseen organs; held-out for final eval).

    Returns per-sample dicts with keys:
        "image":          (C, H, W) float32 tensor.
        "semantic_mask":  (1, H, W) float32 tensor - binary nucleus mask.
        "sdf":            (1, H, W) float32 tensor - signed distance function.
        "boundary":       (1, H, W) float32 tensor - boundary map.
        "instance_mask":  (H, W) int64 tensor - per-instance integer labels.

    Args:
        root: Repository root directory containing data/.
        split: "train", "val", or "test".
        config: Configuration dictionary from get_config().
        channels: Channel indices to return (input_mode="channels" only).
                  Defaults to all 6: [0,1,2,3,4,5].
        input_mode: "channels" (Hessian features) or "rgb" (raw RGB).
        on_the_fly: Whether to compute Hessian channels on-the-fly (train split only).
        transform: Optional callable applied to the sample dict.
        synthetic_mode: If True, generates random data (for testing/smoke test).
        synthetic_size: Spatial size of synthetic patches.
        synthetic_count: Number of synthetic samples to generate.
        data_fraction: Fraction of training samples to use (train split only).
    """

    SPLIT_FILES = {
        "train": "train_ids.txt",
        "val": "val_ids.txt",
        "test": "test_ids.txt",
    }

    def __init__(
        self,
        root: str,
        split: str,
        config: dict,
        channels: Optional[List[int]] = None,
        input_mode: str = "channels",
        on_the_fly: bool = True,
        transform: Optional[Callable] = None,
        synthetic_mode: bool = False,
        synthetic_size: int = 64,
        synthetic_count: int = 8,
        data_fraction: float = 1.0,
        subset_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if split not in self.SPLIT_FILES:
            raise ValueError(f"split must be one of {list(self.SPLIT_FILES)}, got '{split}'")

        self.root = root
        self.split = split
        self.config = config
        self.channels = channels if channels is not None else _ALL_CHANNELS
        self.input_mode = input_mode
        self.on_the_fly = on_the_fly
        self.transform = transform
        self.synthetic_mode = synthetic_mode
        self.synthetic_size = synthetic_size
        self.synthetic_count = synthetic_count
        self.data_fraction = max(0.0, min(1.0, data_fraction))
        self.subset_seed = subset_seed

        if not synthetic_mode:
            self._validate_data_dir()
            all_ids = self._load_split_ids()
            if split == "train" and self.data_fraction < 1.0:
                n = max(1, int(len(all_ids) * self.data_fraction))
                # Resample the subset per seed so different seeds see different
                # training subsets (otherwise across-seed variance is biased low).
                rng = np.random.default_rng(self.subset_seed)
                idx = np.sort(rng.choice(len(all_ids), size=n, replace=False))
                all_ids = [all_ids[i] for i in idx]
            self.sample_ids = all_ids
        else:
            self.sample_ids = list(range(synthetic_count))

    def _validate_data_dir(self) -> None:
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
                "Run notebook 02_preprocess_dataset.ipynb to generate splits."
            )

    def _load_split_ids(self) -> list:
        splits_dir = os.path.join(self.root, "data", "splits")
        split_file = os.path.join(splits_dir, self.SPLIT_FILES[self.split])
        with open(split_file, "r", encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        return ids

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.synthetic_mode:
            return self._generate_synthetic_sample()
        return self._load_real_sample(self.sample_ids[idx])

    def _generate_synthetic_sample(self) -> Dict[str, torch.Tensor]:
        """Random synthetic sample for smoke testing."""
        rng = np.random.default_rng()
        h = w = self.synthetic_size

        if self.input_mode == "rgb":
            image = rng.random((3, h, w)).astype(np.float32)
        elif self.input_mode == "rgb_channels":
            image = rng.random((3 + len(self.channels), h, w)).astype(np.float32)
        else:
            image_full = rng.random((6, h, w)).astype(np.float32)
            image = image_full[self.channels]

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
        }

    def _load_real_sample(self, sample_id: str) -> Dict[str, torch.Tensor]:
        """Load a preprocessed sample from disk.

        For on_the_fly=True (train split): loads RGB, applies photometric
        augmentation, computes Hessian channels, then applies geometric aug.
        For val/test or on_the_fly=False: loads deterministic channels.
        For input_mode="rgb": always returns raw RGB (3 channels).
        """
        processed_dir = os.path.join(self.root, "data", "processed")
        sdf_dir = os.path.join(processed_dir, "sdf")
        boundary_dir = os.path.join(processed_dir, "boundary")
        instance_dir = os.path.join(processed_dir, "instances")

        sdf = np.load(os.path.join(sdf_dir, f"{sample_id}.npy"))
        boundary = np.load(os.path.join(boundary_dir, f"{sample_id}.npy"))
        instance_mask = np.load(os.path.join(instance_dir, f"{sample_id}.npy"))
        semantic_mask = (instance_mask > 0).astype(np.float32)

        aug_cfg = self.config.get("augmentation", {})
        use_on_the_fly = self.on_the_fly and self.split == "train"

        if self.input_mode == "rgb":
            rgb_dir = os.path.join(processed_dir, "rgb")
            rgb = np.load(os.path.join(rgb_dir, f"{sample_id}.npy"))
            if rgb.ndim == 3 and rgb.shape[-1] == 3:
                rgb = rgb.transpose(2, 0, 1)   # HWC -> CHW
            image = rgb.astype(np.float32)

        elif self.input_mode == "rgb_channels":
            # RGB (3ch) concatenated with the selected Hessian channels -> (3+k, H, W).
            # Tests Hessian as features ADDED on top of colour (true "injection"),
            # not as a replacement for RGB.
            from src.features.channel_builder import build_six_channels

            rgb_dir = os.path.join(processed_dir, "rgb")
            rgb_hwc = np.load(os.path.join(rgb_dir, f"{sample_id}.npy"))
            if rgb_hwc.ndim == 3 and rgb_hwc.shape[0] == 3:
                rgb_hwc = rgb_hwc.transpose(1, 2, 0)  # CHW -> HWC

            if use_on_the_fly:
                from src.data.augmentation import apply_photometric_to_raw

                rgb_hwc = apply_photometric_to_raw(rgb_hwc, self.config)
                ch_chw = build_six_channels(
                    rgb_hwc, self.config, channels=self.channels
                ).transpose(2, 0, 1)
            else:
                # val/test: deterministic precomputed channels
                channels_dir = os.path.join(processed_dir, "channels")
                prec = np.load(os.path.join(channels_dir, f"{sample_id}.npy"))
                if prec.ndim == 3 and prec.shape[-1] == 6:
                    prec = prec.transpose(2, 0, 1)  # HWC -> CHW
                ch_chw = prec[self.channels].astype(np.float32)

            rgb_chw = rgb_hwc.transpose(2, 0, 1).astype(np.float32)   # (3, H, W)
            image = np.concatenate([rgb_chw, ch_chw.astype(np.float32)], axis=0)

        elif use_on_the_fly:
            # Tier-2: load RGB, augment photometrically, recompute Hessian channels
            from src.data.augmentation import apply_photometric_to_raw
            from src.features.channel_builder import build_six_channels

            rgb_dir = os.path.join(processed_dir, "rgb")
            rgb_hwc = np.load(os.path.join(rgb_dir, f"{sample_id}.npy"))
            if rgb_hwc.ndim == 3 and rgb_hwc.shape[0] == 3:
                rgb_hwc = rgb_hwc.transpose(1, 2, 0)  # CHW -> HWC

            rgb_aug = apply_photometric_to_raw(rgb_hwc, self.config)
            # Build ONLY the requested channels (in order) so subset variants
            # (e.g. channels=[0]) skip the unused Hessian work each sample.
            channels_hwc = build_six_channels(rgb_aug, self.config, channels=self.channels)
            image = channels_hwc.transpose(2, 0, 1)   # (C, H, W), already ordered

        else:
            # Pre-computed 6-channel mode (on_the_fly=False or val/test split)
            channels_dir = os.path.join(processed_dir, "channels")
            img_raw = np.load(os.path.join(channels_dir, f"{sample_id}.npy"))
            if img_raw.ndim == 3 and img_raw.shape[-1] == 6:
                img_raw = img_raw.transpose(2, 0, 1)   # HWC -> CHW
            image = img_raw[self.channels].astype(np.float32)

        # Tier-1 geometric augmentation (train split only)
        if self.split == "train" and aug_cfg.get("geometric"):
            image, sdf, semantic_mask, boundary = self._apply_geometric_aug(
                image, sdf, semantic_mask, boundary, aug_cfg
            )

        sample = {
            "image": torch.from_numpy(image.astype(np.float32)),
            "semantic_mask": torch.from_numpy(semantic_mask[None].astype(np.float32)),
            "sdf": torch.from_numpy(sdf[None].astype(np.float32)),
            "boundary": torch.from_numpy(boundary[None].astype(np.float32)),
            "instance_mask": torch.from_numpy(instance_mask.astype(np.int64)),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    def _apply_geometric_aug(
        self,
        image: np.ndarray,
        sdf: np.ndarray,
        semantic: np.ndarray,
        boundary: np.ndarray,
        aug_cfg: dict,
    ):
        """Apply Tier-1 geometric augmentation to all channels + GT simultaneously."""
        try:
            from src.data.augmentation import get_geometric_transform
        except ImportError:
            return image, sdf, semantic, boundary

        transform = get_geometric_transform({"augmentation": aug_cfg})
        h, w = image.shape[1], image.shape[2]
        n_ch = image.shape[0]

        # albumentations expects HWC, additional_targets also HWC
        img_hwc = image[0].astype(np.float32)  # first channel as "image"
        extra = {}
        for i in range(1, n_ch):
            extra[f"ch{i+1}"] = image[i].astype(np.float32)
        extra["sdf"] = sdf.astype(np.float32)
        extra["semantic_mask"] = semantic.astype(np.float32)
        extra["boundary"] = boundary.astype(np.float32)

        # Build transform with correct additional_targets
        import albumentations as A
        geo = aug_cfg.get("geometric", {})
        add_targets = {k: "image" for k in extra}
        t = A.Compose(
            [
                A.HorizontalFlip(p=geo.get("hflip_prob", 0.5)),
                A.VerticalFlip(p=geo.get("vflip_prob", 0.5)),
                A.RandomRotate90(p=geo.get("rotate90_prob", 0.5)),
            ],
            additional_targets=add_targets,
        )
        result = t(image=img_hwc, **extra)

        image_out = np.stack(
            [result["image"]] + [result[f"ch{i+1}"] for i in range(1, n_ch)],
            axis=0,
        )
        return (
            image_out,
            result["sdf"],
            result["semantic_mask"],
            result["boundary"],
        )
