"""Factory functions that wire a per-experiment config into training components.

These are internal helpers used by scenario_runner.py. They are not part of
the public API -- use run.py / run_scenario() as the entry point.
"""

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import CryoNuSegDataset
from src.features.input_builder import count_input_channels
from src.losses.combined_loss import CombinedLoss
from src.models.unet_base import UNetBase
from src.models.unet_multihead import UNetMultiHead
from src.training.lr_scheduler import get_scheduler
from src.utils.logger import get_logger

logger = get_logger("train_pipeline")


class _BaselineWrapper(nn.Module):
    """Wraps UNetBase to return the predictions dict expected by Trainer/CombinedLoss.

    UNetBase returns a plain tensor; CombinedLoss expects
    {"semantic", "sdf", "boundary"}. This wrapper fills in zero tensors for
    the heads the baseline doesn't have. predictions_to_instances detects zero
    SDF and falls back to DT-watershed on the semantic head.
    """

    def __init__(self, model: UNetBase) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        semantic = self.model(x)
        zeros = torch.zeros_like(semantic)
        return {"semantic": semantic, "sdf": zeros, "boundary": zeros}


def build_dataloader(
    config: dict,
    split: str,
    data_fraction: float = 1.0,
    seed: Optional[int] = None,
) -> DataLoader:
    """Build a single DataLoader for the given split.

    The train loader yields patches in batches of training.batch_size. The val
    and test loaders yield whole images one at a time, since image sizes may
    differ and a batch of whole images may not fit in GPU memory. In synthetic
    mode all splits use training.batch_size.

    Args:
        config: Per-experiment config dict.
        split: "train", "val", or "test".
        data_fraction: Fraction of train samples to use (train split only).
        seed: Seed for per-seed train-subset resampling (train split only).

    Returns:
        Configured DataLoader.
    """
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    input_mode: str = model_cfg.get("input", "channels")
    channels: List[int] = model_cfg.get("channels", list(range(6)))
    workers_key = "num_workers" if split == "train" else "eval_num_workers"
    num_workers: int = train_cfg.get(workers_key, 0)
    synthetic_mode: bool = data_cfg.get("synthetic_mode", False)
    synthetic_size: int = data_cfg.get("synthetic_size", 64)
    synthetic_count: int = data_cfg.get("synthetic_count", 8)
    whole_images = split != "train" and not synthetic_mode
    batch_size: int = 1 if whole_images else train_cfg.get("batch_size", 8)

    fraction = data_fraction if split == "train" else 1.0
    shuffle = split == "train"

    ds = CryoNuSegDataset(
        root=os.path.abspath("."),
        split=split,
        config=config,
        channels=channels,
        input_mode=input_mode,
        synthetic_mode=synthetic_mode,
        synthetic_size=synthetic_size,
        synthetic_count=synthetic_count,
        data_fraction=fraction,
        subset_seed=seed,
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    # With workers, keep them alive across epochs (no respawn + re-import cost)
    # and prefetch more batches so the GPU is not starved while the CPU builds
    # on-the-fly Hessian channels.
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = train_cfg.get("prefetch_factor", 4)

    return DataLoader(ds, **loader_kwargs)


def build_dataloaders(config: dict, data_fraction: float = 1.0) -> Tuple[DataLoader, DataLoader]:
    """Build train and val DataLoaders from config.

    Args:
        config: Per-experiment config dict.
        data_fraction: Fraction of training samples to use.

    Returns:
        (train_loader, val_loader).
    """
    return (
        build_dataloader(config, "train", data_fraction),
        build_dataloader(config, "val"),
    )


def build_model(config: dict) -> nn.Module:
    """Build model from config.

    model.type:  "multihead" (proposed) | "base" (baseline wrapper)
    model.input: one of src.features.input_builder.INPUT_MODES
    model.channels: list of int (unused when input="rgb")

    in_channels is computed from model.input and model.channels.

    Args:
        config: Per-experiment config dict.

    Returns:
        nn.Module ready for forward().
    """
    model_cfg = config.get("model", {})
    model_type: str = model_cfg.get("type", "multihead").lower()
    input_mode: str = model_cfg.get("input", "channels")
    channels: List[int] = model_cfg.get("channels", list(range(6)))

    in_channels = count_input_channels(input_mode, channels)

    base_filters: int = model_cfg.get("base_filters", 64)
    num_levels: int = model_cfg.get("num_levels", 4)
    use_bn: bool = model_cfg.get("use_batch_norm", True)

    logger.info(
        "Model: type=%s  input=%s  channels=%s  in_channels=%d",
        model_type, input_mode, "rgb" if input_mode == "rgb" else channels, in_channels,
    )

    if model_type == "base":
        base = UNetBase(
            in_channels=in_channels,
            base_filters=base_filters,
            num_levels=num_levels,
            use_bn=use_bn,
        )
        return _BaselineWrapper(base)

    return UNetMultiHead(
        in_channels=in_channels,
        base_filters=base_filters,
        num_levels=num_levels,
        use_bn=use_bn,
    )


def build_loss(config: dict) -> nn.Module:
    """Build CombinedLoss from config.

    Args:
        config: Per-experiment config dict.

    Returns:
        CombinedLoss instance.
    """
    loss_cfg = config.get("loss", {})
    return CombinedLoss(
        dice_weight=loss_cfg.get("dice_weight", 0.4),
        sdf_weight=loss_cfg.get("sdf_weight", 0.4),
        boundary_weight=loss_cfg.get("boundary_weight", 0.2),
        sdf_loss_type=loss_cfg.get("sdf_loss_type", "l1"),
        boundary_pos_weight=loss_cfg.get("boundary_pos_weight", 5.0),
        dice_smooth=loss_cfg.get("dice_smooth", 1.0),
        sdf_near_boundary_weight=loss_cfg.get("sdf_near_boundary_weight", 4.0),
        sdf_boundary_band=loss_cfg.get("sdf_boundary_band", 0.2),
    )


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Build optimizer from config.

    Supports "adam" and "sgd".

    Args:
        model: The model whose parameters will be optimized.
        config: Per-experiment config dict.

    Returns:
        Configured optimizer.
    """
    train_cfg = config.get("training", {})
    lr: float = train_cfg.get("learning_rate", 1e-3)
    opt_name: str = train_cfg.get("optimizer", "adam").lower()

    if opt_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(train_cfg.get("adam_beta1", 0.9), train_cfg.get("adam_beta2", 0.999)),
            eps=train_cfg.get("adam_eps", 1e-8),
        )
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    raise ValueError(f"Unknown optimizer '{opt_name}'. Supported: 'adam', 'sgd'.")
