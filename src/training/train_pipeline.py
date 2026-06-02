"""Factory functions that wire a config dict into all training components.

Usage
-----
From Python:
    from src.training.train_pipeline import run_training
    from src.utils.config_loader import get_config

    config = get_config('configs/experiment_1_ablation.yaml')
    history = run_training(config)

From the command line:
    python train.py --config configs/experiment_1_ablation.yaml
    python train.py --config configs/experiment_1_ablation.yaml --channels 0,1,2
"""

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import CryoNuSegDataset
from src.losses.combined_loss import CombinedLoss
from src.models.unet_base import UNetBase
from src.models.unet_multihead import UNetMultiHead
from src.training.callbacks import EarlyStopping, LoggingCallback, ModelCheckpoint
from src.training.lr_scheduler import get_scheduler
from src.training.trainer import Trainer
from src.utils.io import ensure_dir
from src.utils.logger import get_logger
from src.utils.seed import set_seed

__all__ = [
    "build_dataloaders",
    "build_model",
    "build_loss",
    "build_optimizer",
    "run_training",
]

logger = get_logger("train_pipeline")


class _BaselineWrapper(nn.Module):
    """Wraps UNetBase to return a predictions dict.

    UNetBase returns a plain tensor; CombinedLoss and Trainer expect a dict
    with keys 'semantic', 'sdf', 'boundary'. This wrapper bridges the gap
    so model.type='base' works with the same Trainer as model.type='multihead'.
    """

    def __init__(self, model: UNetBase) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        semantic = self.model(x)
        zeros = torch.zeros_like(semantic)
        return {"semantic": semantic, "sdf": zeros, "boundary": zeros}


def build_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader]:
    """Build train and val DataLoaders from config.

    Reads model.channels for channel selection and data.data_fraction for
    training set subsampling (used in Experiment 2).

    Args:
        config: Full config dict from get_config().

    Returns:
        Tuple of (train_loader, val_loader).
    """
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    channels: List[int] = model_cfg.get("channels", list(range(6)))
    data_fraction: float = data_cfg.get("data_fraction", 1.0)
    batch_size: int = train_cfg.get("batch_size", 8)
    num_workers: int = train_cfg.get("num_workers", 0)

    repo_root = os.path.abspath(".")

    train_ds = CryoNuSegDataset(
        root=repo_root,
        split="train",
        config=config,
        channels=channels,
        data_fraction=data_fraction,
    )
    val_ds = CryoNuSegDataset(
        root=repo_root,
        split="test",
        config=config,
        channels=channels,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def build_model(config: dict) -> nn.Module:
    """Build model from config.

    model.type controls the architecture:
        "multihead"  ->  UNetMultiHead (proposed, 3 output heads)
        "base"       ->  UNetBase wrapped in _BaselineWrapper (1 head)

    model.channels controls the input:
        in_channels is set automatically to len(model.channels).

    Args:
        config: Full config dict.

    Returns:
        nn.Module ready to call forward() on.
    """
    model_cfg = config.get("model", {})
    model_type: str = model_cfg.get("type", "multihead").lower()
    channels: List[int] = model_cfg.get("channels", list(range(6)))
    in_channels: int = len(channels)
    base_filters: int = model_cfg.get("base_filters", 64)
    num_levels: int = model_cfg.get("num_levels", 4)
    use_bn: bool = model_cfg.get("use_batch_norm", True)

    logger.info(
        "Model: type=%s  channels=%s  in_channels=%d",
        model_type, channels, in_channels,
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
        config: Full config dict.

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
    )


def build_optimizer(
    model: nn.Module, config: dict
) -> torch.optim.Optimizer:
    """Build optimizer from config.

    Supports 'adam' and 'sgd'. Reads all optimizer hyperparameters from
    the training section of config.

    Args:
        model: The model whose parameters will be optimized.
        config: Full config dict.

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
            betas=(
                train_cfg.get("adam_beta1", 0.9),
                train_cfg.get("adam_beta2", 0.999),
            ),
            eps=train_cfg.get("adam_eps", 1e-8),
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4
        )
    raise ValueError(
        f"Unknown optimizer '{opt_name}'. Supported: 'adam', 'sgd'."
    )


def run_training(config: dict) -> Dict[str, list]:
    """Wire all components from config and run the full training loop.

    This is the single entry point for any training run. All setup
    (dataset, model, loss, optimizer, scheduler, callbacks) is derived
    from the config dict, so swapping experiments only requires a
    different config file.

    Args:
        config: Full config dict, typically from get_config().

    Returns:
        History dict with per-epoch loss lists, e.g.:
            {
              "train_total": [...],
              "val_total":   [...],
              "train_dice":  [...],
              ...
            }
    """
    train_cfg = config.get("training", {})

    set_seed(train_cfg.get("seed", 42))

    logger.info("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(config)
    logger.info(
        "Train: %d samples | Val: %d samples",
        len(train_loader.dataset),
        len(val_loader.dataset),
    )

    logger.info("Building model...")
    model = build_model(config)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Total parameters: %s", f"{n_params:,}")

    loss_fn = build_loss(config)
    optimizer = build_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)

    checkpoint_dir = train_cfg.get("checkpoint_dir", "outputs/checkpoints")
    ensure_dir(checkpoint_dir)
    ensure_dir(train_cfg.get("log_dir", "outputs/logs"))

    callbacks = [
        EarlyStopping(
            patience=train_cfg.get("early_stopping_patience", 20),
            monitor="total",
            mode="min",
        ),
        ModelCheckpoint(
            save_dir=checkpoint_dir,
            save_best_only=True,
            monitor="total",
        ),
        LoggingCallback(log_every=1),
    ]

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        config=config,
        callbacks=callbacks,
        scheduler=scheduler,
    )

    logger.info("Starting training...")
    history = trainer.train()
    logger.info("Training complete.")

    return history
