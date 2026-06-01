"""Training loop with composable low-level functions and high-level Trainer class."""

import logging
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger

__all__ = [
    "train_one_step",
    "validate_one_step",
    "train_one_epoch",
    "validate",
    "Trainer",
]


def train_one_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    """Perform a single forward pass, backward pass, and optimizer step.

    Args:
        model: The neural network in training mode.
        batch: Dict with keys "image", "semantic_mask", "sdf", "boundary".
        loss_fn: Combined loss module. Expects (predictions, targets) dicts.
        optimizer: Optimizer with zeroed gradients (zero_grad called here).
        device: Device to move batch tensors to.

    Returns:
        Dict of loss component values as Python floats (detached):
        "total", "dice", "sdf", "boundary".
    """
    model.train()
    optimizer.zero_grad()

    image = batch["image"].to(device)
    targets = {
        "semantic_mask": batch["semantic_mask"].to(device),
        "sdf": batch["sdf"].to(device),
        "boundary": batch["boundary"].to(device),
    }

    predictions = model(image)
    loss_dict = loss_fn(predictions, targets)
    loss_dict["total"].backward()
    optimizer.step()

    return {k: v.item() for k, v in loss_dict.items()}


def validate_one_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Perform a single forward pass for validation (no backward).

    Args:
        model: The neural network in eval mode.
        batch: Dict with keys "image", "semantic_mask", "sdf", "boundary".
        loss_fn: Combined loss module.
        device: Device to move batch tensors to.

    Returns:
        Dict of loss component values as Python floats.
    """
    model.eval()
    with torch.no_grad():
        image = batch["image"].to(device)
        targets = {
            "semantic_mask": batch["semantic_mask"].to(device),
            "sdf": batch["sdf"].to(device),
            "boundary": batch["boundary"].to(device),
        }
        predictions = model(image)
        loss_dict = loss_fn(predictions, targets)

    return {k: v.item() for k, v in loss_dict.items()}


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    callbacks: Optional[List] = None,
) -> Dict[str, float]:
    """Train the model for one full epoch over the dataloader.

    Aggregates loss components by averaging over all batches.

    Args:
        model: The neural network.
        dataloader: Training DataLoader.
        loss_fn: Combined loss module.
        optimizer: Optimizer instance.
        device: Device for computation.
        callbacks: Optional list of Callback instances. Each batch calls
                   on_batch_end(batch_losses).

    Returns:
        Dict of averaged loss values for the epoch:
        "total", "dice", "sdf", "boundary".
    """
    accum: Dict[str, float] = {"total": 0.0, "dice": 0.0, "sdf": 0.0, "boundary": 0.0}
    num_batches = 0

    for batch in dataloader:
        step_losses = train_one_step(model, batch, loss_fn, optimizer, device)
        for k in accum:
            accum[k] += step_losses.get(k, 0.0)
        num_batches += 1

        if callbacks:
            for cb in callbacks:
                if hasattr(cb, "on_batch_end"):
                    cb.on_batch_end(step_losses)

    if num_batches == 0:
        return accum
    return {k: v / num_batches for k, v in accum.items()}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Run validation over the full dataloader and return averaged losses.

    Args:
        model: The neural network.
        dataloader: Validation DataLoader.
        loss_fn: Combined loss module.
        device: Device for computation.

    Returns:
        Dict of averaged validation loss values:
        "total", "dice", "sdf", "boundary".
    """
    accum: Dict[str, float] = {"total": 0.0, "dice": 0.0, "sdf": 0.0, "boundary": 0.0}
    num_batches = 0

    for batch in dataloader:
        step_losses = validate_one_step(model, batch, loss_fn, device)
        for k in accum:
            accum[k] += step_losses.get(k, 0.0)
        num_batches += 1

    if num_batches == 0:
        return accum
    return {k: v / num_batches for k, v in accum.items()}


class Trainer:
    """High-level training orchestrator.

    Wraps the low-level functions into a full training loop with
    optional callbacks, LR scheduling, and metric logging.

    Args:
        model: The neural network to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data. If None, skips validation.
        loss_fn: Combined loss module.
        optimizer: Optimizer instance.
        config: Configuration dict. Reads training.max_epochs,
                training.early_stopping_patience, training.device.
        callbacks: Optional list of Callback instances.
        scheduler: Optional LR scheduler updated at the end of each epoch.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: dict,
        callbacks: Optional[List] = None,
        scheduler=None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.config = config
        self.callbacks = callbacks or []
        self.scheduler = scheduler
        self.logger = get_logger(self.__class__.__name__)

        train_cfg = config.get("training", {})
        self.max_epochs: int = train_cfg.get("max_epochs", 100)
        device_str: str = train_cfg.get("device", "cpu")
        self.device = torch.device(device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu")
        self.model.to(self.device)

        self.history: Dict[str, List[float]] = {
            "train_total": [], "train_dice": [], "train_sdf": [], "train_boundary": [],
            "val_total": [], "val_dice": [], "val_sdf": [], "val_boundary": [],
        }

    def train(self) -> Dict[str, List[float]]:
        """Run the full training loop for max_epochs epochs.

        Returns:
            History dict mapping metric names to lists of per-epoch values.
        """
        for epoch in range(1, self.max_epochs + 1):
            for cb in self.callbacks:
                if hasattr(cb, "on_epoch_start"):
                    cb.on_epoch_start(epoch)

            train_losses = train_one_epoch(
                self.model, self.train_loader, self.loss_fn,
                self.optimizer, self.device, self.callbacks,
            )

            val_losses: Dict[str, float] = {}
            if self.val_loader is not None:
                val_losses = validate(
                    self.model, self.val_loader, self.loss_fn, self.device
                )

            for k in ["total", "dice", "sdf", "boundary"]:
                self.history[f"train_{k}"].append(train_losses.get(k, 0.0))
                if val_losses:
                    self.history[f"val_{k}"].append(val_losses.get(k, 0.0))

            if self.scheduler is not None:
                if hasattr(self.scheduler, "step"):
                    if hasattr(self.scheduler, "metrics"):
                        self.scheduler.step(val_losses.get("total", 0.0))
                    else:
                        self.scheduler.step()

            epoch_info = {"train": train_losses, "val": val_losses, "epoch": epoch}
            stop = False
            for cb in self.callbacks:
                if hasattr(cb, "on_epoch_end"):
                    result = cb.on_epoch_end(epoch_info)
                    if result == "stop":
                        stop = True

            self.logger.info(
                "Epoch %d/%d | train_loss=%.4f%s",
                epoch,
                self.max_epochs,
                train_losses.get("total", 0.0),
                f" | val_loss={val_losses.get('total', 0.0):.4f}" if val_losses else "",
            )

            if stop:
                self.logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        return self.history
