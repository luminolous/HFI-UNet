"""Training loop with composable low-level functions and high-level Trainer class."""

import logging
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation import compute_all_metrics_single
from src.inference.watershed_postprocess import predictions_to_instances
from src.utils.logger import get_logger

logger = get_logger("trainer")

__all__ = [
    "Trainer",
    "train_one_step",
    "validate_one_step",
    "train_one_epoch",
    "validate",
]


def train_one_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Single forward/backward/optimizer step. Returns loss components as floats.

    When use_amp is True (CUDA only), the model forward runs under autocast
    (fp16) and gradients are scaled. The loss itself is computed in fp32:
    BoundaryLoss uses a manual log() whose eps would underflow in fp16, so
    predictions are cast back to float before the loss.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    image = batch["image"].to(device, non_blocking=True)
    targets = {
        "semantic_mask": batch["semantic_mask"].to(device, non_blocking=True),
        "sdf": batch["sdf"].to(device, non_blocking=True),
        "boundary": batch["boundary"].to(device, non_blocking=True),
    }

    with torch.autocast(device_type=device.type, enabled=use_amp):
        predictions = model(image)
    # Loss in fp32 (autocast disabled) for numerical safety.
    predictions = {k: v.float() for k, v in predictions.items()}
    loss_dict = loss_fn(predictions, targets)

    if scaler is not None and use_amp:
        scaler.scale(loss_dict["total"]).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss_dict["total"].backward()
        optimizer.step()

    return {k: v.item() for k, v in loss_dict.items()}


def validate_one_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Single forward pass under no_grad. Returns loss components as floats.

    Does not call backward or step, so no gradients are accumulated. Useful
    for per-batch validation and EDA without touching the optimizer.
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
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Train one epoch and return averaged loss components."""
    accum: Dict[str, float] = {"total": 0.0, "dice": 0.0, "sdf": 0.0, "boundary": 0.0}
    n = 0

    for batch in dataloader:
        step_losses = train_one_step(
            model, batch, loss_fn, optimizer, device, scaler=scaler, use_amp=use_amp
        )
        for k in accum:
            accum[k] += step_losses.get(k, 0.0)
        n += 1

        if callbacks:
            for cb in callbacks:
                if hasattr(cb, "on_batch_end"):
                    cb.on_batch_end(step_losses)

    if n == 0:
        return accum
    return {k: v / n for k, v in accum.items()}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    config: dict,
) -> Dict[str, float]:
    """Validation pass returning both loss components and instance metrics.

    For each batch computes:
      - Loss components ("total", "dice", "sdf", "boundary")
      - Per-image AJI, PQ, SQ, RQ, Dice, BoundaryF1 (averaged over images)

    Instance metrics use val_aji, val_pq, ... keys to distinguish from loss components.

    Args:
        model: Neural network in eval mode.
        dataloader: Validation DataLoader. Batches must include "instance_mask".
        loss_fn: Combined loss module.
        device: Computation device.
        config: Full config dict. Passed to predictions_to_instances for postprocessing.

    Returns:
        Dict with keys: "total", "dice", "sdf", "boundary" (losses),
        plus "val_aji", "val_pq", "val_sq", "val_rq", "val_dice", "val_boundary_f1".
    """
    loss_accum: Dict[str, float] = {"total": 0.0, "dice": 0.0, "sdf": 0.0, "boundary": 0.0}
    metric_accum: Dict[str, float] = {
        "val_aji": 0.0, "val_pq": 0.0, "val_sq": 0.0, "val_rq": 0.0,
        "val_dice": 0.0, "val_boundary_f1": 0.0,
    }
    n_batches = 0
    n_images = 0

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            image = batch["image"].to(device)
            targets = {
                "semantic_mask": batch["semantic_mask"].to(device),
                "sdf": batch["sdf"].to(device),
                "boundary": batch["boundary"].to(device),
            }
            predictions = model(image)
            loss_dict = loss_fn(predictions, targets)

            for k in loss_accum:
                loss_accum[k] += loss_dict[k].item()
            n_batches += 1

            # Per-image instance metrics
            bs = image.shape[0]
            for b in range(bs):
                pred_b = {k: v[b : b + 1] for k, v in predictions.items()}
                gt_inst = batch["instance_mask"][b].numpy()

                try:
                    pred_inst = predictions_to_instances(pred_b, config)
                    m = compute_all_metrics_single(pred_inst, gt_inst)
                    metric_accum["val_aji"] += m["aji"]
                    metric_accum["val_pq"] += m["pq"]
                    metric_accum["val_sq"] += m["sq"]
                    metric_accum["val_rq"] += m["rq"]
                    metric_accum["val_dice"] += m["dice"]
                    metric_accum["val_boundary_f1"] += m["boundary_f1"]
                except Exception as exc:
                    # Count as a zero-metric image (a failed prediction is a
                    # genuine failure) but surface it -- silent swallowing hid
                    # postprocessing bugs and unfairly penalized variants that
                    # threw more often.
                    logger.warning("val instance metric failed for one image: %s", exc)
                n_images += 1

    result = {k: v / max(1, n_batches) for k, v in loss_accum.items()}
    result.update({k: v / max(1, n_images) for k, v in metric_accum.items()})
    return result


class Trainer:
    """High-level training orchestrator.

    Wraps the training and validation loops into a full training pipeline with
    optional callbacks, LR scheduling, and metric logging.

    Args:
        model: The neural network to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data. If None, skips validation.
        loss_fn: Combined loss module.
        optimizer: Optimizer instance.
        config: Configuration dict. Reads training.max_epochs, training.device.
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
        self.device = torch.device(
            device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu"
        )
        self.model.to(self.device)

        # Mixed precision: only on CUDA, opt-out via training.amp: false.
        self.use_amp: bool = (
            bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        )
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        except (AttributeError, TypeError):  # older torch
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.history: Dict[str, List[float]] = {
            # Training loss components
            "train_loss": [], "train_dice_loss": [], "train_sdf_loss": [], "train_boundary_loss": [],
            # Validation loss components
            "val_loss": [], "val_dice_loss": [], "val_sdf_loss": [], "val_boundary_loss": [],
            # Validation instance metrics (used for early stopping and checkpointing)
            "val_aji": [], "val_pq": [], "val_sq": [], "val_rq": [],
            "val_dice": [], "val_boundary_f1": [],
        }

    def _current_lr(self) -> Optional[float]:
        try:
            return self.optimizer.param_groups[0]["lr"]
        except (IndexError, KeyError):
            return None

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
                scaler=self.scaler, use_amp=self.use_amp,
            )

            val_results: Dict[str, float] = {}
            if self.val_loader is not None:
                val_results = validate(
                    self.model, self.val_loader, self.loss_fn, self.device, self.config
                )

            # Record training losses
            self.history["train_loss"].append(train_losses.get("total", 0.0))
            self.history["train_dice_loss"].append(train_losses.get("dice", 0.0))
            self.history["train_sdf_loss"].append(train_losses.get("sdf", 0.0))
            self.history["train_boundary_loss"].append(train_losses.get("boundary", 0.0))

            if val_results:
                self.history["val_loss"].append(val_results.get("total", 0.0))
                self.history["val_dice_loss"].append(val_results.get("dice", 0.0))
                self.history["val_sdf_loss"].append(val_results.get("sdf", 0.0))
                self.history["val_boundary_loss"].append(val_results.get("boundary", 0.0))
                for mk in ("val_aji", "val_pq", "val_sq", "val_rq", "val_dice", "val_boundary_f1"):
                    self.history[mk].append(val_results.get(mk, 0.0))

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    # Plateau scheduler steps on the monitored value. Factory
                    # builds it with mode="min", so feed it the val loss.
                    self.scheduler.step(val_results.get("total", 0.0))
                else:
                    self.scheduler.step()

            lr = self._current_lr()
            epoch_info = {
                "epoch": epoch,
                "train": train_losses,
                "val": val_results,
                "lr": lr,
            }
            stop = False
            for cb in self.callbacks:
                if hasattr(cb, "on_epoch_end"):
                    result = cb.on_epoch_end(epoch_info)
                    if result == "stop":
                        stop = True

            if stop:
                self.logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        return self.history
