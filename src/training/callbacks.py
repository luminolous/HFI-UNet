"""Training callbacks for early stopping, checkpointing, and logging."""

import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.utils.io import ensure_dir
from src.utils.logger import get_logger

__all__ = ["Callback", "EarlyStopping", "ModelCheckpoint", "LoggingCallback"]


class Callback:
    """Base class for training callbacks.

    Subclass and override the relevant hooks. All hooks are optional.
    """

    def on_epoch_start(self, epoch: int) -> None:
        """Called at the beginning of each epoch.

        Args:
            epoch: Current epoch number (1-indexed).
        """

    def on_epoch_end(self, info: Dict) -> Optional[str]:
        """Called at the end of each epoch with metrics.

        Args:
            info: Dict with keys "epoch", "train" (loss dict), "val" (loss dict).

        Returns:
            Return the string "stop" to signal early stopping to the Trainer.
            Return None to continue training.
        """

    def on_batch_end(self, losses: Dict[str, float]) -> None:
        """Called after each training batch with the batch loss components.

        Args:
            losses: Dict with keys "total", "dice", "sdf", "boundary".
        """


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change in monitored metric to count as improvement.
        monitor: Metric key to watch. Looks in val losses first, then train.
                 E.g. "total" monitors val_loss total.
        mode: "min" to stop when metric stops decreasing (default for loss),
              "max" to stop when metric stops increasing (for accuracy/AJI).
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-4,
        monitor: str = "total",
        mode: str = "min",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode

        self.best_value: Optional[float] = None
        self.wait: int = 0
        self._is_better = (lambda a, b: a < b - min_delta) if mode == "min" else (lambda a, b: a > b + min_delta)

    def on_epoch_end(self, info: Dict) -> Optional[str]:
        """Check metric and increment patience counter.

        Args:
            info: Epoch info dict from Trainer.

        Returns:
            "stop" if patience is exhausted, else None.
        """
        val_losses = info.get("val", {})
        train_losses = info.get("train", {})
        current = val_losses.get(self.monitor, train_losses.get(self.monitor))

        if current is None:
            return None

        if self.best_value is None or self._is_better(current, self.best_value):
            self.best_value = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                return "stop"

        return None


class ModelCheckpoint(Callback):
    """Save model state dict to disk at specified intervals or on improvement.

    Args:
        save_dir: Directory where checkpoint files are written.
        save_best_only: If True, only saves when the monitored metric improves.
                        If False, saves every epoch.
        monitor: Metric key to determine best model. Checked in val losses.
        mode: "min" for loss-type metrics, "max" for score-type metrics.
        filename_prefix: Prefix for saved checkpoint filenames.
    """

    def __init__(
        self,
        save_dir: str,
        save_best_only: bool = True,
        monitor: str = "total",
        mode: str = "min",
        filename_prefix: str = "checkpoint",
    ) -> None:
        self.save_dir = save_dir
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.filename_prefix = filename_prefix
        self.best_value: Optional[float] = None
        self._is_better = (lambda a, b: a < b) if mode == "min" else (lambda a, b: a > b)
        self.logger = get_logger(self.__class__.__name__)
        ensure_dir(save_dir)

    def on_epoch_end(self, info: Dict) -> None:
        """Save checkpoint if criteria are met.

        Args:
            info: Epoch info dict from Trainer.

        Returns:
            None always (checkpointing never stops training).
        """
        epoch = info.get("epoch", 0)
        val_losses = info.get("val", {})
        current = val_losses.get(self.monitor)

        should_save = not self.save_best_only
        if self.save_best_only and current is not None:
            if self.best_value is None or self._is_better(current, self.best_value):
                self.best_value = current
                should_save = True

        if should_save:
            # model is accessed through the trainer; here we save what's passed
            model = info.get("model")
            if model is not None:
                path = os.path.join(
                    self.save_dir, f"{self.filename_prefix}_epoch{epoch:04d}.pth"
                )
                torch.save(model.state_dict(), path)
                self.logger.info("Saved checkpoint: %s", path)

        return None


class LoggingCallback(Callback):
    """Print a clean summary of training metrics at the end of each epoch."""

    def __init__(self, log_every: int = 1) -> None:
        self.log_every = log_every
        self.logger = get_logger(self.__class__.__name__)

    def on_epoch_end(self, info: Dict) -> None:
        """Log epoch summary.

        Args:
            info: Epoch info dict from Trainer.

        Returns:
            None.
        """
        epoch = info.get("epoch", 0)
        if epoch % self.log_every != 0:
            return None

        train = info.get("train", {})
        val = info.get("val", {})

        parts = [f"Epoch {epoch}"]
        if train:
            parts.append(
                f"train=[total={train.get('total', 0):.4f} "
                f"dice={train.get('dice', 0):.4f} "
                f"sdf={train.get('sdf', 0):.4f} "
                f"bdry={train.get('boundary', 0):.4f}]"
            )
        if val:
            parts.append(
                f"val=[total={val.get('total', 0):.4f} "
                f"dice={val.get('dice', 0):.4f}]"
            )
        self.logger.info(" | ".join(parts))
        return None
