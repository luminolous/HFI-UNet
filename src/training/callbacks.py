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
            info: Dict with keys "epoch", "train" (loss dict), "val" (loss+metric dict).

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
        monitor: Metric key to watch in the val dict of epoch_info.
                 Default "val_aji" (mode="max"). Use "total" for val loss (mode="min").
        mode: "min" to stop when metric stops decreasing,
              "max" to stop when metric stops increasing (for AJI/PQ).
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-4,
        monitor: str = "val_aji",
        mode: str = "max",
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
        val = info.get("val", {})
        current = val.get(self.monitor)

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
    """Save the best model state dict to a single fixed path (overwrite on improvement).

    One checkpoint per seed: overwrites best.pth whenever the monitored metric
    improves. No per-epoch files are written.

    Args:
        model: Reference to the nn.Module being trained. Saved directly when
               an improvement is detected.
        save_path: Full path for the checkpoint file (e.g.
                   "outputs/exp1/seed_42/best.pth"). Directory is created
                   automatically.
        monitor: Metric key in the val dict to optimize. Default "val_aji".
        mode: "max" for metrics like AJI/PQ (higher is better),
              "min" for losses (lower is better).
    """

    def __init__(
        self,
        model: nn.Module,
        save_path: str,
        monitor: str = "val_aji",
        mode: str = "max",
    ) -> None:
        self.model = model
        self.save_path = save_path
        self.monitor = monitor
        self.best_value: Optional[float] = None
        self._is_better = (lambda a, b: a > b) if mode == "max" else (lambda a, b: a < b)
        self.logger = get_logger(self.__class__.__name__)
        ensure_dir(os.path.dirname(os.path.abspath(save_path)))

    def on_epoch_end(self, info: Dict) -> None:
        """Save checkpoint if the monitored metric improved.

        Args:
            info: Epoch info dict from Trainer.

        Returns:
            None always (checkpointing never stops training).
        """
        val = info.get("val", {})
        current = val.get(self.monitor)

        if current is None:
            return None

        if self.best_value is None or self._is_better(current, self.best_value):
            self.best_value = current
            torch.save(self.model.state_dict(), self.save_path)
            self.logger.info(
                "Checkpoint saved: %s=%.4f -> %s",
                self.monitor,
                current,
                self.save_path,
            )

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
        lr = info.get("lr")

        parts = [f"Epoch {epoch:4d}"]
        if lr is not None:
            parts.append(f"lr={lr:.2e}")
        if train:
            parts.append(
                f"train=[L={train.get('total', 0):.4f} "
                f"dice={train.get('dice', 0):.4f} "
                f"sdf={train.get('sdf', 0):.4f} "
                f"bdry={train.get('boundary', 0):.4f}]"
            )
        if val:
            aji = val.get("val_aji")
            dice = val.get("val_dice")
            val_str = f"val=[L={val.get('total', 0):.4f}"
            if aji is not None:
                val_str += f" AJI={aji:.4f}"
            if dice is not None:
                val_str += f" Dice={dice:.4f}"
            val_str += "]"
            parts.append(val_str)
        self.logger.info(" | ".join(parts))
        return None
