"""Learning rate scheduler wrappers and factory function."""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

__all__ = ["get_scheduler", "get_cosine_scheduler", "get_plateau_scheduler"]


def get_cosine_scheduler(
    optimizer: optim.Optimizer,
    t_max: int = 50,
    eta_min: float = 1e-6,
) -> CosineAnnealingLR:
    """Create a CosineAnnealingLR scheduler.

    Smoothly reduces the learning rate following a cosine curve from the
    initial LR to eta_min over t_max epochs, then restarts.

    Args:
        optimizer: Optimizer whose LR will be adjusted.
        t_max: Number of epochs for one cosine cycle.
        eta_min: Minimum learning rate at the trough of the cosine.

    Returns:
        Configured CosineAnnealingLR scheduler.
    """
    return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)


def get_plateau_scheduler(
    optimizer: optim.Optimizer,
    patience: int = 10,
    factor: float = 0.5,
    min_lr: float = 1e-7,
    mode: str = "min",
) -> ReduceLROnPlateau:
    """Create a ReduceLROnPlateau scheduler.

    Reduces LR by factor when the monitored metric has not improved for
    patience epochs. Suitable for metrics like validation loss.

    Args:
        optimizer: Optimizer whose LR will be adjusted.
        patience: Epochs with no improvement before LR reduction.
        factor: Multiplicative factor for LR reduction (new_lr = lr * factor).
        min_lr: Lower bound on the learning rate.
        mode: "min" for loss metrics, "max" for score metrics.

    Returns:
        Configured ReduceLROnPlateau scheduler.
    """
    return ReduceLROnPlateau(
        optimizer, mode=mode, factor=factor, patience=patience, min_lr=min_lr
    )


def get_scheduler(
    optimizer: optim.Optimizer,
    config: dict,
):
    """Factory function to create an LR scheduler from config.

    Reads config["training"]["lr_scheduler"] to select the type.
    Supports "cosine" and "plateau". Returns None for unknown types.

    Args:
        optimizer: Optimizer to wrap.
        config: Full config dict with training section.

    Returns:
        Scheduler instance or None if disabled / unrecognized.
    """
    train_cfg = config.get("training", {})
    scheduler_type = train_cfg.get("lr_scheduler", "cosine").lower()

    if scheduler_type == "cosine":
        t_max = train_cfg.get("cosine_t_max")
        if t_max is None:  # one cosine decay over the full epoch budget
            t_max = train_cfg["max_epochs"]
        return get_cosine_scheduler(optimizer, t_max=t_max)

    if scheduler_type == "plateau":
        patience = train_cfg.get("plateau_patience", 10)
        factor = train_cfg.get("plateau_factor", 0.5)
        return get_plateau_scheduler(optimizer, patience=patience, factor=factor)

    return None
