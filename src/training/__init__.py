"""Training module: trainer, callbacks, and learning rate scheduler."""

from src.training.callbacks import (
    Callback,
    EarlyStopping,
    LoggingCallback,
    ModelCheckpoint,
)
from src.training.lr_scheduler import (
    get_cosine_scheduler,
    get_plateau_scheduler,
    get_scheduler,
)
from src.training.trainer import (
    Trainer,
    train_one_epoch,
    train_one_step,
    validate,
    validate_one_step,
)

__all__ = [
    # low-level training functions
    "train_one_step",
    "validate_one_step",
    "train_one_epoch",
    "validate",
    # high-level trainer
    "Trainer",
    # callbacks
    "Callback",
    "EarlyStopping",
    "ModelCheckpoint",
    "LoggingCallback",
    # schedulers
    "get_scheduler",
    "get_cosine_scheduler",
    "get_plateau_scheduler",
]
