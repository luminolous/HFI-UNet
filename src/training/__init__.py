"""Training module: trainer, callbacks, scheduler, and pipeline factory.

Entry point: run.py -> run_scenario() -> scenario_runner.py
Internal helpers (build_*, Trainer) are not part of the public API.
"""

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
from src.training.trainer import Trainer

__all__ = [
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
