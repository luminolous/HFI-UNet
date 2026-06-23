"""Training module: trainer, callbacks, scheduler, and scenario runner.

Public entry points:
    run_scenario(scenario_cfg, resume=True)  -- launch one full scenario from a notebook or script.
    Trainer                                  -- lower-level per-seed orchestrator.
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
from src.training.scenario_runner import aggregate_all_scenarios, run_scenario
from src.training.trainer import (
    Trainer,
    train_one_epoch,
    train_one_step,
    validate,
    validate_one_step,
)

__all__ = [
    # high-level entry points
    "run_scenario",
    "aggregate_all_scenarios",
    "Trainer",
    # low-level training steps (composable)
    "train_one_step",
    "validate_one_step",
    "train_one_epoch",
    "validate",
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
