"""Scenario runner: trains and evaluates every variant x fold x seed.

Entry points, called from run.py:
    run_scenario()  all runs of a scenario, then the summary
    wiring_check()  a few training steps per variant, in a temporary folder
    time_check()    a few epochs per variant, in a temporary folder

Finished runs are skipped, so a scenario can be spread over several nights. A
run folder written with another config raises an error instead of being reused.

Output layout:
    outputs/<scenario>/
        summary.json, summary.csv, per_run_metrics.json, per_image_metrics.csv
        <variant>/fold_<k>/seed_<s>/
            resolved_config.json    written before training
            best.pth                best validation checkpoint
            history.json            one value per epoch
            <split>_metrics.json    metrics of the evaluation split
            per_image_metrics.csv
            run_info.json           git commit and times; written last, so its
                                    presence marks a finished run
"""

import copy
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from src.evaluation.evaluator import (
    SUMMARY_METRICS,
    evaluate_loader,
    pool_metrics,
    read_per_image_csv,
    write_per_image_csv,
)
from src.training.callbacks import EarlyStopping, LoggingCallback, ModelCheckpoint
from src.training.lr_scheduler import get_scheduler
from src.training.train_pipeline import (
    build_dataloader,
    build_loss,
    build_model,
    build_optimizer,
)
from src.training.trainer import Trainer
from src.utils.io import ensure_dir, read_json, write_json
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("scenario_runner")

__all__ = [
    "Run",
    "list_runs",
    "resolve_config",
    "check_existing_run",
    "run_one",
    "run_scenario",
    "one_run_per_variant",
    "wiring_check",
    "time_check",
    "estimate_run_seconds",
    "git_state_of_repo",
    "aggregate_and_report",
    "copy_results",
    "aggregate_all_scenarios",
]

EVAL_SPLITS = ("val", "test")
TIME_CHECK_EPOCHS = 3

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One training run of a scenario."""

    variant: str
    fold: int
    seed: int
    eval_split: str
    config: dict  # per-variant config, before fold and seed are filled in
    hide_test_metrics: bool = False  # keep test metrics out of the log

    def logs_metrics(self) -> bool:
        """Return whether the metrics of the evaluation split may be logged."""
        return not (self.hide_test_metrics and self.eval_split == "test")

    def folder(self, output_root: str) -> str:
        """Return the folder of this run."""
        return os.path.join(
            output_root, self.variant, f"fold_{self.fold}", f"seed_{self.seed}"
        )

    def label(self) -> str:
        """Return a short name for log lines."""
        return f"{self.variant} fold {self.fold} seed {self.seed}"


def list_runs(scenario_config: dict) -> List[Run]:
    """List the runs of a scenario: variants, then folds, then seeds.

    Raises:
        ValueError: If eval_split is missing or invalid, or a variant name,
            fold or seed is repeated.
    """
    eval_split = scenario_config.get("eval_split")
    if eval_split not in EVAL_SPLITS:
        raise ValueError(f"The scenario needs eval_split: one of {EVAL_SPLITS}, got {eval_split!r}")
    names = [exp["name"] for exp in scenario_config["experiments"]]
    folds, seeds = scenario_config["folds"], scenario_config["seeds"]
    for what, values in (("variant names", names), ("folds", folds), ("seeds", seeds)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"Scenario {what} must be present and unique, got {values}")
    hide = scenario_config["scenario"].get("hide_test_metrics", False)
    return [
        Run(exp["name"], fold, seed, eval_split, exp["config"], hide)
        for exp in scenario_config["experiments"]
        for fold in folds
        for seed in seeds
    ]


def resolve_config(run: Run) -> dict:
    """Return everything that defines a run, as stored in resolved_config.json."""
    config = copy.deepcopy(run.config)
    config["data"]["fold"] = run.fold
    # Only the dataset in use: adding another one must not invalidate old runs.
    dataset = config["data"]["dataset"]
    config["data"]["datasets"] = {dataset: config["data"]["datasets"][dataset]}
    config["training"]["seed"] = run.seed
    resolved = {
        "variant": run.variant,
        "fold": run.fold,
        "seed": run.seed,
        "eval_split": run.eval_split,
        "config": config,
    }
    return json.loads(json.dumps(resolved))  # same types as after reading the file


def _differences(old, new, path: str = "") -> List[str]:
    """List the settings that differ between two resolved configs."""
    if isinstance(old, dict) and isinstance(new, dict):
        found = []
        for key in sorted(set(old) | set(new)):
            found += _differences(
                old.get(key, "(absent)"), new.get(key, "(absent)"), f"{path}.{key}".lstrip(".")
            )
        return found
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


def check_existing_run(run: Run, folder: str) -> bool:
    """Return True if the run is finished, False if it still has to be done.

    Raises:
        RuntimeError: If the folder was written with another config, or holds
            files without a resolved config.
    """
    if not os.path.isdir(folder) or not os.listdir(folder):
        return False
    config_path = os.path.join(folder, "resolved_config.json")
    if not os.path.isfile(config_path):
        raise RuntimeError(f"{folder} holds files but no resolved_config.json. Move it away.")
    differences = _differences(read_json(config_path), resolve_config(run))
    if differences:
        raise RuntimeError(
            f"{folder} was written with another config:\n  " + "\n  ".join(differences)
            + "\nUse another output folder, or move the old one away."
        )
    return os.path.isfile(os.path.join(folder, "run_info.json"))


def git_state_of_repo() -> dict:
    """Return the current commit and whether tracked files are modified."""
    def git(*args: str) -> str:
        return subprocess.run(
            # For WSL: do not rewrite the index, and accept Windows line endings.
            ["git", "--no-optional-locks", "-c", "core.autocrlf=true", *args], cwd=_REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_modified": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run_one(
    run: Run,
    folder: str,
    max_steps: Optional[int] = None,
    max_epochs: Optional[int] = None,
) -> dict:
    """Train one run, evaluate its best checkpoint and save everything.

    Only the split run.eval_split is evaluated. The loader of the test split is
    never built when that split is "val".

    Args:
        run: The run.
        folder: Output folder of the run.
        max_steps: Stop after this many training steps. For checks only.
        max_epochs: Stop after this many epochs. The learning-rate schedule
            keeps the length given in the config. For checks only.

    Returns:
        The content of run_info.json.
    """
    start = time.time()
    # Read before training: the code that runs now is the code of this commit.
    git_state = git_state_of_repo()
    resolved = resolve_config(run)
    config = resolved["config"]
    train_cfg = config["training"]
    ensure_dir(folder)
    write_json(resolved, os.path.join(folder, "resolved_config.json"))

    set_seed(run.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_loader = build_dataloader(config, "train", config["data"]["data_fraction"], seed=run.seed)
    val_loader = build_dataloader(config, "val")
    logger.info("Data: train=%d  val=%d", len(train_loader.dataset), len(val_loader.dataset))

    model = build_model(config)
    logger.info("Model params: %s", f"{sum(p.numel() for p in model.parameters()):,}")
    optimizer = build_optimizer(model, config)

    checkpoint_path = os.path.join(folder, "best.pth")
    monitor = train_cfg["monitor_metric"]
    # "val_aji" and "val_dice" are scores; the other validation results are losses.
    mode = "max" if monitor.startswith("val_") else "min"
    checkpoint = ModelCheckpoint(model, checkpoint_path, monitor=monitor, mode=mode)
    callbacks = [checkpoint, LoggingCallback(log_every=1)]
    if train_cfg["early_stopping"]:
        callbacks.append(
            EarlyStopping(patience=train_cfg["early_stopping_patience"], monitor=monitor, mode=mode)
        )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=build_loss(config),
        optimizer=optimizer,
        config=config,
        callbacks=callbacks,
        scheduler=get_scheduler(optimizer, config),
        max_steps=max_steps,
        epoch_limit=max_epochs,
    )
    history = trainer.train()
    write_json(history, os.path.join(folder, "history.json"))
    if checkpoint.best_value is None:
        raise RuntimeError(f"No checkpoint was saved: '{monitor}' is not a validation result.")
    logger.info("Best %s=%.4f", monitor, checkpoint.best_value)

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    # The validation loader exists already; the test loader is built only here.
    eval_loader = val_loader if run.eval_split == "val" else build_dataloader(config, run.eval_split)
    rows = evaluate_loader(model, eval_loader, config, trainer.device)
    key = {"variant": run.variant, "fold": run.fold, "seed": run.seed, "split": run.eval_split}
    write_per_image_csv(
        [{**key, **row} for row in rows], os.path.join(folder, "per_image_metrics.csv")
    )
    metrics = pool_metrics(rows)
    write_json(metrics, os.path.join(folder, f"{run.eval_split}_metrics.json"))
    if run.logs_metrics():
        logger.info(
            "%s: %s", run.eval_split, "  ".join(f"{k}={metrics[k]:.4f}" for k in SUMMARY_METRICS)
        )
    else:
        logger.info("Test metrics saved, not shown (hide_test_metrics)")

    on_gpu = trainer.device.type == "cuda"
    info = {
        **git_state,
        "wall_seconds": time.time() - start,
        "epoch_seconds": trainer.epoch_seconds,
        "device": torch.cuda.get_device_name() if on_gpu else "cpu",
        "peak_gpu_memory_gb": torch.cuda.max_memory_reserved() / 2**30 if on_gpu else None,
        "torch_version": str(torch.__version__),
    }
    write_json(info, os.path.join(folder, "run_info.json"))
    return info


# ---------------------------------------------------------------------------
# Whole scenario
# ---------------------------------------------------------------------------

def _log_scenario(scenario_config: dict, runs: List[Run]) -> None:
    scenario = scenario_config["scenario"]
    logger.info("=" * 60)
    logger.info("SCENARIO: %s", scenario["name"])
    logger.info("  %s", scenario.get("description", ""))
    logger.info(
        "  %d variants x %d folds x %d seeds = %d runs, evaluated on '%s'",
        len(scenario_config["experiments"]), len(scenario_config["folds"]),
        len(scenario_config["seeds"]), len(runs), runs[0].eval_split,
    )
    logger.info("=" * 60)


def run_scenario(
    scenario_config: dict,
    results_dir: Optional[str] = None,
    max_steps: Optional[int] = None,
) -> dict:
    """Do all unfinished runs of a scenario, then aggregate and report.

    Args:
        scenario_config: Expanded scenario from load_scenario_config().
        results_dir: If given, the files to version are copied there.
        max_steps: See run_one(). For checks only.

    Returns:
        Summary dict: variant, then metric, then mean, std and values.
    """
    output_root = scenario_config["scenario"]["output_root"]
    runs = list_runs(scenario_config)
    _log_scenario(scenario_config, runs)

    # Check every folder first: a mismatch must not show up hours into the night.
    finished = [check_existing_run(run, run.folder(output_root)) for run in runs]
    logger.info("Finished already: %d of %d", sum(finished), len(runs))

    for i, (run, done) in enumerate(zip(runs, finished), start=1):
        if done:
            continue
        logger.info("=== RUN %d/%d: %s ===", i, len(runs), run.label())
        info = run_one(run, run.folder(output_root), max_steps=max_steps)
        logger.info("Run done in %.1fs", info["wall_seconds"])

    summary = aggregate_and_report(runs, output_root)
    if results_dir is not None:
        copy_results(runs, output_root, results_dir)
    return summary


def copy_results(runs: List[Run], output_root: str, results_dir: str) -> None:
    """Copy the files that are versioned: summary, per-image metrics, configs."""
    config_dir = os.path.join(results_dir, "resolved_configs")
    ensure_dir(config_dir)
    for name in ("summary.json", "per_image_metrics.csv"):
        shutil.copyfile(os.path.join(output_root, name), os.path.join(results_dir, name))
    for run in runs:
        shutil.copyfile(
            os.path.join(run.folder(output_root), "resolved_config.json"),
            os.path.join(config_dir, f"{run.variant}_fold_{run.fold}_seed_{run.seed}.json"),
        )
    logger.info("Copied summary, per-image metrics and configs to: %s", results_dir)


# ---------------------------------------------------------------------------
# Checks that never touch real outputs
# ---------------------------------------------------------------------------

def one_run_per_variant(scenario_config: dict, output_root: str) -> dict:
    """Reduce a scenario to the first fold and seed, evaluated on validation.

    Checks must never compute test metrics, so eval_split is always "val".
    """
    reduced = copy.deepcopy(scenario_config)
    reduced["folds"] = reduced["folds"][:1]
    reduced["seeds"] = reduced["seeds"][:1]
    reduced["eval_split"] = "val"
    reduced["scenario"]["output_root"] = output_root
    return reduced


def wiring_check(scenario_config: dict, max_steps: int) -> dict:
    """Train every variant for a few steps in a temporary folder.

    The numbers mean nothing; the point is that every variant runs end to end.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    _log_scenario(scenario_config, list_runs(scenario_config))
    logger.info("Wiring check: first fold and seed per variant, %d steps, validation split only",
                max_steps)
    with tempfile.TemporaryDirectory(prefix="hfi_unet_") as folder:
        return run_scenario(one_run_per_variant(scenario_config, folder), max_steps=max_steps)


def estimate_run_seconds(info: dict, epochs: int) -> float:
    """Extrapolate the wall time of a short run to the full number of epochs.

    The first epoch includes starting the workers, so the extra epochs are
    charged at the mean of the later ones.
    """
    measured = info["epoch_seconds"]
    if len(measured) < 2:
        raise ValueError("Need at least two epochs to extrapolate.")
    return info["wall_seconds"] + (epochs - len(measured)) * float(np.mean(measured[1:]))


def time_check(scenario_config: dict) -> float:
    """Time a few epochs of every variant and estimate the whole scenario.

    Every variant is timed, because the Hessian channels make loading slower.

    Returns:
        Estimated seconds for all runs of the scenario.
    """
    all_runs = list_runs(scenario_config)
    _log_scenario(scenario_config, all_runs)
    total = 0.0
    lines = []
    with tempfile.TemporaryDirectory(prefix="hfi_unet_") as folder:
        for run in list_runs(one_run_per_variant(scenario_config, folder)):
            logger.info("=== TIME CHECK: %s ===", run.label())
            info = run_one(run, run.folder(folder), max_epochs=TIME_CHECK_EPOCHS)
            seconds = estimate_run_seconds(info, run.config["training"]["max_epochs"])
            count = sum(r.variant == run.variant for r in all_runs)
            total += count * seconds
            memory = info["peak_gpu_memory_gb"]
            lines.append(
                f"{run.variant:<20} epochs [s]: "
                + ", ".join(f"{s:.1f}" for s in info["epoch_seconds"])
                + f" | peak GPU memory: {'n/a' if memory is None else f'{memory:.2f} GB'}"
                + f" | {count} runs x {seconds / 60:.1f} min"
            )
    logger.info("=" * 60)
    for line in lines:
        logger.info(line)
    logger.info("Estimate for all %d runs: %.1f hours", len(all_runs), total / 3600)
    return total


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------

def _mean_std(values: List[float]) -> dict:
    """Mean and sample standard deviation (ddof=1; None for a single value)."""
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return {"mean": float(np.mean(values)), "std": std, "values": values}


def _format_mean_std(entry: dict) -> str:
    std = entry["std"]
    return f"{entry['mean']:.3f}" + ("" if std is None else f" +- {std:.3f}")


def aggregate_and_report(runs: List[Run], output_root: str) -> dict:
    """Aggregate over the runs (fold x seed) of each variant and save the tables."""
    per_run: Dict[str, List[dict]] = {}
    per_image: List[dict] = []
    for run in runs:
        folder = run.folder(output_root)
        metrics = read_json(os.path.join(folder, f"{run.eval_split}_metrics.json"))
        per_run.setdefault(run.variant, []).append(
            {"fold": run.fold, "seed": run.seed, "split": run.eval_split, **metrics}
        )
        per_image += read_per_image_csv(os.path.join(folder, "per_image_metrics.csv"))

    summary = {
        variant: {k: _mean_std([row[k] for row in rows]) for k in SUMMARY_METRICS}
        for variant, rows in per_run.items()
    }

    write_json(summary, os.path.join(output_root, "summary.json"))
    write_json(per_run, os.path.join(output_root, "per_run_metrics.json"))
    write_per_image_csv(per_image, os.path.join(output_root, "per_image_metrics.csv"))
    _write_summary_csv(summary, os.path.join(output_root, "summary.csv"))

    if not runs[0].logs_metrics():
        logger.info("Summary saved to %s, not shown (hide_test_metrics)", output_root)
        return summary
    logger.info("SUMMARY on '%s': mean +- std over runs (fold x seed, ddof=1)", runs[0].eval_split)
    logger.info("%-28s%s", "variant", "".join(f"{k:>20}" for k in SUMMARY_METRICS))
    for variant, entry in summary.items():
        cells = "".join(f"{_format_mean_std(entry[k]):>20}" for k in SUMMARY_METRICS)
        logger.info("%-28s%s", variant, cells)
    logger.info("Saved to: %s", output_root)
    return summary


def _write_summary_csv(summary: Dict[str, dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["variant", *(f"{k}_{s}" for k in SUMMARY_METRICS for s in ("mean", "std"))]
        )
        for variant, entry in summary.items():
            # The csv module writes None as an empty cell.
            writer.writerow(
                [variant, *(entry[k][s] for k in SUMMARY_METRICS for s in ("mean", "std"))]
            )


# ---------------------------------------------------------------------------
# Cross-scenario aggregation (notebook helper)
# ---------------------------------------------------------------------------

def aggregate_all_scenarios(outputs_root: str = "outputs") -> str:
    """Return a markdown table per outputs/*/summary.json.

    Designed for notebook display via IPython.display.Markdown(...). Folders
    without a summary.json are skipped.

    Args:
        outputs_root: Directory containing scenario subdirectories.
    """
    sections = []
    for path in sorted(Path(outputs_root).glob("*/summary.json")):
        lines = [
            "| Variant | " + " | ".join(SUMMARY_METRICS) + " |",
            "|---|" + "---|" * len(SUMMARY_METRICS),
        ]
        for variant, entry in read_json(str(path)).items():
            cells = [_format_mean_std(entry[k]) for k in SUMMARY_METRICS]
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        sections.append(f"### {path.parent.name}\n\n" + "\n".join(lines))
    if not sections:
        return f"_No scenario summaries found under `{outputs_root}`._"
    return "\n\n".join(sections)
