"""Scenario runner: orchestrates all experiments x seeds end-to-end.

Entry point: run_scenario(scenario_config) called from run.py.

Pipeline per scenario:
    1. Preprocessing check (idempotent)
    2. For each experiment:
       For each seed:
           - Train (with early stopping, best-checkpoint saving)
           - Save history.json
           - Evaluate on test set
           - Save test_metrics.json
    3. Aggregate mean+-std across seeds
    4. Print summary table, save summary.csv/json + per_seed_metrics.json

Output directory structure:
    outputs/<scenario_name>/
        summary.csv
        summary.json
        per_seed_metrics.json
        <experiment_name>/
            seed_<seed>/
                best.pth
                history.json
                test_metrics.json
"""

import csv
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from src.evaluation import compute_all_metrics_single
from src.inference.watershed_postprocess import predictions_to_instances
from src.training.callbacks import EarlyStopping, LoggingCallback, ModelCheckpoint
from src.training.lr_scheduler import get_scheduler
from src.training.train_pipeline import (
    build_dataloader,
    build_loss,
    build_model,
    build_optimizer,
)
from src.training.trainer import Trainer
from src.utils.io import ensure_dir
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("scenario_runner")

__all__ = ["run_scenario", "aggregate_all_scenarios"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_scenario(scenario_config: dict, resume: bool = True) -> dict:
    """Run all experiments x seeds in a scenario, aggregate, report, and save.

    Args:
        scenario_config: Expanded scenario dict from load_scenario_config().
            Keys: "scenario", "seeds", "base", "experiments".
        resume: If True (default), skip any (experiment, seed) combination where
            both best.pth and test_metrics.json already exist on disk. Metrics
            are loaded from the existing JSON so summaries still aggregate them.

    Returns:
        Summary dict mapping experiment name to per-metric (mean, std) dicts.
    """
    scenario = scenario_config["scenario"]
    seeds = scenario_config["seeds"]
    experiments = scenario_config["experiments"]
    output_root = scenario["output_root"]
    scenario_name = scenario.get("name", "scenario")

    ensure_dir(output_root)

    logger.info("")
    logger.info("=" * 60)
    logger.info("SCENARIO: %s", scenario_name)
    logger.info("  %s", scenario.get("description", ""))
    logger.info("  Experiments: %d  |  Seeds: %s  |  resume=%s",
                len(experiments), seeds, resume)
    logger.info("  Output: %s", output_root)
    logger.info("=" * 60)

    _check_preprocessing(scenario_config)

    all_results: Dict[str, List[dict]] = {}

    for i, exp in enumerate(experiments):
        exp_name = exp["name"]
        exp_config = exp["config"]
        exp_output_dir = os.path.join(output_root, exp_name)
        ensure_dir(exp_output_dir)

        logger.info("")
        logger.info("----------------------------------------------------------")
        logger.info(
            "SCENARIO: %s | EXPERIMENT %d/%d: %s",
            scenario_name, i + 1, len(experiments), exp_name,
        )
        logger.info("----------------------------------------------------------")

        seed_results = []
        exp_start = time.time()

        for k, seed in enumerate(seeds):
            seed_output_dir = os.path.join(exp_output_dir, f"seed_{seed}")
            ensure_dir(seed_output_dir)

            # Resume check: skip if checkpoint AND test metrics already on disk
            ckpt_path = os.path.join(seed_output_dir, "best.pth")
            metrics_path = os.path.join(seed_output_dir, "test_metrics.json")
            if resume and os.path.isfile(ckpt_path) and os.path.isfile(metrics_path):
                logger.info("")
                logger.info(
                    "=== SEED %d  (%d/%d)  [SKIP -- best.pth + test_metrics.json exist] ===",
                    seed, k + 1, len(seeds),
                )
                with open(metrics_path, "r", encoding="utf-8") as f:
                    cached_metrics = json.load(f)
                history_path = os.path.join(seed_output_dir, "history.json")
                cached_history = {}
                if os.path.isfile(history_path):
                    with open(history_path, "r", encoding="utf-8") as f:
                        cached_history = json.load(f)
                seed_results.append({
                    "history": cached_history,
                    "test_metrics": cached_metrics,
                })
                continue

            logger.info("")
            logger.info(
                "=== SEED %d  (%d/%d) ===", seed, k + 1, len(seeds)
            )

            seed_start = time.time()
            result = _run_one_seed(exp_config, seed, seed_output_dir, exp_name, scenario_name)
            seed_elapsed = time.time() - seed_start

            logger.info(
                "Seed %d done in %.1fs | test_aji=%.4f  test_pq=%.4f",
                seed,
                seed_elapsed,
                result["test_metrics"].get("aji", 0.0),
                result["test_metrics"].get("pq", 0.0),
            )
            seed_results.append(result)

        all_results[exp_name] = seed_results
        exp_elapsed = time.time() - exp_start
        logger.info(
            "Experiment '%s' done in %.1fs.", exp_name, exp_elapsed
        )

    summary = _aggregate_and_report(all_results, scenario_name, output_root, experiments, seeds)
    return summary


# ---------------------------------------------------------------------------
# Core per-seed training + evaluation
# ---------------------------------------------------------------------------

def _run_one_seed(
    config: dict,
    seed: int,
    output_dir: str,
    exp_name: str,
    scenario_name: str,
) -> dict:
    """Train one seed, evaluate on test set, and save all artefacts.

    Returns:
        Dict with "history" and "test_metrics" keys.
    """
    set_seed(seed)

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    data_fraction = data_cfg.get("data_fraction", 1.0)

    train_loader = build_dataloader(config, "train", data_fraction, seed=seed)
    val_loader = build_dataloader(config, "val")

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    logger.info(
        "Data: train=%d  val=%d  (fraction=%.2f)",
        n_train, n_val, data_fraction,
    )

    model = build_model(config)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model params: %s", f"{n_params:,}")

    loss_fn = build_loss(config)
    optimizer = build_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)

    checkpoint_path = os.path.join(output_dir, "best.pth")
    monitor = train_cfg.get("monitor_metric", "val_aji")

    callbacks = [
        EarlyStopping(
            patience=train_cfg.get("early_stopping_patience", 20),
            monitor=monitor,
            mode="max" if "aji" in monitor or "pq" in monitor else "min",
        ),
        ModelCheckpoint(
            model=model,
            save_path=checkpoint_path,
            monitor=monitor,
            mode="max" if "aji" in monitor or "pq" in monitor else "min",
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

    logger.info("Training started.")
    history = trainer.train()
    logger.info("Training done. Best %s=%.4f", monitor, callbacks[1].best_value or 0.0)

    # Save history
    history_path = os.path.join(output_dir, "history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Load best checkpoint and evaluate on test set
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        logger.info("Loaded best checkpoint from %s", checkpoint_path)

    test_loader = build_dataloader(config, "test")
    logger.info("Evaluating on test set (%d samples)...", len(test_loader.dataset))
    test_metrics = _evaluate_on_loader(model, test_loader, config)

    # Save test metrics
    test_metrics_path = os.path.join(output_dir, "test_metrics.json")
    with open(test_metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    logger.info(
        "Test: AJI=%.4f  PQ=%.4f  SQ=%.4f  RQ=%.4f  Dice=%.4f  BF1=%.4f",
        test_metrics.get("aji", 0),
        test_metrics.get("pq", 0),
        test_metrics.get("sq", 0),
        test_metrics.get("rq", 0),
        test_metrics.get("dice", 0),
        test_metrics.get("boundary_f1", 0),
    )

    return {"history": history, "test_metrics": test_metrics}


def _evaluate_on_loader(model: torch.nn.Module, loader, config: dict) -> dict:
    """Run the model on a DataLoader and aggregate instance metrics.

    Args:
        model: Trained model (eval mode will be set internally).
        loader: DataLoader. Batches must have "instance_mask".
        config: Full config dict used for postprocessing parameters.

    Returns:
        Dict with mean metrics: aji, pq, sq, rq, dice, boundary_f1.
    """
    device_str = config.get("training", {}).get("device", "cpu")
    device = torch.device(
        device_str if torch.cuda.is_available() or device_str == "cpu" else "cpu"
    )
    model.to(device)
    model.eval()

    accum = {k: 0.0 for k in ("aji", "pq", "sq", "rq", "dice", "boundary_f1")}
    n = 0

    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            predictions = model(image)

            bs = image.shape[0]
            for b in range(bs):
                pred_b = {k: v[b : b + 1] for k, v in predictions.items()}
                gt_inst = batch["instance_mask"][b].numpy()
                try:
                    pred_inst = predictions_to_instances(pred_b, config)
                    m = compute_all_metrics_single(pred_inst, gt_inst)
                    for k in accum:
                        accum[k] += m.get(k, 0.0)
                except Exception as exc:
                    # Count as zero-metric image but log it; silent swallowing
                    # hid postprocessing failures in the test metrics.
                    logger.warning("test instance metric failed for one image: %s", exc)
                n += 1

    return {k: v / max(1, n) for k, v in accum.items()}


# ---------------------------------------------------------------------------
# Preprocessing check
# ---------------------------------------------------------------------------

def _check_preprocessing(scenario_config: dict) -> None:
    """Log preprocessing status. Does not abort -- real data optional for smoke test."""
    base_cfg = scenario_config.get("base", {})
    data_cfg = base_cfg.get("data", {})

    if data_cfg.get("synthetic_mode", False):
        logger.info("=== PREPROCESSING: synthetic mode, skipping ===")
        return

    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    aug_cfg = base_cfg.get("augmentation", {})
    on_the_fly = aug_cfg.get("recompute_channels_on_the_fly", True)

    logger.info("=== PREPROCESSING CHECK ===")
    data_subdir = "rgb" if on_the_fly else "channels"
    data_ok = os.path.isdir(os.path.join(processed_dir, data_subdir))
    splits_ok = all(
        os.path.isfile(os.path.join(splits_dir, f))
        for f in ("train_ids.txt", "val_ids.txt", "test_ids.txt")
    )

    if data_ok and splits_ok:
        train_ids_path = os.path.join(splits_dir, "train_ids.txt")
        val_ids_path = os.path.join(splits_dir, "val_ids.txt")
        test_ids_path = os.path.join(splits_dir, "test_ids.txt")
        n_train = _count_ids(train_ids_path)
        n_val = _count_ids(val_ids_path)
        n_test = _count_ids(test_ids_path)
        logger.info(
            "  Data found: %s/  | train=%d  val=%d  test=%d patches",
            processed_dir, n_train, n_val, n_test,
        )
    else:
        if not data_ok:
            logger.warning("  Processed data not found: %s/%s/", processed_dir, data_subdir)
        if not splits_ok:
            logger.warning("  Split files missing in %s/", splits_dir)
        logger.warning(
            "  Run notebooks/02_preprocess_dataset.ipynb to generate preprocessed data."
        )
    logger.info("=" * 30)


def _count_ids(path: str) -> int:
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip() and not line.startswith("#"))
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------

_METRIC_KEYS = ("aji", "pq", "sq", "rq", "dice", "boundary_f1")


def _aggregate_and_report(
    all_results: Dict[str, List[dict]],
    scenario_name: str,
    output_root: str,
    experiments: list,
    seeds: list,
) -> dict:
    """Aggregate seed results, print summary table, save CSVs/JSONs."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("SCENARIO SUMMARY: %s", scenario_name)
    logger.info("=" * 60)

    summary: Dict[str, dict] = {}
    per_seed: Dict[str, list] = {}

    for exp in experiments:
        exp_name = exp["name"]
        seed_results = all_results.get(exp_name, [])
        test_metrics_list = [r["test_metrics"] for r in seed_results]

        agg = {}
        for k in _METRIC_KEYS:
            vals = [m.get(k, 0.0) for m in test_metrics_list]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

        summary[exp_name] = agg
        per_seed[exp_name] = [
            {"seed": sd, **r["test_metrics"]}
            for sd, r in zip(seeds, seed_results)
        ]

    # Print table
    _print_summary_table(summary)

    # Save artefacts
    _save_summary(summary, per_seed, output_root)

    return summary


def _print_summary_table(summary: Dict[str, dict]) -> None:
    """Print a formatted mean+-std comparison table to the logger."""
    header_metrics = ("AJI", "PQ", "SQ", "RQ", "Dice", "BF1")
    metric_keys = ("aji", "pq", "sq", "rq", "dice", "boundary_f1")

    col_w = 18
    exp_w = 35
    header = f"{'Experiment':<{exp_w}}" + "".join(f"{h:>{col_w}}" for h in header_metrics)
    sep = "-" * len(header)

    logger.info(sep)
    logger.info(header)
    logger.info(sep)

    for exp_name, agg in summary.items():
        row = f"{exp_name:<{exp_w}}"
        for k in metric_keys:
            m = agg[k]["mean"]
            s = agg[k]["std"]
            row += f"{m:.3f}+-{s:.3f}".rjust(col_w)
        logger.info(row)

    logger.info(sep)


def _save_summary(
    summary: Dict[str, dict],
    per_seed: Dict[str, list],
    output_root: str,
) -> None:
    """Save summary.csv, summary.json, per_seed_metrics.json."""
    # summary.json
    json_path = os.path.join(output_root, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # summary.csv
    csv_path = os.path.join(output_root, "summary.csv")
    metric_keys = ("aji", "pq", "sq", "rq", "dice", "boundary_f1")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["experiment"] + [f"{k}_mean" for k in metric_keys] + [f"{k}_std" for k in metric_keys]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for exp_name, agg in summary.items():
            row = {"experiment": exp_name}
            for k in metric_keys:
                row[f"{k}_mean"] = f"{agg[k]['mean']:.6f}"
                row[f"{k}_std"] = f"{agg[k]['std']:.6f}"
            writer.writerow(row)

    # per_seed_metrics.json
    per_seed_path = os.path.join(output_root, "per_seed_metrics.json")
    with open(per_seed_path, "w", encoding="utf-8") as f:
        json.dump(per_seed, f, indent=2)

    logger.info("Saved summary to: %s", output_root)
    logger.info("  summary.json, summary.csv, per_seed_metrics.json")


# ---------------------------------------------------------------------------
# Cross-scenario aggregation (notebook helper)
# ---------------------------------------------------------------------------

def aggregate_all_scenarios(outputs_root: str = "outputs") -> str:
    """Scan outputs/*/summary.json and return a markdown comparison table.

    Designed for notebook display via IPython.display.Markdown(...). Skips
    directories that do not contain a summary.json (e.g. smoke_test, figures).

    Args:
        outputs_root: Directory containing scenario subdirectories.

    Returns:
        Markdown string with one table per scenario.
    """
    if not os.path.isdir(outputs_root):
        return f"_No outputs directory at `{outputs_root}`._"

    metric_keys = ("aji", "pq", "sq", "rq", "dice", "boundary_f1")
    metric_labels = ("AJI", "PQ", "SQ", "RQ", "Dice", "BF1")

    sections: List[str] = []
    scenario_dirs = sorted(
        d for d in os.listdir(outputs_root)
        if os.path.isdir(os.path.join(outputs_root, d))
    )

    for scenario_name in scenario_dirs:
        summary_path = os.path.join(outputs_root, scenario_name, "summary.json")
        if not os.path.isfile(summary_path):
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        if not summary:
            continue

        header = "| Experiment | " + " | ".join(metric_labels) + " |"
        sep    = "|---|" + "|".join(["---"] * len(metric_labels)) + "|"
        rows: List[str] = []
        for exp_name, agg in summary.items():
            cells = [exp_name]
            for k in metric_keys:
                m = agg.get(k, {}).get("mean", float("nan"))
                s = agg.get(k, {}).get("std", float("nan"))
                cells.append(f"{m:.3f} +- {s:.3f}")
            rows.append("| " + " | ".join(cells) + " |")

        sections.append(
            f"### {scenario_name}\n\n" + "\n".join([header, sep, *rows])
        )

    if not sections:
        return f"_No scenario summaries found under `{outputs_root}`._"

    return "\n\n".join(sections)
