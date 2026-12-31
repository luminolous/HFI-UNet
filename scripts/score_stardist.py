"""Score the exported StarDist predictions with the evaluator of the U-Net runs.

Runs in the main environment, after baselines/stardist/train.py. Refuses to
score anything until all runs of the scenario are finished.

Writes per_image_metrics.csv and <split>_metrics.json into every run folder,
and to results/<scenario>/: summary.json, per_image_metrics.csv,
resolved_configs/ and thresholds.json.

Usage:
    python scripts/score_stardist.py --config configs/revision/stage4_stardist_cryonuseg.yaml
    python scripts/score_stardist.py --config <same> --check-budget

--check-budget reads only the loss history of the first run and says whether
the validation loss has flattened. It computes no test metric.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.stardist.train import array_dir, list_stardist_runs, split_images  # noqa: E402
from src.evaluation.evaluator import (  # noqa: E402
    pool_metrics,
    score_exported,
    write_per_image_csv,
)
from src.training.scenario_runner import (  # noqa: E402
    Run,
    aggregate_and_report,
    check_existing_run,
    copy_results,
    resolve_config,
)
from src.utils.config_loader import load_scenario_config  # noqa: E402
from src.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("score_stardist")


def loss_improvement(val_loss: List[float], last_fraction: float) -> float:
    """Return how much the last epochs lower the best loss, relative to before."""
    n_last = round(len(val_loss) * last_fraction)
    if not 0 < n_last < len(val_loss):
        raise ValueError(f"last_fraction {last_fraction} leaves no epochs to compare.")
    before = min(val_loss[:-n_last])
    return (before - min(val_loss)) / before


def check_budget(run: Run, output_root: str, results_dir: str) -> bool:
    """Report whether the validation loss of a finished run has flattened."""
    folder = run.folder(output_root)
    require_finished([run], output_root)
    rule = run.config["stardist"]["budget_check"]
    val_loss = read_json(os.path.join(folder, "history.json"))["val_loss"]
    improvement = loss_improvement(val_loss, rule["last_fraction"])
    flattened = improvement <= rule["max_improvement"]
    ensure_dir(results_dir)
    write_json({"run": run.label(), "rule": rule, "improvement": improvement,
                "flattened": flattened, "val_loss": val_loss},
               os.path.join(results_dir, "budget_check.json"))
    logger.info("%s: the last %.0f%% of %d epochs lower the best validation loss by %.2f%%. %s",
                run.label(), 100 * rule["last_fraction"], len(val_loss), 100 * improvement,
                "Flattened: keep the budget." if flattened else "Not flattened: raise the epochs.")
    return flattened


def require_finished(runs: List[Run], output_root: str) -> None:
    """Raise FileNotFoundError unless all runs are finished."""
    open_runs = [run.label() for run in runs if not check_existing_run(run, run.folder(output_root))]
    if open_runs:
        raise FileNotFoundError(f"{len(open_runs)} runs are not finished: {open_runs}")


def score_run(run: Run, output_root: str) -> None:
    """Score the predictions of one run and write its two metric files."""
    folder = run.folder(output_root)
    config = resolve_config(run)["config"]
    rows = score_exported(
        Path(folder) / "predictions" / run.eval_split,
        array_dir(config, "instances"), split_images(config, run.eval_split), config,
    )
    key = {"variant": run.variant, "fold": run.fold, "seed": run.seed, "split": run.eval_split}
    write_per_image_csv([{**key, **row} for row in rows],
                        os.path.join(folder, "per_image_metrics.csv"))
    write_json(pool_metrics(rows), os.path.join(folder, f"{run.eval_split}_metrics.json"))


def main() -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description="Score the StarDist predictions.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-budget", action="store_true")
    args = parser.parse_args()
    scenario = load_scenario_config(args.config)
    runs = list_stardist_runs(scenario)
    output_root = scenario["scenario"]["output_root"]
    results_dir = os.path.join("results", scenario["scenario"]["name"])
    if args.check_budget:
        check_budget(runs[0], output_root, results_dir)
        return 0

    require_finished(runs, output_root)
    for run in runs:
        score_run(run, output_root)
    aggregate_and_report(runs, output_root)
    copy_results(runs, output_root, results_dir)
    write_json({run.label(): read_json(os.path.join(run.folder(output_root), "run_info.json"))["thresholds"]
                for run in runs}, os.path.join(results_dir, "thresholds.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
