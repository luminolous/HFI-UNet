#!/usr/bin/env python3
"""HFI-UNet single entry point.

Usage:
    python run.py --config configs/revision/stage0_budget.yaml
    python run.py --config configs/revision/stage0_budget.yaml --time-check
    python run.py --config configs/revision/stage2_full.yaml --max-steps 5
    python run.py --smoke-test
"""

import argparse
import os
import sys
import tempfile

from src.training.scenario_runner import run_scenario, time_check, wiring_check
from src.utils.config_loader import load_scenario_config
from src.utils.logger import get_logger

logger = get_logger("run")


def _smoke_test_config(output_root: str) -> dict:
    """Return a minimal smoke-test scenario config (synthetic data, 2 seeds, 2 epochs)."""
    from src.utils.config_loader import load_config, merge_configs

    default_path = os.path.join("configs", "default.yaml")
    default = load_config(default_path)

    smoke_base = merge_configs(default, {
        "data": {
            "synthetic_mode": True,
            "synthetic_size": 32,
            "synthetic_count": 4,
        },
        "features": {
            "hessian_derivative_method": "gaussian",
        },
        "training": {
            "max_epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "eval_num_workers": 0,
            "device": "cpu",
        },
    })

    return {
        "scenario": {
            "name": "smoke_test",
            "description": "Pipeline verification on synthetic data",
            "output_root": output_root,
        },
        "eval_split": "test",
        "folds": [0],
        "seeds": [42, 99],
        "base": smoke_base,
        "experiments": [
            {
                "name": "smoke_proposed_6ch",
                "config": merge_configs(smoke_base, {
                    "model": {"type": "multihead", "input": "channels", "channels": [0, 1, 2, 3, 4, 5]},
                    "loss": {"dice_weight": 0.4, "sdf_weight": 0.4, "boundary_weight": 0.2},
                }),
            },
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HFI-UNet training scenario end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python run.py --config configs/revision/stage0_budget.yaml\n"
            "  python run.py --smoke-test\n"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a scenario YAML config file.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Use only these variants of the scenario. The summary then covers only them.",
    )
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--max-steps",
        type=int,
        default=None,
        metavar="N",
        help="Wiring check: train every variant for N steps in a temporary folder.",
    )
    checks.add_argument(
        "--time-check",
        action="store_true",
        help="Train every variant for 3 epochs in a temporary folder and estimate the total time.",
    )
    checks.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a quick pipeline check on synthetic data (ignores --config).",
    )
    args = parser.parse_args()

    if args.smoke_test:
        logger.info("Running smoke test on synthetic data...")
        with tempfile.TemporaryDirectory(prefix="hfi_unet_") as folder:
            run_scenario(_smoke_test_config(folder))
        return 0
    if not args.config:
        parser.print_help()
        return 1

    logger.info("Loading scenario config: %s", args.config)
    if args.max_steps is not None:
        wiring_check(
            load_scenario_config(args.config, default_for_tbd=True, variants=args.variants),
            args.max_steps,
        )
        return 0
    scenario_cfg = load_scenario_config(args.config, variants=args.variants)
    if args.time_check:
        time_check(scenario_cfg)
        return 0
    run_scenario(scenario_cfg, results_dir=os.path.join("results", scenario_cfg["scenario"]["name"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
