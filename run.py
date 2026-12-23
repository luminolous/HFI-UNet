#!/usr/bin/env python3
"""HFI-UNet single entry point.

Usage:
    python run.py --config configs/legacy/experiment_1_architecture.yaml
    python run.py --smoke-test
"""

import argparse
import sys

from src.training.scenario_runner import run_scenario
from src.utils.config_loader import load_scenario_config
from src.utils.logger import get_logger

logger = get_logger("run")


def _smoke_test_config() -> dict:
    """Return a minimal smoke-test scenario config (synthetic data, 2 seeds, 2 epochs)."""
    from src.utils.config_loader import load_config, merge_configs
    import os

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
        "augmentation": {
            "recompute_channels_on_the_fly": False,  # no rgb dir in smoke mode
        },
        "training": {
            "max_epochs": 2,
            "early_stopping_patience": 10,
            "batch_size": 2,
            "num_workers": 0,
            "device": "cpu",
        },
    })

    return {
        "scenario": {
            "name": "smoke_test",
            "description": "Pipeline verification on synthetic data",
            "output_root": "outputs/smoke_test",
        },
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
            "  python run.py --config configs/legacy/experiment_1_architecture.yaml\n"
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
        "--smoke-test",
        action="store_true",
        help="Run a quick pipeline check on synthetic data (ignores --config).",
    )
    args = parser.parse_args()

    if args.smoke_test:
        logger.info("Running smoke test on synthetic data...")
        scenario_cfg = _smoke_test_config()
    elif args.config:
        logger.info("Loading scenario config: %s", args.config)
        scenario_cfg = load_scenario_config(args.config)
    else:
        parser.print_help()
        return 1

    run_scenario(scenario_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
