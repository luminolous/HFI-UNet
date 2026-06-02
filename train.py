"""Command-line entry point for a single training run.

All training configuration is read from a YAML file. Individual values
can be overridden directly from the command line without editing the file.

Basic usage
-----------
    python train.py
    python train.py --config configs/experiment_1_ablation.yaml

Override channels (for channel ablation):
    python train.py --config configs/experiment_1_ablation.yaml --channels 0,1,2

Override data fraction (for data efficiency study):
    python train.py --config configs/experiment_2_data_efficiency.yaml --data-fraction 0.5

Override loss weights (for loss ablation):
    python train.py --config configs/experiment_3_loss_ablation.yaml \\
        --loss-dice 1.0 --loss-sdf 0.0 --loss-boundary 0.0

Channel index reference
-----------------------
    0 = Original H&E
    1 = Local Maxima Map
    2 = Saddle Point Map
    3 = Hessian Determinant
    4 = SDF Approximation
    5 = Eigenvalue Ratio
"""

import argparse
import sys

from src.training.train_pipeline import run_training
from src.utils.config_loader import get_config
from src.utils.logger import get_logger

logger = get_logger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train HFI-UNet. All settings come from the config file.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        metavar="PATH",
        help="Path to a YAML config file. Merged on top of configs/default.yaml.\n"
             "Default: configs/default.yaml",
    )
    parser.add_argument(
        "--channels",
        default=None,
        metavar="0,1,2,...",
        help="Comma-separated channel indices to use (0-5).\n"
             "Overrides model.channels in the config.\n"
             "Example: --channels 0,1,2  (uses Ch1 + local maxima + saddle points)",
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Fraction of training data to use, in (0.0, 1.0].\n"
             "Overrides data.data_fraction in the config.\n"
             "Example: --data-fraction 0.5  (use 50%% of training images)",
    )
    parser.add_argument(
        "--loss-dice",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Dice loss weight. Overrides loss.dice_weight in the config.",
    )
    parser.add_argument(
        "--loss-sdf",
        type=float,
        default=None,
        metavar="FLOAT",
        help="SDF regression loss weight. Overrides loss.sdf_weight.",
    )
    parser.add_argument(
        "--loss-boundary",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Boundary loss weight. Overrides loss.boundary_weight.",
    )
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI overrides onto the loaded config dict.

    Args:
        config: Config dict loaded from YAML.
        args: Parsed CLI arguments.

    Returns:
        Modified config dict.
    """
    if args.channels is not None:
        try:
            channels = [int(c.strip()) for c in args.channels.split(",")]
        except ValueError:
            logger.error("--channels must be comma-separated integers, e.g. '0,1,2'")
            sys.exit(1)
        if any(c < 0 or c > 5 for c in channels):
            logger.error("Channel indices must be in range 0-5.")
            sys.exit(1)
        config.setdefault("model", {})["channels"] = channels
        logger.info("CLI override - channels: %s", channels)

    if args.data_fraction is not None:
        config.setdefault("data", {})["data_fraction"] = args.data_fraction
        logger.info("CLI override - data_fraction: %.2f", args.data_fraction)

    if args.loss_dice is not None:
        config.setdefault("loss", {})["dice_weight"] = args.loss_dice
        logger.info("CLI override - loss.dice_weight: %.3f", args.loss_dice)

    if args.loss_sdf is not None:
        config.setdefault("loss", {})["sdf_weight"] = args.loss_sdf
        logger.info("CLI override - loss.sdf_weight: %.3f", args.loss_sdf)

    if args.loss_boundary is not None:
        config.setdefault("loss", {})["boundary_weight"] = args.loss_boundary
        logger.info("CLI override - loss.boundary_weight: %.3f", args.loss_boundary)

    return config


def main() -> None:
    args = parse_args()

    logger.info("Loading config: %s", args.config)
    config = get_config(args.config)
    config = apply_overrides(config, args)

    run_training(config)


if __name__ == "__main__":
    main()
