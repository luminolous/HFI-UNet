"""Stage 3a: apply the Stage 2 checkpoints to the MoNuSeg test images.

Inference only, no training. Every checkpoint of rgb, rgb_hess and rgb_noise
(5 folds x 3 seeds) predicts the 14 official test images. Finished checkpoints
are skipped, so the script can be interrupted and started again.

Writes:
    outputs/stage3a_transfer/<variant>/fold_<k>/seed_<s>/
        source.json              checkpoint hash and evaluation config
        per_image_metrics.csv    written last
    results/stage3a_transfer/per_image_metrics.csv    all checkpoints
        "fold" is the CryoNuSeg fold the checkpoint was trained on.

Usage:
    python scripts/eval_checkpoints.py
"""

import argparse
import copy
import hashlib
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import (  # noqa: E402
    evaluate_loader,
    read_per_image_csv,
    write_per_image_csv,
)
from src.training.scenario_runner import (  # noqa: E402
    Run,
    check_existing_run,
    list_runs,
    resolve_config,
)
from src.training.train_pipeline import build_dataloader, build_model  # noqa: E402
from src.utils.config_loader import get_config, load_scenario_config  # noqa: E402
from src.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("eval_checkpoints")

SOURCE_CONFIG = "configs/revision/stage2_full.yaml"
VARIANTS = ["rgb", "rgb_hess", "rgb_noise"]
DATASET = "monuseg"
OUTPUT_ROOT = "outputs/stage3a_transfer"
RESULTS_DIR = "results/stage3a_transfer"


def transfer_config(config: dict, dataset: str, dataset_cfg: dict) -> dict:
    """Return a training config that points to the test split of another dataset."""
    config = copy.deepcopy(config)
    config["data"].update(dataset=dataset, datasets={dataset: dataset_cfg}, fold=0)
    return config


def evaluate_checkpoint(run: Run, checkpoint: str, config: dict, folder: str,
                        device: torch.device) -> List[dict]:
    """Evaluate one checkpoint, or read its stored result.

    Raises:
        RuntimeError: If the stored result came from another checkpoint or config.
    """
    csv_path = os.path.join(folder, "per_image_metrics.csv")
    source_path = os.path.join(folder, "source.json")
    source = {
        "checkpoint": Path(checkpoint).as_posix(),
        "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "config": config,
    }
    if os.path.isfile(csv_path):
        if read_json(source_path) != source:
            raise RuntimeError(f"{folder} came from another checkpoint or config. Move it away.")
        return read_per_image_csv(csv_path)

    model = build_model(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    rows = evaluate_loader(model, build_dataloader(config, "test"), config, device)
    key = {"variant": run.variant, "fold": run.fold, "seed": run.seed, "split": "test"}
    ensure_dir(folder)
    write_json(source, source_path)
    write_per_image_csv([{**key, **row} for row in rows], csv_path + ".partial")
    os.replace(csv_path + ".partial", csv_path)
    return read_per_image_csv(csv_path)


def main() -> int:
    """Evaluate all checkpoints and collect the table."""
    argparse.ArgumentParser(description="Stage 3a: Stage 2 checkpoints on MoNuSeg.").parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch finds no GPU.")
    device = torch.device("cuda")
    scenario = load_scenario_config(SOURCE_CONFIG, variants=VARIANTS)
    source_root = scenario["scenario"]["output_root"]
    dataset_cfg = get_config()["data"]["datasets"][DATASET]

    runs = list_runs(scenario)
    for run in runs:
        if not check_existing_run(run, run.folder(source_root)):
            raise FileNotFoundError(f"Run is not finished: {run.folder(source_root)}")

    rows = []
    for i, run in enumerate(runs, start=1):
        config = transfer_config(resolve_config(run)["config"], DATASET, dataset_cfg)
        checkpoint = os.path.join(run.folder(source_root), "best.pth")
        rows += evaluate_checkpoint(run, checkpoint, config, run.folder(OUTPUT_ROOT), device)
        logger.info("[%d/%d] %s", i, len(runs), run.label())

    ensure_dir(RESULTS_DIR)
    write_per_image_csv(rows, os.path.join(RESULTS_DIR, "per_image_metrics.csv"))
    for variant in VARIANTS:
        aji = [float(row["aji"]) for row in rows if row["variant"] == variant]
        logger.info("%-10s mean AJI %.4f over %d checkpoint x image pairs",
                    variant, np.mean(aji), len(aji))
    logger.info("Wrote %s/per_image_metrics.csv", RESULTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
