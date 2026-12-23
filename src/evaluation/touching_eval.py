"""Run merge/split + touching-nucleus diagnostics on trained checkpoints.

Loads each variant's best.pth (per seed) from a scenario's output_root, runs
inference on a chosen split, and prints a per-variant table of fine-grained
errors. This is the direct test of whether a channel (e.g. the saddle map)
reduces merges on touching nuclei -- an effect global AJI dilutes.

Defaults to the VALIDATION split on purpose: develop / inspect on val and keep
the test set untouched for the single final report.

Usage:
    python -m src.evaluation.touching_eval --config configs/legacy/experiment_3_channel_ablation.yaml
    python -m src.evaluation.touching_eval --config configs/legacy/experiment_1_architecture.yaml --split val
"""

import argparse
import os
from typing import Dict, List

import numpy as np
import torch

from src.evaluation import compute_aji_single
from src.evaluation.merge_split import compute_touching_diagnostics
from src.inference.predictor import forward_whole_image, size_multiple
from src.inference.watershed_postprocess import predictions_to_instances
from src.training.train_pipeline import build_dataloader, build_model
from src.utils.config_loader import load_scenario_config
from src.utils.logger import get_logger

logger = get_logger("touching_eval")

__all__ = ["run_touching_diagnostics"]

# Per-image metrics averaged over the split; touching pairs are pooled.
_MEAN_KEYS = ("aji", "merge_rate", "split_rate")


def _eval_one(model: torch.nn.Module, loader, config: dict, device) -> Dict[str, float]:
    model.to(device)
    model.eval()
    multiple = size_multiple(config)
    acc: Dict[str, List[float]] = {k: [] for k in _MEAN_KEYS}
    pairs = 0
    merged = 0

    with torch.no_grad():
        for batch in loader:
            preds = forward_whole_image(model, batch["image"].to(device), multiple)
            for b in range(batch["image"].shape[0]):
                pred_b = {k: v[b : b + 1] for k, v in preds.items()}
                gt = batch["instance_mask"][b].numpy()
                inst = predictions_to_instances(pred_b, config)
                d = compute_touching_diagnostics(inst, gt)
                acc["aji"].append(compute_aji_single(inst, gt))
                acc["merge_rate"].append(d["merge_rate"])
                acc["split_rate"].append(d["split_rate"])
                pairs += d["touching_pairs"]
                merged += d["touching_merged"]

    out = {k: float(np.mean(v)) for k, v in acc.items()}
    # Pooled over the split, not a mean over images.
    out["touching_merge_rate"] = merged / pairs if pairs > 0 else float("nan")
    out["touching_pairs_total"] = float(pairs)
    return out


def run_touching_diagnostics(config_path: str, split: str = "val") -> dict:
    """Evaluate every (variant, seed) checkpoint of a scenario on `split`.

    Args:
        config_path: Path to a scenario YAML (e.g. configs/legacy/experiment_3_channel_ablation.yaml).
        split: Dataset split to evaluate on. Defaults to "val".

    Returns:
        Dict mapping variant name to its list of per-seed metric dicts.
    """
    cfg = load_scenario_config(config_path)
    output_root = cfg["scenario"]["output_root"]
    seeds = cfg["seeds"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Touching diagnostics | scenario=%s | split=%s | device=%s",
                cfg["scenario"].get("name"), split, device)

    results: Dict[str, List[dict]] = {}
    for exp in cfg["experiments"]:
        name = exp["name"]
        ecfg = exp["config"]
        per_seed: List[dict] = []
        for seed in seeds:
            ckpt = os.path.join(output_root, name, f"seed_{seed}", "best.pth")
            if not os.path.isfile(ckpt):
                logger.warning("  [%s seed %s] checkpoint missing: %s", name, seed, ckpt)
                continue
            model = build_model(ecfg)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            loader = build_dataloader(ecfg, split)
            per_seed.append(_eval_one(model, loader, ecfg, device))
        results[name] = per_seed

    _print_table(results, split)
    return results


def _print_table(results: Dict[str, List[dict]], split: str) -> None:
    cols = [
        ("AJI", "aji"),
        ("merge_rate", "merge_rate"),
        ("split_rate", "split_rate"),
        ("touch_merge_rate", "touching_merge_rate"),
        ("touch_pairs", "touching_pairs_total"),
    ]
    name_w = 30
    col_w = 20

    header = f"{'Variant ['+split+']':<{name_w}}" + "".join(f"{h:>{col_w}}" for h, _ in cols)
    sep = "-" * len(header)
    logger.info(sep)
    logger.info(header)
    logger.info(sep)

    for name, per_seed in results.items():
        row = f"{name:<{name_w}}"
        for _, key in cols:
            vals = [r[key] for r in per_seed if key in r]
            if not vals:
                row += f"{'--':>{col_w}}"
                continue
            m, s = float(np.mean(vals)), float(np.std(vals))
            if key == "touching_pairs_total":
                row += f"{m:.0f}".rjust(col_w)
            else:
                row += f"{m:.3f}+-{s:.3f}".rjust(col_w)
        logger.info(row)
    logger.info(sep)
    logger.info("Lower merge_rate / touch_merge_rate = better separation of touching nuclei.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge/split + touching-nucleus diagnostics.")
    parser.add_argument("--config", required=True, help="Scenario YAML path.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"],
                        help="Split to evaluate on (default: val; keep test for final report).")
    args = parser.parse_args()
    run_touching_diagnostics(args.config, split=args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
