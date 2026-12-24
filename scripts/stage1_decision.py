"""Apply the Stage 1 rules of the protocol: choice of sigma and framing.

Reads results/stage1_pilot/per_image_metrics.csv (validation split only) and
writes the mean AJI per organ and variant to results/stage1_pilot/by_organ.csv.

Rules (AGENTS/revision/EXPERIMENT_PROTOCOL.md, "Stage 1"):
    sigma    the rgb_hess variant with the higher mean validation AJI
    framing  method paper if rgb_hess beats both rgb and rgb_noise by at least
             0.01 mean AJI and in at least 5 of the 6 validation organs,
             otherwise an evaluation study

Usage:
    python scripts/stage1_decision.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import read_per_image_csv  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("stage1_decision")

RESULTS_DIR = Path("results/stage1_pilot")
SIGMA_VARIANTS = ("rgb_hess_s1", "rgb_hess_s3")
REFERENCES = ("rgb", "rgb_noise")
MIN_GAIN = 0.01
MIN_ORGANS = 5

OrganMeans = Dict[str, Dict[str, float]]


def organ_means(rows: List[dict]) -> OrganMeans:
    """Return {variant: {organ: mean AJI over images and seeds}}.

    Raises:
        ValueError: If a row is not from the validation split, or the variants
            do not cover the same images, folds and seeds.
    """
    if {row["split"] for row in rows} != {"val"}:
        raise ValueError("Stage 1 decisions use the validation split only.")
    values = defaultdict(lambda: defaultdict(list))
    covered = defaultdict(set)
    for row in rows:
        values[row["variant"]][row["organ"]].append(float(row["aji"]))
        covered[row["variant"]].add((row["fold"], row["seed"], row["image"]))
    if len({frozenset(keys) for keys in covered.values()}) != 1:
        raise ValueError("The variants do not cover the same images, folds and seeds.")
    return {
        variant: {organ: float(np.mean(v)) for organ, v in sorted(organs.items())}
        for variant, organs in values.items()
    }


def overall(means: OrganMeans, variant: str) -> float:
    """Mean AJI of a variant. Every organ has the same number of images."""
    return float(np.mean(list(means[variant].values())))


def choose_sigma(means: OrganMeans) -> str:
    """Return the rgb_hess variant with the higher mean AJI."""
    return max(SIGMA_VARIANTS, key=lambda variant: overall(means, variant))


def compare(means: OrganMeans, variant: str, reference: str) -> Tuple[float, int, bool]:
    """Return (mean gain, organs won, whether both thresholds are met)."""
    gain = overall(means, variant) - overall(means, reference)
    won = sum(means[variant][organ] > means[reference][organ] for organ in means[variant])
    return gain, won, gain >= MIN_GAIN and won >= MIN_ORGANS


def main() -> int:
    """Log the decisions and write the table."""
    means = organ_means(read_per_image_csv(str(RESULTS_DIR / "per_image_metrics.csv")))
    organs = list(means["rgb"])
    with open(RESULTS_DIR / "by_organ.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["variant", *organs, "mean"])
        for variant, by_organ in means.items():
            writer.writerow([variant, *by_organ.values(), overall(means, variant)])

    for variant in means:
        logger.info("%-12s mean AJI %.4f", variant, overall(means, variant))
    chosen = choose_sigma(means)
    logger.info("Sigma rule: %s", chosen)

    passed = []
    for reference in REFERENCES:
        if reference not in means:
            logger.info("%s has not been run yet", reference)
            continue
        gain, won, ok = compare(means, chosen, reference)
        passed.append(ok)
        logger.info("%s vs %s: gain %+.4f, better in %d of %d organs, threshold %s",
                    chosen, reference, gain, won, len(organs), "met" if ok else "not met")
    if not all(passed):
        logger.info("Framing rule: evaluation study")
    elif len(passed) == len(REFERENCES):
        logger.info("Framing rule: method paper")
    else:
        logger.info("Framing rule: open until all references have been run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
