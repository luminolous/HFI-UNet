"""Validation curves of Stage 0 and the numbers behind the budget decision.

Reads the histories in outputs/stage0_budget/ and writes to
results/stage0_budget/:
    curves.csv  validation AJI and losses per variant and epoch
    curves.png  validation AJI, per epoch and as a running mean

"Flat" is judged on the best validation AJI so far, because the best
checkpoint is what a run delivers: the epoch budget is the last epoch that
improves it, rounded up to a multiple of 10.

Usage:
    python scripts/stage0_curves.py
"""

import csv
import math
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.scenario_runner import check_existing_run, list_runs  # noqa: E402
from src.utils.config_loader import load_scenario_config  # noqa: E402
from src.utils.io import read_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("stage0_curves")

CONFIG_PATH = "configs/revision/stage0_budget.yaml"
OUTPUT_DIR = Path("results/stage0_budget")
COLUMNS = ("val_aji", "val_dice", "val_loss", "train_loss")
WINDOW = 10
SERIES_COLORS = ("#257de0", "#f47230")
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e7e7e7"


def running_mean(values: List[float], window: int = WINDOW) -> np.ndarray:
    """Mean over the last `window` epochs, from epoch `window` on."""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def flat_from(values: List[float]) -> int:
    """Return the last epoch (1-based) that improves the best value so far."""
    return int(np.argmax(values)) + 1


def round_up_to_ten(epoch: int) -> int:
    """Round up to a multiple of 10."""
    return math.ceil(epoch / 10) * 10


def load_histories() -> Dict[str, dict]:
    """Return {variant: history} of the finished Stage 0 runs."""
    scenario = load_scenario_config(CONFIG_PATH)
    histories = {}
    for run in list_runs(scenario):
        folder = run.folder(scenario["scenario"]["output_root"])
        if not check_existing_run(run, folder):
            raise FileNotFoundError(f"Run is not finished: {folder}")
        histories[run.variant] = read_json(str(Path(folder) / "history.json"))
    return histories


def write_csv(histories: Dict[str, dict], path: Path) -> None:
    """Write one row per variant and epoch."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["variant", "epoch", *COLUMNS])
        for variant, history in histories.items():
            for epoch, row in enumerate(zip(*(history[c] for c in COLUMNS)), start=1):
                writer.writerow([variant, epoch, *row])


def plot(histories: Dict[str, dict], budget: int, path: Path) -> None:
    """Draw validation AJI: thin lines per epoch, thick lines running mean."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (variant, history), color in zip(histories.items(), SERIES_COLORS):
        values = history["val_aji"]
        epochs = np.arange(1, len(values) + 1)
        smooth = running_mean(values)
        ax.plot(epochs, values, color=color, linewidth=0.8, alpha=0.35)
        ax.plot(epochs[WINDOW - 1:], smooth, color=color, linewidth=2, label=variant)
        ax.annotate(variant, (epochs[-1], smooth[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(budget, color=SECONDARY_INK, linewidth=1, linestyle="--")
    ax.annotate(f"epoch {budget}", (budget, 0.50), xytext=(5, 0),
                textcoords="offset points", color=SECONDARY_INK, fontsize=9)
    # The first epochs lie far below; the decision is about the upper part.
    ax.set_ylim(0.40, 0.60)
    ax.set_xlim(0, len(values) + 22)
    ax.set_xticks(range(0, len(values) + 1, 25))
    ax.set_xlabel("Epoch", color=SECONDARY_INK)
    ax.set_ylabel("Validation AJI+ (axis starts at 0.40)", color=SECONDARY_INK)
    ax.set_title("Stage 0: RGB baseline, fold 0, seed 42", color=INK, loc="left", fontsize=11)
    ax.legend(title=f"mean of {WINDOW} epochs (thin: each epoch)", frameon=False,
              loc="lower right", bbox_to_anchor=(0.88, 0.02), fontsize=9, title_fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    """Write the table and the figure, and log the decision numbers."""
    histories = load_histories()
    for variant, history in histories.items():
        aji = history["val_aji"]
        logger.info(
            "%s: best AJI %.4f at epoch %d, mean of last %d epochs %.4f",
            variant, max(aji), flat_from(aji), WINDOW, running_mean(aji)[-1],
        )
    best = max(histories, key=lambda name: max(histories[name]["val_aji"]))
    budget = round_up_to_ten(flat_from(histories[best]["val_aji"]))
    logger.info("Protocol rule: %s, %d epochs", best, budget)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(histories, OUTPUT_DIR / "curves.csv")
    plot(histories, budget, OUTPUT_DIR / "curves.png")
    logger.info("Wrote curves.csv and curves.png to %s", OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
