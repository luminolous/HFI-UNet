"""Figures of the report.

Writes:
    results/figures/paired_differences.png    AJI difference per organ or image
    outputs/figures/qualitative.png           ground truth and predictions

The qualitative panel stays in outputs/, because it shows dataset images. Its
cases follow a rule on the metric, on the CryoNuSeg test images of Stage 2:
the images with the lowest, the median and the highest AJI difference between
rgb_hess and rgb, averaged over the seeds. The seed shown is the one whose
difference is closest to that average. Predictions are computed on the CPU.

Run scripts/analyze.py first.

Usage:
    python scripts/make_figures.py
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze import EXPERIMENTS, OUTPUT_DIR, PRIMARY, load_rows  # noqa: E402
from scripts.audit_monuseg import draw_contours  # noqa: E402
from src.data.preprocess import read_rgb  # noqa: E402
from src.evaluation import compute_aji_single  # noqa: E402
from src.inference.predictor import forward_whole_image, size_multiple  # noqa: E402
from src.inference.watershed_postprocess import predictions_to_instances  # noqa: E402
from src.training.scenario_runner import Run, list_runs, resolve_config  # noqa: E402
from src.training.train_pipeline import build_dataloader, build_model  # noqa: E402
from src.utils.config_loader import get_config, load_scenario_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("make_figures")

PAIRED_PATH = Path("results/figures/paired_differences.png")
QUALITATIVE_PATH = Path("outputs/figures/qualitative.png")
MAX_AJI_GAP = 0.01  # between the drawn (CPU) and the stored (GPU) prediction
COLORS = ("#257de0", "#f47230")
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e7e7e7"


def read_csv(path: Path) -> List[dict]:
    """Read a table written by scripts/analyze.py."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/analyze.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def unit_label(unit: str) -> str:
    """Shorten a TCGA barcode to tissue source and patient; keep organ names."""
    return "-".join(unit.split("-")[1:3]) if unit.startswith("TCGA-") else unit


def plot_paired_differences(path: Path) -> None:
    """Draw the primary AJI differences per unit, with mean and 95% interval."""
    values = defaultdict(dict)
    for row in read_csv(OUTPUT_DIR / "units.csv"):
        if row["metric"] == "aji":
            values[row["experiment"], row["variant"]][row["unit"]] = float(row["value"])
    comparisons = {
        (r["experiment"], r["b"]): r
        for r in read_csv(OUTPUT_DIR / "comparisons.csv") if r["kind"] == "primary"
    }

    fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(14, 5.6), sharex=True)
    for ax, experiment in zip(axes, EXPERIMENTS):
        first, reference = PRIMARY[0]
        a, b = values[experiment.name, first], values[experiment.name, reference]
        units = sorted(a, key=lambda u: a[u] - b[u])
        ax.axvline(0, color=SECONDARY_INK, linewidth=1)
        ax.axhspan(-1.6, -0.4, color="#f5f5f5", zorder=0)
        for (variant, other), color, offset in zip(PRIMARY, COLORS, (0.14, -0.14)):
            a, b = values[experiment.name, variant], values[experiment.name, other]
            y = np.arange(len(units)) + 1 + offset
            ax.scatter([a[u] - b[u] for u in units], y, s=36, color=color,
                       edgecolor="white", linewidth=0.8, zorder=3, label=f"minus {other}")
            c = comparisons[experiment.name, other]
            y_mean = -1 + 2 * offset
            ax.plot([float(c["ci_low"]), float(c["ci_high"])], [y_mean] * 2,
                    color=color, linewidth=2, zorder=3)
            ax.scatter([float(c["mean_difference"])], [y_mean], s=60, marker="D", color=color,
                       edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_yticks([-1, *range(1, len(units) + 1)],
                      ["mean, 95% CI", *(unit_label(u) for u in units)], fontsize=8)
        ax.set_ylim(-1.8, len(units) + 0.8)
        ax.set_title(experiment.title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("AJI+ of rgb_hess minus reference", color=SECONDARY_INK, fontsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SECONDARY_INK, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pick_cases(rows: List[dict], a: str, b: str) -> List[Tuple[str, str, str, float]]:
    """Return (case, image, seed, mean difference) for worst, typical and best.

    With an even number of images, "typical" is the lower of the two middle ones.
    """
    aji = {(r["variant"], r["image"], r["seed"]): float(r["aji"]) for r in rows}
    differences: Dict[str, Dict[str, float]] = defaultdict(dict)
    for variant, image, seed in aji:
        if variant == a:
            differences[image][seed] = aji[a, image, seed] - aji[b, image, seed]
    means = {image: float(np.mean(list(d.values()))) for image, d in differences.items()}
    ordered = sorted(means, key=lambda image: (means[image], image))
    chosen = {"worst": ordered[0], "typical": ordered[(len(ordered) - 1) // 2], "best": ordered[-1]}
    return [
        (case, image,
         min(differences[image], key=lambda s: abs(differences[image][s] - means[image])),
         means[image])
        for case, image in chosen.items()
    ]


def predict(run: Run, output_root: str, image: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (predicted, true) instance maps of one test image, on the CPU."""
    config = resolve_config(run)["config"]
    config["training"]["eval_num_workers"] = 0
    model = build_model(config)
    checkpoint = os.path.join(run.folder(output_root), "best.pth")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    dataset = build_dataloader(config, "test").dataset
    sample = dataset[dataset.image_names.index(image)]
    with torch.no_grad():
        output = forward_whole_image(model, sample["image"][None], size_multiple(config))
    return predictions_to_instances(output, config), sample["instance_mask"].numpy()


def plot_qualitative(path: Path) -> None:
    """Draw image, ground truth, rgb and rgb_hess for the three cases."""
    experiment = EXPERIMENTS[0]
    variant, reference = PRIMARY[0]
    rows = load_rows(experiment)
    stored = {(r["variant"], r["image"], r["seed"]): float(r["aji"]) for r in rows}
    fold_of = {r["image"]: int(r["fold"]) for r in rows}
    scenario = load_scenario_config(experiment.config)
    output_root = scenario["scenario"]["output_root"]
    runs = {(r.variant, r.fold, r.seed): r for r in list_runs(scenario)}
    image_dir = Path(get_config()["data"]["datasets"]["cryonuseg"]["image_dir"])

    fig, axes = plt.subplots(3, 4, figsize=(16, 12.6))
    for row, (case, image, seed, mean) in zip(axes, pick_cases(rows, variant, reference)):
        rgb = read_rgb(image_dir / f"{image}.tif")
        panels = [(f"{case}: {image}\nmean AJI difference {mean:+.3f}", rgb)]
        for name in (reference, variant):
            pred, gt = predict(runs[name, fold_of[image], int(seed)], output_root, image)
            aji = compute_aji_single(pred, gt)
            # One pixel that crosses the threshold on the CPU but not on the GPU
            # can change the watershed of its nucleus, so a small gap is normal.
            if abs(aji - stored[name, image, seed]) > MAX_AJI_GAP:
                raise RuntimeError(f"{image}, {name}: AJI {aji} differs from the stored value.")
            panels.append((f"{name}, seed {seed}\nAJI {aji:.3f}",
                           draw_contours(rgb, pred)))
        panels.insert(1, ("ground truth\n", draw_contours(rgb, gt)))
        for ax, (title, picture) in zip(row, panels):
            ax.imshow(picture, interpolation="nearest")
            ax.set_title(title, fontsize=10, color=INK)
            ax.axis("off")
        logger.info("%s: %s, seed %s, mean difference %+.4f", case, image, seed, mean)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    """Draw both figures."""
    plot_paired_differences(PAIRED_PATH)
    plot_qualitative(QUALITATIVE_PATH)
    logger.info("Wrote %s and %s", PAIRED_PATH, QUALITATIVE_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
