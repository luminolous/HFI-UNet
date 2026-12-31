"""Statistics of the protocol for the finished experiments.

Reads results/<scenario>/per_image_metrics.csv and writes to results/analysis/:
    units.csv        one value per experiment, variant, metric and unit
    means.csv        mean and standard deviation (ddof=1) over the units, and
                     the touching merge rate pooled over all pairs
    comparisons.csv  paired comparisons: mean difference, 95% bootstrap
                     interval, Wilcoxon signed-rank p value, Holm correction
    tables.md        the same as Markdown

The unit is the organ on CryoNuSeg (n = 10: mean over seeds and the 3 images)
and the test image on MoNuSeg (n = 14: mean over runs). The touching merge rate
is merged pairs divided by touching pairs: over all pairs in the table of
means, and over the pairs of a unit in the paired comparisons.

Primary comparisons are rgb_hess against rgb and against rgb_noise on AJI, with
Holm correction over the two within each experiment (p_holm). p_holm_all
corrects over the primary comparisons of all experiments together, as a
stricter check that the protocol does not ask for. All other comparisons are
exploratory; their p values are not corrected.

StarDist is added to the experiment on the same images and folds. All its
comparisons are exploratory.

The script refuses to run if any run or image is missing.

Usage:
    python scripts/analyze.py
    python scripts/analyze.py --without-stardist    # before Stage 4 is done
"""

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_checkpoints import DATASET as TRANSFER_DATASET  # noqa: E402
from scripts.eval_checkpoints import SOURCE_CONFIG, VARIANTS as TRANSFER_VARIANTS  # noqa: E402
from src.data.folds import load_fold_images  # noqa: E402
from src.evaluation.evaluator import read_per_image_csv  # noqa: E402
from src.training.scenario_runner import list_runs  # noqa: E402
from src.utils.config_loader import get_config, load_scenario_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("analyze")

OUTPUT_DIR = Path("results/analysis")
METRICS = ("aji", "pq", "dice", "boundary_f1", "touching_merge_rate")
PRIMARY = (("rgb_hess", "rgb"), ("rgb_hess", "rgb_noise"))
EXPLORATORY = (("rgb_noise", "rgb"), ("rgb_ch2", "rgb"), ("rgb_hess_db", "rgb_hess"),
               ("rgb_hess_db", "rgb"), ("rgb", "stardist"), ("rgb_hess", "stardist"))
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

Key = Tuple[str, str, str, str]  # variant, fold, seed, image


@dataclass(frozen=True)
class Experiment:
    """One experiment: its results, its runs and its statistical unit."""

    name: str
    title: str
    config: str         # scenario file that lists the runs
    unit: str           # column of the per-image table: "organ" or "image"
    variants: tuple = ()        # subset of the scenario; empty: all
    test_dataset: str = ""      # tested on another dataset than trained on
    stardist: str = ""          # name of the Stage 4 scenario on the same images

    def path(self) -> Path:
        """Return the per-image table."""
        return Path("results") / self.name / "per_image_metrics.csv"



def stardist_experiment(experiment: Experiment) -> Experiment:
    """Return the Stage 4 scenario that belongs to an experiment."""
    name = experiment.stardist
    return Experiment(name, experiment.title, f"configs/revision/{name}.yaml", experiment.unit)


EXPERIMENTS = (
    Experiment("stage2_full", "CryoNuSeg, 5 cross-organ folds",
               "configs/revision/stage2_full.yaml", "organ",
               stardist="stage4_stardist_cryonuseg"),
    Experiment("stage3a_transfer", "Trained on CryoNuSeg, tested on MoNuSeg",
               SOURCE_CONFIG, "image", tuple(TRANSFER_VARIANTS), TRANSFER_DATASET),
    Experiment("stage3_monuseg", "Trained and tested on MoNuSeg",
               "configs/revision/stage3_monuseg.yaml", "image",
               stardist="stage4_stardist_monuseg"),
)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def expected_rows(experiment: Experiment) -> Set[Key]:
    """List every (variant, fold, seed, image) the experiment must contain."""
    scenario = load_scenario_config(
        experiment.config, variants=list(experiment.variants) or None
    )
    datasets = get_config()["data"]["datasets"]
    expected = set()
    for run in list_runs(scenario):
        if experiment.test_dataset:
            dataset, fold = experiment.test_dataset, 0
        else:
            dataset, fold = run.config["data"]["dataset"], run.fold
        for image in load_fold_images(Path(datasets[dataset]["folds_file"]), fold, "test"):
            expected.add((run.variant, str(run.fold), str(run.seed), image))
    return expected


def check_complete(rows: Sequence[dict], expected: Set[Key], name: str) -> None:
    """Raise ValueError unless rows hold exactly the expected test results."""
    if {row["split"] for row in rows} != {"test"}:
        raise ValueError(f"{name}: rows must come from the test split only.")
    keys = [(row["variant"], row["fold"], row["seed"], row["image"]) for row in rows]
    missing, extra = expected - set(keys), set(keys) - expected
    if missing or extra or len(keys) != len(set(keys)):
        raise ValueError(
            f"{name}: {len(missing)} missing, {len(extra)} unexpected and "
            f"{len(keys) - len(set(keys))} repeated rows. First missing: {sorted(missing)[:3]}"
        )


def unit_values(rows: Sequence[dict], unit: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Return {variant: {metric: {unit: value}}}.

    Every seed and image of a unit has the same weight, which equals averaging
    over seeds first and over images second.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"], row[unit]].append(row)
    values = defaultdict(lambda: defaultdict(dict))
    for (variant, name), group in sorted(groups.items()):
        for metric in METRICS[:-1]:
            values[variant][metric][name] = float(np.mean([float(r[metric]) for r in group]))
        pairs = sum(int(r["touching_pairs"]) for r in group)
        if pairs == 0:
            raise ValueError(f"{name} has no touching pair; the merge rate is undefined.")
        merged = sum(int(r["touching_merged"]) for r in group)
        values[variant]["touching_merge_rate"][name] = merged / pairs
    return values


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bootstrap_interval(
    differences: np.ndarray, n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> Tuple[float, float]:
    """Return the 95% percentile interval of the mean, resampling the units."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(n_resamples, len(differences)))
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def holm(p_values: Sequence[float]) -> List[float]:
    """Return Holm-adjusted p values in the given order."""
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def compare(a: Dict[str, float], b: Dict[str, float]) -> dict:
    """Compare two variants on the same units with paired differences a - b."""
    if set(a) != set(b):
        raise ValueError("The variants do not cover the same units.")
    differences = np.array([a[unit] - b[unit] for unit in sorted(a)])
    low, high = bootstrap_interval(differences)
    return {
        "n": len(differences),
        "mean_difference": float(differences.mean()),
        "ci_low": low,
        "ci_high": high,
        "n_positive": int((differences > 0).sum()),
        "p_value": float(wilcoxon(differences, alternative="two-sided").pvalue),
    }


def compare_all(values: dict, experiment: str) -> List[dict]:
    """Run all comparisons of one experiment, primary ones first."""
    primary = [
        {"experiment": experiment, "kind": "primary", "metric": "aji", "a": a, "b": b,
         **compare(values[a]["aji"], values[b]["aji"])}
        for a, b in PRIMARY
    ]
    for row, p in zip(primary, holm([row["p_value"] for row in primary])):
        row["p_holm"] = p
        row["p_holm_all"] = None  # filled in by correct_over_experiments()
    exploratory = [
        {"experiment": experiment, "kind": "exploratory", "metric": metric, "a": a, "b": b,
         **compare(values[a][metric], values[b][metric]), "p_holm": None, "p_holm_all": None}
        for a, b in (*PRIMARY, *EXPLORATORY)
        for metric in METRICS
        if a in values and b in values and not ((a, b) in PRIMARY and metric == "aji")
    ]
    return primary + exploratory


def correct_over_experiments(comparisons: List[dict]) -> None:
    """Fill p_holm_all of all primary comparisons in place."""
    primary = [row for row in comparisons if row["kind"] == "primary"]
    for row, p in zip(primary, holm([row["p_value"] for row in primary])):
        row["p_holm_all"] = p


def pooled_merge_rates(rows: Sequence[dict]) -> Dict[str, float]:
    """Return merged pairs divided by touching pairs over all rows of a variant."""
    pairs, merged = defaultdict(int), defaultdict(int)
    for row in rows:
        pairs[row["variant"]] += int(row["touching_pairs"])
        merged[row["variant"]] += int(row["touching_merged"])
    return {variant: merged[variant] / pairs[variant] for variant in pairs}


def summarize(values: dict, pooled: Dict[str, float], experiment: str) -> List[dict]:
    """Mean and standard deviation over the units, per variant and metric.

    "pooled" is only filled in for the touching merge rate.
    """
    return [
        {"experiment": experiment, "variant": variant, "metric": metric, "n_units": len(units),
         "mean": float(np.mean(list(units.values()))),
         "std": float(np.std(list(units.values()), ddof=1)),
         "pooled": pooled[variant] if metric == "touching_merge_rate" else None}
        for variant, metrics in values.items()
        for metric, units in metrics.items()
    ]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_csv(rows: List[dict], path: Path) -> None:
    """Write dicts with equal keys."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_tables(means: List[dict], comparisons: List[dict]) -> str:
    """Return all tables as Markdown."""
    lines = ["Generated by `scripts/analyze.py`. Do not edit.", ""]
    for experiment in EXPERIMENTS:
        rows = [m for m in means if m["experiment"] == experiment.name]
        cell = {
            (m["variant"], m["metric"]): f"{m['mean']:.4f} ± {m['std']:.4f}"
            if m["pooled"] is None else f"{m['pooled']:.4f}"
            for m in rows
        }
        lines += [
            f"## {experiment.title} (`{experiment.name}`)", "",
            f"Mean ± standard deviation (ddof=1) over {rows[0]['n_units']} {experiment.unit}s. "
            "The touching merge rate is pooled over all pairs; lower is better.", "",
            "| variant | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
            *(f"| {v} | " + " | ".join(cell[v, m] for m in METRICS) + " |"
              for v in dict.fromkeys(m["variant"] for m in rows)), "",
            "| kind | metric | comparison | mean difference | 95% interval | positive | p | p (Holm) | p (Holm, all) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in (c for c in comparisons if c["experiment"] == experiment.name):
            corrected = [
                "" if c[k] is None else f"{c[k]:.4f}" for k in ("p_holm", "p_holm_all")
            ]
            lines.append(
                f"| {c['kind']} | {c['metric']} | {c['a']} - {c['b']} | {c['mean_difference']:+.4f} "
                f"| [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['n_positive']}/{c['n']} "
                f"| {c['p_value']:.4f} | {corrected[0]} | {corrected[1]} |"
            )
        lines.append("")
    return "\n".join(lines)


def load_rows(experiment: Experiment) -> List[dict]:
    """Read the per-image table of one experiment and check that it is complete."""
    rows = read_per_image_csv(str(experiment.path()))
    check_complete(rows, expected_rows(experiment), experiment.name)
    return rows


def load_with_stardist(experiment: Experiment) -> List[dict]:
    """Read an experiment and append its StarDist rows, if it has any."""
    rows = load_rows(experiment)
    return rows + load_rows(stardist_experiment(experiment)) if experiment.stardist else rows


def main() -> int:
    """Analyse all experiments and write the tables."""
    parser = argparse.ArgumentParser(description="Statistics of the protocol.")
    parser.add_argument("--without-stardist", action="store_true",
                        help="leave out Stage 4, before it is finished")
    load = load_rows if parser.parse_args().without_stardist else load_with_stardist
    # Load everything first: nothing is written if any experiment is incomplete.
    rows = {e.name: load(e) for e in EXPERIMENTS}
    loaded = {e.name: unit_values(rows[e.name], e.unit) for e in EXPERIMENTS}
    means = [
        row for name, values in loaded.items()
        for row in summarize(values, pooled_merge_rates(rows[name]), name)
    ]
    comparisons = [row for name, values in loaded.items() for row in compare_all(values, name)]
    correct_over_experiments(comparisons)
    units = [
        {"experiment": name, "variant": variant, "metric": metric, "unit": unit, "value": value}
        for name, values in loaded.items()
        for variant, metrics in values.items()
        for metric, by_unit in metrics.items()
        for unit, value in by_unit.items()
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(units, OUTPUT_DIR / "units.csv")
    write_csv(means, OUTPUT_DIR / "means.csv")
    write_csv(comparisons, OUTPUT_DIR / "comparisons.csv")
    text = markdown_tables(means, comparisons)
    (OUTPUT_DIR / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    for c in comparisons:
        if c["kind"] == "primary":
            logger.info("%s: %s - %s AJI %+.4f [%+.4f, %+.4f], p=%.4f, Holm %.4f",
                        c["experiment"], c["a"], c["b"], c["mean_difference"], c["ci_low"],
                        c["ci_high"], c["p_value"], c["p_holm"])
    logger.info("Wrote %s", OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
