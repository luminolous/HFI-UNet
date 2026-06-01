"""Result visualization utilities for training curves, comparisons, and ablations."""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "plot_learning_curves",
    "plot_metric_comparison",
    "plot_data_efficiency",
    "plot_ablation_heatmap",
]


def plot_learning_curves(
    history: Dict[str, List[float]],
    metrics: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training and validation loss/metric curves over epochs.

    Args:
        history: Dict mapping metric names to lists of per-epoch values.
                 Expects keys like "train_total", "val_total", "train_dice", etc.
                 Any key prefixed with "train_" or "val_" is auto-detected.
        metrics: Optional list of metric base names to plot (e.g. ["total", "dice"]).
                 If None, plots all base names found in history.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    train_keys = [k for k in history if k.startswith("train_")]
    base_names = sorted({k[len("train_"):] for k in train_keys})

    if metrics is not None:
        base_names = [m for m in base_names if m in metrics]

    if not base_names:
        base_names = ["total"]

    n = len(base_names)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, base in zip(axes, base_names):
        train_vals = history.get(f"train_{base}", [])
        val_vals = history.get(f"val_{base}", [])

        epochs = range(1, len(train_vals) + 1)
        if train_vals:
            ax.plot(epochs, train_vals, label="Train", linewidth=1.5)
        if val_vals:
            val_epochs = range(1, len(val_vals) + 1)
            ax.plot(val_epochs, val_vals, label="Val", linewidth=1.5, linestyle="--")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(base.capitalize())
        ax.set_title(f"{base.capitalize()} Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig


def plot_metric_comparison(
    results: Dict[str, float],
    metric: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart comparing a single metric across multiple methods.

    Args:
        results: Dict mapping method name to metric value.
                 Example: {"U-Net": 0.62, "HFI-UNet": 0.71}.
        metric: Name of the metric being compared (used for axis label and title).
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    methods = list(results.keys())
    values = [results[m] for m in methods]

    fig, ax = plt.subplots(figsize=(max(6, len(methods) * 1.2), 5))
    colors = plt.get_cmap("Set2")(np.linspace(0, 1, len(methods)))
    bars = ax.bar(methods, values, color=colors, edgecolor="black", linewidth=0.7)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("Method")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} Comparison")
    ax.set_ylim(0, min(1.0, max(values) * 1.2))
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig


def plot_data_efficiency(
    results: Dict[str, Dict[float, float]],
    metric: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Line plot comparing metric vs training data fraction for multiple methods.

    Args:
        results: Dict mapping method name to a dict of
                 {data_fraction: metric_value}.
                 Example: {"Proposed": {0.25: 0.5, 0.5: 0.65, 1.0: 0.72}}.
        metric: Metric name for axis label and title.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for method_name, data in results.items():
        fractions = sorted(data.keys())
        values = [data[f] for f in fractions]
        ax.plot(
            [f * 100 for f in fractions],
            values,
            marker="o",
            label=method_name,
            linewidth=1.8,
        )

    ax.set_xlabel("Training Data (%)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Data Efficiency: {metric.upper()} vs Training Size")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig


def plot_ablation_heatmap(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Heatmap showing metric values across loss ablation configurations.

    Args:
        results: Nested dict mapping configuration name to a dict of
                 {metric_name: value}.
                 Example: {"Dice Only": {"aji": 0.6, "pq": 0.58}, ...}.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    configs = list(results.keys())
    if not configs:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig

    metrics = list(results[configs[0]].keys())
    data = np.array([[results[c].get(m, 0.0) for m in metrics] for c in configs])

    fig, ax = plt.subplots(figsize=(max(6, len(metrics) * 1.5), max(4, len(configs) * 0.8)))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.upper() for m in metrics], rotation=30, ha="right")
    ax.set_yticks(range(len(configs)))
    ax.set_yticklabels(configs)
    ax.set_title("Loss Ablation: Metric Heatmap")

    for i in range(len(configs)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")

    plt.colorbar(im, ax=ax)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig
