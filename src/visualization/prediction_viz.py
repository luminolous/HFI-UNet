"""Visualization utilities for model predictions and instance segmentation."""

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["visualize_prediction", "visualize_instance_map"]


def visualize_prediction(
    image: np.ndarray,
    prediction: Dict[str, np.ndarray],
    ground_truth: Optional[Dict[str, np.ndarray]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Display input image alongside all three model prediction heads.

    Optionally overlays ground truth contours for comparison.

    Layout (without GT): [Image | Semantic | SDF | Boundary]
    Layout (with GT):    [Image | Semantic | GT Semantic | SDF | Boundary]

    Args:
        image: Grayscale or RGB image with shape (H, W) or (H, W, 3).
               Values in [0, 1] or [0, 255].
        prediction: Dict with keys "semantic", "sdf", "boundary". Each is
                    a 2D array with shape (H, W).
        ground_truth: Optional dict with keys "semantic_mask", "sdf",
                      "boundary" for side-by-side comparison.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    n_cols = 5 if ground_truth is not None else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    def _show(ax, data, title, cmap="gray", vmin=None, vmax=None):
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    img_display = image
    if img_display.max() > 1.0:
        img_display = img_display / 255.0

    idx = 0
    _show(axes[idx], img_display, "Input")
    idx += 1

    _show(axes[idx], prediction["semantic"], "Pred Semantic", cmap="hot", vmin=0, vmax=1)
    idx += 1

    if ground_truth is not None:
        _show(axes[idx], ground_truth.get("semantic_mask", np.zeros_like(prediction["semantic"])),
              "GT Semantic", cmap="hot", vmin=0, vmax=1)
        idx += 1

    _show(axes[idx], prediction["sdf"], "Pred SDF", cmap="coolwarm", vmin=-1, vmax=1)
    idx += 1

    _show(axes[idx], prediction["boundary"], "Pred Boundary", cmap="hot", vmin=0, vmax=1)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig


def visualize_instance_map(
    image: np.ndarray,
    instance_map: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Overlay a colored instance segmentation map on a grayscale image.

    Each nucleus instance is assigned a distinct color using a qualitative
    colormap. Background (label 0) is transparent.

    Args:
        image: Grayscale image with shape (H, W), values in [0, 1] or [0, 255].
        instance_map: Integer array (H, W). 0 = background; each nucleus has
                      a unique positive integer label.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure object.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    img = image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Input Image", fontsize=11)
    axes[0].axis("off")

    n_instances = int(instance_map.max())
    cmap = plt.get_cmap("tab20", max(n_instances, 1))

    colored = np.zeros((*instance_map.shape, 4), dtype=np.float32)
    for iid in range(1, n_instances + 1):
        mask = instance_map == iid
        color = cmap(iid % 20)
        colored[mask, :3] = color[:3]
        colored[mask, 3] = 0.7

    axes[1].imshow(img, cmap="gray")
    axes[1].imshow(colored)
    axes[1].set_title(f"Instances (n={n_instances})", fontsize=11)
    axes[1].axis("off")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig
