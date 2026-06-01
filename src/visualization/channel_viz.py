"""Visualization utilities for the 6-channel Hessian input tensor."""

from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["visualize_six_channels"]

_DEFAULT_TITLES = [
    "Original H&E",
    "Local Maxima",
    "Saddle Points",
    "Hessian Det.",
    "SDF Approx.",
    "Eigenvalue Ratio",
]

_DEFAULT_CMAPS = ["gray", "hot", "RdYlBu_r", "seismic", "coolwarm", "viridis"]


def visualize_six_channels(
    channels: np.ndarray,
    titles: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (18, 6),
) -> plt.Figure:
    """Display all 6 Hessian input channels in a 2-row, 3-column grid.

    Each subplot uses an appropriate colormap: grayscale for the original
    image channel, and perceptually distinct colormaps for the derived
    feature channels.

    Args:
        channels: Array with shape (H, W, 6). Values should be in [0, 1]
                  (normalized). Channels are indexed as:
                  0=Original, 1=LocalMaxima, 2=SaddlePoints,
                  3=HessianDet, 4=SDFApprox, 5=EigenvalueRatio.
        titles: Optional list of 6 subplot titles. Defaults to descriptive
                names for each channel.
        save_path: Optional file path to save the figure (PNG, PDF, etc.).
                   Parent directory must exist.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object. Close it with plt.close(fig) when done.

    Raises:
        ValueError: If channels does not have shape (H, W, 6).
    """
    if channels.ndim != 3 or channels.shape[2] != 6:
        raise ValueError(
            f"Expected (H, W, 6) array, got {channels.shape}"
        )

    used_titles = titles if titles is not None else _DEFAULT_TITLES

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes_flat = axes.flatten()

    for i in range(6):
        ax = axes_flat[i]
        cmap = _DEFAULT_CMAPS[i]
        im = ax.imshow(channels[:, :, i], cmap=cmap, vmin=0, vmax=1)
        ax.set_title(used_titles[i], fontsize=11)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig
