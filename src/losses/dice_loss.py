"""Dice loss for binary semantic segmentation."""

import torch
import torch.nn as nn

__all__ = ["DiceLoss"]


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation with class imbalance handling.

    Computes 1 - Dice coefficient, where the Dice coefficient is:
        Dice = (2 * sum(P * G) + smooth) / (sum(P) + sum(G) + smooth)

    Operates on probabilities (after sigmoid), not logits. Predictions should
    be passed through sigmoid before this loss if using raw network output.

    Args:
        smooth: Laplace smoothing term to prevent division by zero and
                improve gradient behavior near perfect predictions.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute soft Dice loss.

        Args:
            pred: Predicted probabilities with shape (B, 1, H, W), values in [0, 1].
            target: Ground truth binary mask with shape (B, 1, H, W), values in {0, 1}.

        Returns:
            Scalar loss tensor. Value 0 for perfect prediction, 1 for worst case.
        """
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)

        intersection = (pred_flat * target_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        return 1.0 - dice
