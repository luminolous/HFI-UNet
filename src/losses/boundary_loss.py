"""Boundary-aware loss with positive class weighting for rare boundary pixels."""

import torch
import torch.nn as nn

__all__ = ["BoundaryLoss"]


class BoundaryLoss(nn.Module):
    """Weighted BCE loss for sigmoid-activated boundary predictions.

    Boundary pixels are a small minority of the image. A positive class
    weight of 5.0 corrects this imbalance and pushes the network toward
    precise boundary localization.

    Expects SIGMOID-ACTIVATED predictions (probabilities in [0, 1]), matching
    the boundary head output convention of UNetMultiHead.

    Uses manual weighted BCE for numerical stability:
        loss = -mean(pos_weight * y * log(p + eps) + (1 - y) * log(1 - p + eps))

    Args:
        pos_weight: Multiplier applied to the positive (boundary) class loss.
                    Higher values penalize missed boundaries more strongly.
        eps: Small constant for numerical stability in log computations.
    """

    def __init__(self, pos_weight: float = 5.0, eps: float = 1e-7) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.eps = eps

    def forward(
        self, pred_boundary: torch.Tensor, target_boundary: torch.Tensor
    ) -> torch.Tensor:
        """Compute weighted BCE loss on boundary probability maps.

        Args:
            pred_boundary: Sigmoid-activated predictions with shape (B, 1, H, W),
                           values in [0, 1].
            target_boundary: Ground truth boundary map with shape (B, 1, H, W),
                             values in {0, 1}.

        Returns:
            Scalar loss tensor.
        """
        p = pred_boundary.clamp(self.eps, 1.0 - self.eps)
        pos_term = self.pos_weight * target_boundary * torch.log(p)
        neg_term = (1.0 - target_boundary) * torch.log(1.0 - p)
        loss = -(pos_term + neg_term).mean()
        return loss
