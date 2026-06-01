"""SDF regression loss for geometrically smooth distance prediction."""

import torch
import torch.nn as nn

__all__ = ["SDFLoss"]


class SDFLoss(nn.Module):
    """Regression loss between predicted and ground truth SDF.

    L1 (default) is more robust to large errors at nucleus centers than L2
    and does not over-penalize imprecise predictions far from boundaries.

    Args:
        loss_type: "l1" for mean absolute error (default) or "l2" for MSE.
    """

    def __init__(self, loss_type: str = "l1") -> None:
        super().__init__()
        lt = loss_type.lower()
        if lt == "l1":
            self.criterion = nn.L1Loss()
        elif lt == "l2":
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss_type '{loss_type}'. Use 'l1' or 'l2'.")

    def forward(
        self, pred_sdf: torch.Tensor, target_sdf: torch.Tensor
    ) -> torch.Tensor:
        """Compute SDF regression loss.

        Args:
            pred_sdf: Predicted SDF with shape (B, 1, H, W), values in (-1, 1).
            target_sdf: Ground truth SDF with shape (B, 1, H, W), values in [-1, 1].

        Returns:
            Scalar loss tensor.
        """
        return self.criterion(pred_sdf, target_sdf)
