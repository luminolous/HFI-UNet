"""SDF regression loss for geometrically smooth distance prediction."""

import torch
import torch.nn as nn

__all__ = ["SDFLoss"]


class SDFLoss(nn.Module):
    """Regression loss between predicted and ground truth SDF.

    L1 (default) is more robust to large errors at nucleus centers than L2
    and does not over-penalize imprecise predictions far from boundaries.

    Near-boundary weighting (default ON):
        A plain mean over all pixels is dominated by the large background
        region, where the GT SDF saturates to +1 and is trivial to fit. The
        network can drive the loss down without learning the thin band around
        the zero-crossing -- exactly the region that controls instance
        separation. To counter this, each pixel is weighted by
            w = 1 + near_boundary_weight * exp(-(target_sdf^2) / (2*band^2))
        so pixels near the boundary (|target_sdf| small) contribute more. The
        loss is the weight-normalized mean error. Set near_boundary_weight=0
        to recover the plain unweighted L1/L2.

    Args:
        loss_type: "l1" for mean absolute error (default) or "l2" for MSE.
        near_boundary_weight: Extra weight applied at the zero-crossing.
                              0.0 disables weighting (plain L1/L2).
        band: Gaussian width (in normalized SDF units) of the near-boundary
              emphasis. ~0.2 corresponds to a few pixels at sdf_max_distance=20.
    """

    def __init__(
        self,
        loss_type: str = "l1",
        near_boundary_weight: float = 4.0,
        band: float = 0.2,
    ) -> None:
        super().__init__()
        lt = loss_type.lower()
        if lt not in ("l1", "l2"):
            raise ValueError(f"Unknown loss_type '{loss_type}'. Use 'l1' or 'l2'.")
        self.loss_type = lt
        self.near_boundary_weight = float(near_boundary_weight)
        self.band = float(band)

    def forward(
        self, pred_sdf: torch.Tensor, target_sdf: torch.Tensor
    ) -> torch.Tensor:
        """Compute (optionally near-boundary-weighted) SDF regression loss.

        Args:
            pred_sdf: Predicted SDF with shape (B, 1, H, W), values in (-1, 1).
            target_sdf: Ground truth SDF with shape (B, 1, H, W), values in [-1, 1].

        Returns:
            Scalar loss tensor.
        """
        if self.loss_type == "l1":
            err = torch.abs(pred_sdf - target_sdf)
        else:
            err = (pred_sdf - target_sdf) ** 2

        if self.near_boundary_weight <= 0.0 or self.band <= 0.0:
            return err.mean()

        w = 1.0 + self.near_boundary_weight * torch.exp(
            -(target_sdf ** 2) / (2.0 * self.band ** 2)
        )
        return (w * err).sum() / w.sum().clamp_min(1e-8)
