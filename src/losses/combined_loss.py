"""Combined weighted loss for joint optimization of all three output heads."""

from typing import Dict

import torch
import torch.nn as nn

from src.losses.boundary_loss import BoundaryLoss
from src.losses.dice_loss import DiceLoss
from src.losses.sdf_loss import SDFLoss

__all__ = ["CombinedLoss"]


class CombinedLoss(nn.Module):
    """Weighted combination of Dice, SDF regression, and boundary losses.

    Total loss:
        L_total = dice_weight * L_dice + sdf_weight * L_sdf
                  + boundary_weight * L_boundary

    Default weights from research plan: 0.4 / 0.4 / 0.2.

    All three heads expect sigmoid/tanh-activated outputs (not logits):
        predictions["semantic"]  -- sigmoid-activated (B, 1, H, W), values in [0, 1].
        predictions["sdf"]       -- tanh-activated (B, 1, H, W), values in [-1, 1].
        predictions["boundary"]  -- sigmoid-activated (B, 1, H, W), values in [0, 1].

    BoundaryLoss uses a manual weighted-BCE formula (not BCEWithLogitsLoss) and
    expects sigmoid-activated inputs. This matches UNetMultiHead's boundary head,
    which applies sigmoid in its forward pass.

    Args:
        dice_weight: Weight for Dice loss component.
        sdf_weight: Weight for SDF regression loss component.
        boundary_weight: Weight for boundary BCE loss component.
        sdf_loss_type: Regression loss type for SDF: "l1" or "l2".
        boundary_pos_weight: Positive class weight for boundary BCE.
        dice_smooth: Smoothing term for Dice loss.
    """

    def __init__(
        self,
        dice_weight: float = 0.4,
        sdf_weight: float = 0.4,
        boundary_weight: float = 0.2,
        sdf_loss_type: str = "l1",
        boundary_pos_weight: float = 5.0,
        dice_smooth: float = 1.0,
        sdf_near_boundary_weight: float = 4.0,
        sdf_boundary_band: float = 0.2,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.sdf_weight = sdf_weight
        self.boundary_weight = boundary_weight

        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.sdf_loss = SDFLoss(
            loss_type=sdf_loss_type,
            near_boundary_weight=sdf_near_boundary_weight,
            band=sdf_boundary_band,
        )
        self.boundary_loss = BoundaryLoss(pos_weight=boundary_pos_weight)

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute the combined loss and return all components.

        Args:
            predictions: Dict with keys "semantic", "sdf", "boundary".
                         "semantic": sigmoid-activated (B, 1, H, W).
                         "sdf": tanh-activated (B, 1, H, W).
                         "boundary": logits OR sigmoid-activated (B, 1, H, W).
            targets: Dict with keys "semantic_mask", "sdf", "boundary".
                     All shapes (B, 1, H, W). Values:
                         "semantic_mask": binary float {0, 1}.
                         "sdf": float in [-1, 1].
                         "boundary": binary float {0, 1}.

        Returns:
            Dict with scalar tensors:
                "total": weighted sum of all components.
                "dice": Dice loss value (unweighted).
                "sdf": SDF loss value (unweighted).
                "boundary": boundary loss value (unweighted).
        """
        l_dice = self.dice_loss(predictions["semantic"], targets["semantic_mask"])
        l_sdf = self.sdf_loss(predictions["sdf"], targets["sdf"])
        l_boundary = self.boundary_loss(predictions["boundary"], targets["boundary"])

        total = (
            self.dice_weight * l_dice
            + self.sdf_weight * l_sdf
            + self.boundary_weight * l_boundary
        )

        return {
            "total": total,
            "dice": l_dice,
            "sdf": l_sdf,
            "boundary": l_boundary,
        }
