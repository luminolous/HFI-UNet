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

    The boundary head is trained with raw logits (BCEWithLogitsLoss internally),
    while the semantic and SDF heads are trained with activated outputs.
    Therefore:
        predictions["semantic"] should be sigmoid-activated.
        predictions["sdf"] should be tanh-activated.
        predictions["boundary"] should be RAW LOGITS (no sigmoid).

    This matches the output convention of UNetMultiHead, which applies
    activations for semantic and sdf but not for boundary in the forward pass.

    Design note: UNetMultiHead currently applies sigmoid to the boundary head.
    When using CombinedLoss, pass the pre-activation boundary logits or set
    boundary_head activation to "none" in the model. The loss handles
    sigmoid internally for numerical stability.

    For convenience, this loss also accepts sigmoid-activated boundary
    predictions by detecting the value range: if all values are in [0, 1],
    it falls back to standard BCELoss automatically.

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
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.sdf_weight = sdf_weight
        self.boundary_weight = boundary_weight

        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.sdf_loss = SDFLoss(loss_type=sdf_loss_type)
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
