"""Model inference functions for single images and batches."""

from typing import Dict

import torch
import torch.nn as nn

__all__ = ["predict_single", "predict_batch", "Predictor"]


def predict_single(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Run a forward pass on a single image tensor.

    Moves the tensor to device, runs the model in eval mode with no_grad,
    and returns the predictions dict. Adds a batch dimension if the input
    is 3D (C, H, W).

    Args:
        model: Trained UNetMultiHead (or any model returning a dict or tensor).
        image_tensor: Input tensor with shape (C, H, W) or (1, C, H, W).
        device: Device to run inference on.

    Returns:
        Dict with keys "semantic", "sdf", "boundary", each a
        (1, 1, H, W) tensor on CPU. For models that return a plain tensor,
        the dict key is "output".
    """
    model.eval()
    x = image_tensor.to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)

    with torch.no_grad():
        output = model(x)

    if isinstance(output, dict):
        return {k: v.cpu() for k, v in output.items()}
    return {"output": output.cpu()}


def predict_batch(
    model: nn.Module,
    image_batch: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Run a forward pass on a batched image tensor.

    Args:
        model: Trained model returning a dict or tensor.
        image_batch: Input tensor with shape (B, C, H, W).
        device: Device to run inference on.

    Returns:
        Dict of tensors on CPU, each with shape (B, 1, H, W).
    """
    model.eval()
    x = image_batch.to(device)
    with torch.no_grad():
        output = model(x)

    if isinstance(output, dict):
        return {k: v.cpu() for k, v in output.items()}
    return {"output": output.cpu()}


class Predictor:
    """High-level inference wrapper handling preprocessing and postprocessing.

    Wraps predict_single for convenient end-to-end use. Internally
    calls predict_single rather than duplicating forward-pass logic.

    Args:
        model: Trained model.
        config: Configuration dict. Reads inference.device.
    """

    def __init__(self, model: nn.Module, config: dict) -> None:
        self.model = model
        self.config = config
        infer_cfg = config.get("inference", {})
        device_str = infer_cfg.get("device", "cpu")
        self.device = torch.device(
            device_str
            if torch.cuda.is_available() or device_str == "cpu"
            else "cpu"
        )
        self.model.to(self.device)

    def predict(self, image_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run inference on one image tensor and return predictions.

        Args:
            image_tensor: Input tensor with shape (C, H, W) or (1, C, H, W).

        Returns:
            Dict of prediction tensors on CPU.
        """
        return predict_single(self.model, image_tensor, self.device)
