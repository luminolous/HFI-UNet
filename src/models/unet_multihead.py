"""Multi-head U-Net with 6-channel input and three output heads.

This is the proposed architecture for Hessian-Guided Feature Injection.
The backbone is identical to UNetBase; only the input channel count and
output heads differ.

Output heads:
    semantic: sigmoid, binary nucleus segmentation
    sdf: tanh, signed distance function prediction
    boundary: sigmoid, boundary probability map
"""

from typing import Dict

import torch
import torch.nn as nn

from src.models.blocks import ConvBlock, DownBlock, OutputHead, UpBlock

__all__ = ["UNetMultiHead"]


class UNetMultiHead(nn.Module):
    """U-Net with 6-channel Hessian input and three simultaneous output heads.

    Architecture:
        Input: (B, in_channels, H, W) - default 6 channels.
        Encoder: num_levels downsampling blocks.
        Bottleneck: single ConvBlock at maximum channel depth.
        Decoder: num_levels upsampling blocks with skip connections.
        Heads: three independent 1x1 conv heads branching from the final
               decoder features.

    Args:
        in_channels: Number of input channels. Default 6 for the Hessian
                     6-channel design. Set to 1 or 3 for ablation variants.
        base_filters: Filters in the first encoder block.
        num_levels: Encoder/decoder depth.
        use_bn: Whether to apply BatchNorm in ConvBlocks.
    """

    def __init__(
        self,
        in_channels: int = 6,
        base_filters: int = 64,
        num_levels: int = 4,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.num_levels = num_levels

        # Encoder
        self.encoders = nn.ModuleList()
        ch_in = in_channels
        self.encoder_channels = []
        for i in range(num_levels):
            ch_out = base_filters * (2 ** i)
            self.encoders.append(DownBlock(ch_in, ch_out, use_bn=use_bn))
            self.encoder_channels.append(ch_out)
            ch_in = ch_out

        # Bottleneck
        bottleneck_ch = base_filters * (2 ** num_levels)
        self.bottleneck = ConvBlock(ch_in, bottleneck_ch, use_bn=use_bn)

        # Decoder
        self.decoders = nn.ModuleList()
        ch_in = bottleneck_ch
        for i in reversed(range(num_levels)):
            ch_out = base_filters * (2 ** i)
            self.decoders.append(UpBlock(ch_in, ch_out, use_bn=use_bn))
            ch_in = ch_out

        final_ch = base_filters

        # Three independent output heads
        self.semantic_head = OutputHead(final_ch, 1, activation="sigmoid")
        self.sdf_head = OutputHead(final_ch, 1, activation="tanh")
        self.boundary_head = OutputHead(final_ch, 1, activation="sigmoid")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run a forward pass and return all three head outputs.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).

        Returns:
            Dict with keys:
                "semantic": (B, 1, H, W) float in [0, 1] via sigmoid.
                "sdf": (B, 1, H, W) float in (-1, 1) via tanh.
                "boundary": (B, 1, H, W) float in [0, 1] via sigmoid.
        """
        skips = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        return {
            "semantic": self.semantic_head(x),
            "sdf": self.sdf_head(x),
            "boundary": self.boundary_head(x),
        }
