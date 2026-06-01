"""Standard U-Net for baseline comparisons.

Single-head output with sigmoid activation for binary segmentation.
Used as Baseline-1 (grayscale input) and Baseline-2 (RGB input) in ablation.
"""

import torch
import torch.nn as nn

from src.models.blocks import ConvBlock, DownBlock, OutputHead, UpBlock

__all__ = ["UNetBase"]


class UNetBase(nn.Module):
    """Standard U-Net with configurable input channels and single output head.

    Architecture:
        Encoder: num_levels downsampling blocks doubling channels from
                 base_filters to base_filters * 2^(num_levels-1).
        Bottleneck: ConvBlock at base_filters * 2^num_levels channels.
        Decoder: num_levels upsampling blocks with skip connections.
        Output: Single 1x1 conv head with configurable activation.

    Args:
        in_channels: Number of input channels (1 for grayscale, 3 for RGB).
        out_channels: Number of output channels (typically 1).
        base_filters: Number of filters in the first encoder block.
                      Subsequent blocks double this value.
        num_levels: Number of encoder/decoder levels (depth of the U).
        output_activation: Activation for the output head: "sigmoid", "tanh",
                           or "none".
        use_bn: Whether to apply BatchNorm in ConvBlocks.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_filters: int = 64,
        num_levels: int = 4,
        output_activation: str = "sigmoid",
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

        # Output head
        self.head = OutputHead(ch_in, out_channels, activation=output_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through the U-Net.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).

        Returns:
            Output tensor with shape (B, out_channels, H, W).
        """
        skips = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        return self.head(x)
