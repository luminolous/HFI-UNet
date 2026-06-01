"""Reusable convolutional building blocks for U-Net architectures."""

import torch
import torch.nn as nn

__all__ = ["ConvBlock", "DownBlock", "UpBlock", "OutputHead"]


class ConvBlock(nn.Module):
    """Two consecutive Conv2d + BatchNorm + ReLU layers.

    Standard double-convolution unit used in U-Net encoder and decoder.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.
        kernel_size: Convolution kernel size (default 3, maintains spatial dims
                     with padding=1).
        use_bn: Whether to apply BatchNorm after each convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers = []
        for i in range(2):
            in_ch = in_channels if i == 0 else out_channels
            layers.append(
                nn.Conv2d(in_ch, out_channels, kernel_size, padding=padding, bias=not use_bn)
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply double convolution.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).

        Returns:
            Tensor with shape (B, out_channels, H, W).
        """
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder block: ConvBlock followed by 2x2 MaxPool.

    Halves spatial dimensions and doubles channel depth.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels after convolution.
        use_bn: Whether to apply BatchNorm in the ConvBlock.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels, use_bn=use_bn)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple:
        """Apply convolution then pooling.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).

        Returns:
            Tuple (skip, pooled) where skip has shape (B, out_channels, H, W)
            and pooled has shape (B, out_channels, H/2, W/2). The skip
            connection is returned for use in the decoder.
        """
        skip = self.conv(x)
        pooled = self.pool(skip)
        return skip, pooled


class UpBlock(nn.Module):
    """Decoder block: transposed convolution, skip connection concat, ConvBlock.

    Doubles spatial dimensions and applies a double convolution after
    concatenating the corresponding encoder skip features.

    Args:
        in_channels: Number of channels coming from the previous decoder stage.
        out_channels: Number of output channels after the ConvBlock.
        use_bn: Whether to apply BatchNorm in the ConvBlock.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        # After concat with skip: in_channels = out_channels (from up) + out_channels (skip)
        self.conv = ConvBlock(out_channels * 2, out_channels, use_bn=use_bn)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample, concatenate skip, then apply convolution.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).
            skip: Skip connection tensor from the encoder with shape
                  (B, out_channels, 2H, 2W).

        Returns:
            Tensor with shape (B, out_channels, 2H, 2W).
        """
        x = self.up(x)

        # Pad if spatial dims differ due to odd input sizes
        if x.shape != skip.shape:
            diff_h = skip.shape[2] - x.shape[2]
            diff_w = skip.shape[3] - x.shape[3]
            x = nn.functional.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                                       diff_h // 2, diff_h - diff_h // 2])

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutputHead(nn.Module):
    """Final 1x1 convolution head with optional activation.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output channels (usually 1).
        activation: Activation to apply after the convolution.
                    Accepts "sigmoid", "tanh", or "none".
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        act = activation.lower()
        if act == "sigmoid":
            self.act: nn.Module = nn.Sigmoid()
        elif act == "tanh":
            self.act = nn.Tanh()
        elif act == "none":
            self.act = nn.Identity()
        else:
            raise ValueError(
                f"Unknown activation '{activation}'. Use 'sigmoid', 'tanh', or 'none'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 1x1 conv and activation.

        Args:
            x: Input tensor with shape (B, in_channels, H, W).

        Returns:
            Tensor with shape (B, out_channels, H, W).
        """
        return self.act(self.conv(x))
