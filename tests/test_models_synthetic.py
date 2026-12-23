"""Category B smoke tests for the models module using synthetic tensors."""

import torch
import pytest


# ---- blocks.py tests ----

def test_convblock_forward():
    """ConvBlock maps (B, in_ch, H, W) to (B, out_ch, H, W)."""
    from src.models.blocks import ConvBlock

    block = ConvBlock(in_channels=3, out_channels=16)
    x = torch.randn(1, 3, 64, 64)
    out = block(x)
    assert out.shape == (1, 16, 64, 64)


def test_downblock_returns_skip_and_pooled():
    """DownBlock returns skip (H, W) and pooled (H/2, W/2)."""
    from src.models.blocks import DownBlock

    block = DownBlock(in_channels=3, out_channels=16)
    x = torch.randn(1, 3, 64, 64)
    skip, pooled = block(x)
    assert skip.shape == (1, 16, 64, 64)
    assert pooled.shape == (1, 16, 32, 32)


def test_upblock_restores_spatial_dims():
    """UpBlock doubles spatial dims and produces correct output channels."""
    from src.models.blocks import UpBlock

    block = UpBlock(in_channels=32, out_channels=16)
    x = torch.randn(1, 32, 32, 32)
    skip = torch.randn(1, 16, 64, 64)
    out = block(x, skip)
    assert out.shape == (1, 16, 64, 64)


def test_output_head_sigmoid():
    """OutputHead with sigmoid activation output is in [0, 1]."""
    from src.models.blocks import OutputHead

    head = OutputHead(in_channels=16, out_channels=1, activation="sigmoid")
    x = torch.randn(1, 16, 64, 64)
    out = head(x)
    assert out.shape == (1, 1, 64, 64)
    assert out.min().item() >= 0.0 - 1e-6
    assert out.max().item() <= 1.0 + 1e-6


def test_output_head_tanh():
    """OutputHead with tanh activation output is in (-1, 1)."""
    from src.models.blocks import OutputHead

    head = OutputHead(in_channels=16, out_channels=1, activation="tanh")
    x = torch.randn(1, 16, 64, 64)
    out = head(x)
    assert out.min().item() > -1.0 - 1e-6
    assert out.max().item() < 1.0 + 1e-6


def test_output_head_invalid_activation():
    """OutputHead raises ValueError for unknown activation string."""
    from src.models.blocks import OutputHead

    with pytest.raises(ValueError):
        OutputHead(in_channels=16, out_channels=1, activation="relu")


# ---- unet_base.py tests ----

def test_unet_base_forward():
    """UNetBase forward pass on (1, 3, 128, 128) produces (1, 1, 128, 128)."""
    from src.models.unet_base import UNetBase

    model = UNetBase(in_channels=3, out_channels=1, base_filters=16, num_levels=3)
    model.eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 128, 128)


def test_unet_base_sigmoid_range():
    """UNetBase with sigmoid output is in [0, 1]."""
    from src.models.unet_base import UNetBase

    model = UNetBase(in_channels=1, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.min().item() >= 0.0 - 1e-6
    assert out.max().item() <= 1.0 + 1e-6


def test_unet_base_grayscale_input():
    """UNetBase accepts 1-channel grayscale input."""
    from src.models.unet_base import UNetBase

    model = UNetBase(in_channels=1, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 64, 64)


# ---- unet_multihead.py tests ----

def test_unet_multihead_forward_shapes():
    """UNetMultiHead on (1, 6, 128, 128) returns all three head outputs."""
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=16, num_levels=3)
    model.eval()
    x = torch.randn(1, 6, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert set(out.keys()) == {"semantic", "sdf", "boundary"}
    assert out["semantic"].shape == (1, 1, 128, 128)
    assert out["sdf"].shape == (1, 1, 128, 128)
    assert out["boundary"].shape == (1, 1, 128, 128)


def test_unet_multihead_semantic_range():
    """Semantic head output is in [0, 1] (sigmoid)."""
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["semantic"].min().item() >= 0.0 - 1e-6
    assert out["semantic"].max().item() <= 1.0 + 1e-6


def test_unet_multihead_sdf_range():
    """SDF head output is in (-1, 1) (tanh)."""
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["sdf"].min().item() > -1.0 - 1e-6
    assert out["sdf"].max().item() < 1.0 + 1e-6


def test_unet_multihead_boundary_range():
    """Boundary head output is in [0, 1] (sigmoid)."""
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["boundary"].min().item() >= 0.0 - 1e-6
    assert out["boundary"].max().item() <= 1.0 + 1e-6


def test_unet_multihead_six_channel_input():
    """UNetMultiHead accepts exactly 6-channel input without error."""
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=8, num_levels=2)
    model.eval()
    x = torch.randn(2, 6, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["semantic"].shape == (2, 1, 64, 64)


def test_unet_multihead_param_count():
    """UNetMultiHead has more parameters than UNetBase (same backbone + extra heads)."""
    from src.models.unet_base import UNetBase
    from src.models.unet_multihead import UNetMultiHead

    base = UNetBase(in_channels=3, base_filters=16, num_levels=3)
    multi = UNetMultiHead(in_channels=6, base_filters=16, num_levels=3)

    base_params = sum(p.numel() for p in base.parameters())
    multi_params = sum(p.numel() for p in multi.parameters())

    assert multi_params > base_params, (
        f"Expected multi-head ({multi_params}) > base ({base_params})"
    )
    # Sanity: not unreasonably large (less than 200M params at base_filters=16)
    assert multi_params < 200_000_000


def test_models_package_imports():
    """Models package exports all expected symbols."""
    import src.models as models

    for name in ["ConvBlock", "DownBlock", "UpBlock", "OutputHead",
                 "UNetBase", "UNetMultiHead"]:
        assert hasattr(models, name), f"Missing export: {name}"
