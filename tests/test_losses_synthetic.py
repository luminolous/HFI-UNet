"""Category B and C smoke tests for the losses module using synthetic tensors."""

import torch
import pytest


def make_pred_target(b: int = 2, h: int = 32, w: int = 32):
    """Return a random prediction and binary ground truth pair."""
    pred = torch.sigmoid(torch.randn(b, 1, h, w))
    target = (torch.rand(b, 1, h, w) > 0.5).float()
    return pred, target


def make_sdf_pair(b: int = 2, h: int = 32, w: int = 32):
    """Return a random SDF prediction and ground truth pair in [-1, 1]."""
    pred = torch.tanh(torch.randn(b, 1, h, w))
    target = torch.clamp(torch.randn(b, 1, h, w), -1.0, 1.0)
    return pred, target


# ---- dice_loss.py tests ----

def test_dice_loss_perfect_pred():
    """DiceLoss is near zero when prediction equals target."""
    from src.losses.dice_loss import DiceLoss

    loss_fn = DiceLoss(smooth=1.0)
    pred = torch.ones(2, 1, 32, 32) * 0.99
    target = torch.ones(2, 1, 32, 32)
    loss = loss_fn(pred, target)
    assert loss.item() < 0.05, f"Expected near-zero loss, got {loss.item()}"


def test_dice_loss_inverted_pred():
    """DiceLoss is near 1 when prediction is completely inverted."""
    from src.losses.dice_loss import DiceLoss

    loss_fn = DiceLoss(smooth=1e-6)
    target = torch.zeros(2, 1, 32, 32)
    target[:, :, 8:24, 8:24] = 1.0
    pred = 1.0 - target
    loss = loss_fn(pred, target)
    assert loss.item() > 0.8, f"Expected high loss for inverted pred, got {loss.item()}"


def test_dice_loss_returns_scalar():
    """DiceLoss forward returns a scalar tensor."""
    from src.losses.dice_loss import DiceLoss

    pred, target = make_pred_target()
    loss = DiceLoss()(pred, target)
    assert loss.shape == torch.Size([])


def test_dice_loss_range():
    """DiceLoss is always in [0, 1] for valid inputs."""
    from src.losses.dice_loss import DiceLoss

    loss_fn = DiceLoss()
    for _ in range(5):
        pred, target = make_pred_target()
        loss = loss_fn(pred, target)
        assert 0.0 - 1e-6 <= loss.item() <= 1.0 + 1e-6


# ---- sdf_loss.py tests ----

def test_sdf_loss_perfect_pred():
    """SDFLoss is 0 when prediction equals target."""
    from src.losses.sdf_loss import SDFLoss

    loss_fn = SDFLoss(loss_type="l1")
    pred, target = make_sdf_pair()
    loss = SDFLoss()(pred, pred)
    assert loss.item() < 1e-6, f"Expected zero loss for identical tensors, got {loss.item()}"


def test_sdf_loss_l1_vs_l2():
    """SDFLoss supports both l1 and l2 variants without error."""
    from src.losses.sdf_loss import SDFLoss

    pred, target = make_sdf_pair()
    l1 = SDFLoss(loss_type="l1")(pred, target)
    l2 = SDFLoss(loss_type="l2")(pred, target)
    assert l1.item() >= 0.0
    assert l2.item() >= 0.0


def test_sdf_loss_invalid_type():
    """SDFLoss raises ValueError for unknown loss type."""
    from src.losses.sdf_loss import SDFLoss

    with pytest.raises(ValueError):
        SDFLoss(loss_type="huber")


def test_sdf_loss_returns_scalar():
    """SDFLoss returns a scalar tensor."""
    from src.losses.sdf_loss import SDFLoss

    pred, target = make_sdf_pair()
    loss = SDFLoss()(pred, target)
    assert loss.shape == torch.Size([])


# ---- boundary_loss.py tests ----

def test_boundary_loss_runs():
    """BoundaryLoss forward pass runs without error."""
    from src.losses.boundary_loss import BoundaryLoss

    pred, target = make_pred_target()
    loss = BoundaryLoss(pos_weight=5.0)(pred, target)
    assert loss.item() >= 0.0


def test_boundary_loss_returns_scalar():
    """BoundaryLoss returns a scalar tensor."""
    from src.losses.boundary_loss import BoundaryLoss

    pred, target = make_pred_target()
    loss = BoundaryLoss()(pred, target)
    assert loss.shape == torch.Size([])


def test_boundary_loss_perfect_pred():
    """BoundaryLoss is near zero when prediction matches target exactly."""
    from src.losses.boundary_loss import BoundaryLoss

    target = torch.zeros(2, 1, 32, 32)
    target[:, :, 15, 15] = 1.0
    pred = target.clone().clamp(1e-4, 1.0 - 1e-4)
    loss = BoundaryLoss(pos_weight=5.0)(pred, target)
    assert loss.item() < 1.0, f"Expected low loss for correct pred, got {loss.item()}"


# ---- combined_loss.py tests ----

def _make_batch(b: int = 2, h: int = 32, w: int = 32):
    """Return predictions and targets dicts matching CombinedLoss interface."""
    predictions = {
        "semantic": torch.sigmoid(torch.randn(b, 1, h, w)),
        "sdf": torch.tanh(torch.randn(b, 1, h, w)),
        "boundary": torch.sigmoid(torch.randn(b, 1, h, w)),
    }
    targets = {
        "semantic_mask": (torch.rand(b, 1, h, w) > 0.5).float(),
        "sdf": torch.clamp(torch.randn(b, 1, h, w), -1.0, 1.0),
        "boundary": (torch.rand(b, 1, h, w) > 0.8).float(),
    }
    return predictions, targets


def test_combined_loss_keys():
    """CombinedLoss returns dict with all required keys."""
    from src.losses.combined_loss import CombinedLoss

    loss_fn = CombinedLoss()
    preds, targets = _make_batch()
    result = loss_fn(preds, targets)
    for key in ["total", "dice", "sdf", "boundary"]:
        assert key in result, f"Missing key: {key}"
        assert result[key].shape == torch.Size([])


def test_combined_loss_components_weighted_sum():
    """CombinedLoss total equals weighted sum of components."""
    from src.losses.combined_loss import CombinedLoss

    dw, sw, bw = 0.4, 0.4, 0.2
    loss_fn = CombinedLoss(dice_weight=dw, sdf_weight=sw, boundary_weight=bw)
    preds, targets = _make_batch()
    result = loss_fn(preds, targets)

    expected_total = dw * result["dice"] + sw * result["sdf"] + bw * result["boundary"]
    assert abs(result["total"].item() - expected_total.item()) < 1e-5, (
        f"Total {result['total'].item()} != weighted sum {expected_total.item()}"
    )


def test_combined_loss_all_positive():
    """All CombinedLoss components are non-negative."""
    from src.losses.combined_loss import CombinedLoss

    loss_fn = CombinedLoss()
    preds, targets = _make_batch()
    result = loss_fn(preds, targets)
    for key in ["total", "dice", "sdf", "boundary"]:
        assert result[key].item() >= 0.0, f"{key} loss is negative: {result[key].item()}"


def test_losses_package_imports():
    """Losses package exports all expected symbols."""
    import src.losses as losses

    for name in ["DiceLoss", "SDFLoss", "BoundaryLoss", "CombinedLoss"]:
        assert hasattr(losses, name), f"Missing export: {name}"


# ---- Category C: backprop test ----

def test_loss_backward():
    """Category C: combined loss backprop flows gradients through model params."""
    from src.losses.combined_loss import CombinedLoss
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    model.train()
    loss_fn = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(1, 6, 32, 32)
    targets = {
        "semantic_mask": (torch.rand(1, 1, 32, 32) > 0.5).float(),
        "sdf": torch.clamp(torch.randn(1, 1, 32, 32), -1.0, 1.0),
        "boundary": (torch.rand(1, 1, 32, 32) > 0.8).float(),
    }

    optimizer.zero_grad()
    preds = model(x)
    result = loss_fn(preds, targets)
    result["total"].backward()

    # Verify at least one parameter has a non-zero gradient
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.parameters()
    )
    assert has_grad, "No gradients found after backward pass"
    assert result["total"].item() >= 0.0
