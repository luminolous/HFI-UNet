"""Category C smoke tests: mini training loop with synthetic data.

All tests run on CPU with tiny models (base_filters=4) and small spatial
dimensions (32x32) to complete well within the 10-second budget.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_synthetic_loader(
    num_batches: int = 4,
    batch_size: int = 2,
    in_channels: int = 6,
    spatial: int = 32,
) -> DataLoader:
    """Build a DataLoader that yields synthetic dicts of tensors.

    Returns a DataLoader over a custom dataset whose __getitem__ returns
    a dict matching the expected keys for Trainer / train_one_step.
    """
    from torch.utils.data import Dataset

    class SyntheticDataset(Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return n

        def __getitem__(self, idx):
            return {
                "image": torch.randn(in_channels, spatial, spatial),
                "semantic_mask": (torch.rand(1, spatial, spatial) > 0.5).float(),
                "sdf": torch.clamp(torch.randn(1, spatial, spatial), -1.0, 1.0),
                "boundary": (torch.rand(1, spatial, spatial) > 0.8).float(),
            }

    n = num_batches * batch_size
    ds = SyntheticDataset(n)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def test_mini_training_run():
    """Category C: 2-epoch training loop with synthetic data.

    Verifies:
        1. Training loss is computed at every step.
        2. Model parameters change after training (gradients flowed).
        3. No errors are raised.

    Must complete in under 10 seconds on CPU.
    """
    from src.losses.combined_loss import CombinedLoss
    from src.models.unet_multihead import UNetMultiHead
    from src.training.trainer import Trainer

    torch.manual_seed(0)

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    loss_fn = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_loader = make_synthetic_loader(num_batches=4, batch_size=2, spatial=32)

    # Snapshot initial params
    params_before = [p.clone().detach() for p in model.parameters()]

    config = {"training": {"max_epochs": 2, "device": "cpu"}}
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=None,
        loss_fn=loss_fn,
        optimizer=optimizer,
        config=config,
    )
    history = trainer.train()

    # Loss history populated
    assert len(history["train_loss"]) == 2, "Expected 2 epochs in history"
    for loss_val in history["train_loss"]:
        assert loss_val >= 0.0, f"Negative loss: {loss_val}"

    # Parameters changed after training
    params_after = list(model.parameters())
    changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(params_before, params_after)
    )
    assert changed, "Model parameters did not change after training"


def test_train_one_step_returns_losses():
    """train_one_step returns a dict with all loss keys."""
    from src.losses.combined_loss import CombinedLoss
    from src.models.unet_multihead import UNetMultiHead
    from src.training.trainer import train_one_step

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    loss_fn = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    batch = {
        "image": torch.randn(2, 6, 32, 32),
        "semantic_mask": (torch.rand(2, 1, 32, 32) > 0.5).float(),
        "sdf": torch.clamp(torch.randn(2, 1, 32, 32), -1.0, 1.0),
        "boundary": (torch.rand(2, 1, 32, 32) > 0.8).float(),
    }

    losses = train_one_step(model, batch, loss_fn, optimizer, device)

    for key in ["total", "dice", "sdf", "boundary"]:
        assert key in losses, f"Missing key: {key}"
        assert isinstance(losses[key], float)
        assert losses[key] >= 0.0


def test_validate_one_step_no_grad():
    """validate_one_step does not accumulate gradients."""
    from src.losses.combined_loss import CombinedLoss
    from src.models.unet_multihead import UNetMultiHead
    from src.training.trainer import validate_one_step

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    loss_fn = CombinedLoss()
    device = torch.device("cpu")

    batch = {
        "image": torch.randn(2, 6, 32, 32),
        "semantic_mask": (torch.rand(2, 1, 32, 32) > 0.5).float(),
        "sdf": torch.clamp(torch.randn(2, 1, 32, 32), -1.0, 1.0),
        "boundary": (torch.rand(2, 1, 32, 32) > 0.8).float(),
    }

    losses = validate_one_step(model, batch, loss_fn, device)

    # Verify no gradients were stored
    for p in model.parameters():
        assert p.grad is None, "validate_one_step should not accumulate gradients"

    assert "total" in losses
    assert losses["total"] >= 0.0


def test_train_one_epoch_returns_averaged_losses():
    """train_one_epoch returns averaged losses over all batches."""
    from src.losses.combined_loss import CombinedLoss
    from src.models.unet_multihead import UNetMultiHead
    from src.training.trainer import train_one_epoch

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    loss_fn = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    loader = make_synthetic_loader(num_batches=3, batch_size=2, spatial=32)
    epoch_losses = train_one_epoch(model, loader, loss_fn, optimizer, device)

    for key in ["total", "dice", "sdf", "boundary"]:
        assert key in epoch_losses
        assert epoch_losses[key] >= 0.0


def test_early_stopping_triggers():
    """EarlyStopping returns 'stop' after patience epochs with no improvement."""
    from src.training.callbacks import EarlyStopping

    cb = EarlyStopping(patience=3, monitor="total", mode="min")

    # Simulate constant loss (no improvement)
    results = []
    for epoch in range(1, 6):
        result = cb.on_epoch_end({
            "epoch": epoch,
            "train": {"total": 0.5},
            "val": {"total": 0.5},
        })
        results.append(result)

    # First call sets best; next 3 calls with same value should trigger stop
    assert "stop" in results, f"Expected 'stop' after patience exhausted: {results}"


def test_get_scheduler_cosine():
    """get_scheduler returns CosineAnnealingLR for 'cosine' config."""
    from torch.optim.lr_scheduler import CosineAnnealingLR

    from src.training.lr_scheduler import get_scheduler

    model = nn.Linear(4, 4)
    opt = torch.optim.Adam(model.parameters())
    config = {"training": {"lr_scheduler": "cosine", "cosine_t_max": 10}}
    scheduler = get_scheduler(opt, config)
    assert isinstance(scheduler, CosineAnnealingLR)


def test_get_scheduler_plateau():
    """get_scheduler returns ReduceLROnPlateau for 'plateau' config."""
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    from src.training.lr_scheduler import get_scheduler

    model = nn.Linear(4, 4)
    opt = torch.optim.Adam(model.parameters())
    config = {"training": {"lr_scheduler": "plateau"}}
    scheduler = get_scheduler(opt, config)
    assert isinstance(scheduler, ReduceLROnPlateau)


def test_training_package_imports():
    """Training package exports all expected symbols."""
    import src.training as training

    expected = [
        "train_one_step", "validate_one_step", "train_one_epoch", "validate",
        "Trainer", "Callback", "EarlyStopping", "ModelCheckpoint",
        "LoggingCallback", "get_scheduler",
    ]
    for name in expected:
        assert hasattr(training, name), f"Missing export: {name}"
