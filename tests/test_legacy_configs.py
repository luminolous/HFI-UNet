"""Checks on the archived first-round scenario configs in configs/legacy/."""

from pathlib import Path

import pytest

from src.utils.config_loader import load_scenario_config

_LEGACY_DIR = Path(__file__).resolve().parents[1] / "configs" / "legacy"
_LEGACY_FILES = [
    "experiment_1_architecture.yaml",
    "experiment_2_loss_ablation.yaml",
    "experiment_3_channel_ablation.yaml",
]


def _load(name: str) -> dict:
    """Load one legacy scenario, expanded against default.yaml."""
    return load_scenario_config(str(_LEGACY_DIR / name))


@pytest.mark.parametrize("name", _LEGACY_FILES)
def test_legacy_config_loads_and_is_marked(name: str) -> None:
    """Every legacy scenario still loads and carries the warning header."""
    assert _load(name)["experiments"]
    first_line = (_LEGACY_DIR / name).read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("# LEGACY")


def test_channel_ablation_variants_use_their_named_channels() -> None:
    """Variant ch1_..._n uses exactly the first n channels."""
    for exp in _load("experiment_3_channel_ablation.yaml")["experiments"]:
        n_channels = len(exp["name"].split("_"))
        assert exp["config"]["model"]["channels"] == list(range(n_channels)), exp["name"]


def test_boundary_only_is_disabled() -> None:
    """The variant scored through an untrained head is no longer listed."""
    names = [e["name"] for e in _load("experiment_2_loss_ablation.yaml")["experiments"]]
    assert "boundary_only" not in names
