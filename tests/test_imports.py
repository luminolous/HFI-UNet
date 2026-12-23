"""Category A smoke tests: verify every public module imports without errors.

Each test function covers one logical module group. Failures here indicate
missing dependencies, circular imports, or syntax errors.
"""

import importlib


def _assert_all(module_path: str) -> None:
    """Import a module and verify that every symbol in __all__ is accessible."""
    mod = importlib.import_module(module_path)
    if hasattr(mod, "__all__"):
        for name in mod.__all__:
            assert hasattr(mod, name), (
                f"{module_path}.__all__ declares '{name}' but it is not present."
            )


# ---- src.utils ----

def test_import_utils_config_loader() -> None:
    """src.utils.config_loader imports and exports correctly."""
    _assert_all("src.utils.config_loader")


def test_import_utils_seed() -> None:
    """src.utils.seed imports and exports correctly."""
    _assert_all("src.utils.seed")


def test_import_utils_logger() -> None:
    """src.utils.logger imports and exports correctly."""
    _assert_all("src.utils.logger")


def test_import_utils_io() -> None:
    """src.utils.io imports and exports correctly."""
    _assert_all("src.utils.io")


def test_import_utils_package() -> None:
    """src.utils package __init__ exports all declared symbols."""
    _assert_all("src.utils")


# ---- src.data ----

def test_import_data_preprocessing() -> None:
    """src.data.preprocessing imports and exports correctly."""
    _assert_all("src.data.preprocessing")


def test_import_data_sdf_generation() -> None:
    """src.data.sdf_generation imports and exports correctly."""
    _assert_all("src.data.sdf_generation")


def test_import_data_augmentation() -> None:
    """src.data.augmentation imports and exports correctly."""
    _assert_all("src.data.augmentation")


def test_import_data_dataset() -> None:
    """src.data.dataset imports and exports correctly."""
    _assert_all("src.data.dataset")


def test_import_data_package() -> None:
    """src.data package __init__ exports all declared symbols."""
    _assert_all("src.data")


# ---- src.features ----

def test_import_features_hessian() -> None:
    """src.features.hessian imports and exports correctly."""
    _assert_all("src.features.hessian")


def test_import_features_eigenvalues() -> None:
    """src.features.eigenvalues imports and exports correctly."""
    _assert_all("src.features.eigenvalues")


def test_import_features_morse_points() -> None:
    """src.features.morse_points imports and exports correctly."""
    _assert_all("src.features.morse_points")


def test_import_features_sdf_approximation() -> None:
    """src.features.sdf_approximation imports and exports correctly."""
    _assert_all("src.features.sdf_approximation")


def test_import_features_channel_builder() -> None:
    """src.features.channel_builder imports and exports correctly."""
    _assert_all("src.features.channel_builder")


def test_import_features_package() -> None:
    """src.features package __init__ exports all declared symbols."""
    _assert_all("src.features")


# ---- src.models ----

def test_import_models_blocks() -> None:
    """src.models.blocks imports and exports correctly."""
    _assert_all("src.models.blocks")


def test_import_models_unet_base() -> None:
    """src.models.unet_base imports and exports correctly."""
    _assert_all("src.models.unet_base")


def test_import_models_unet_multihead() -> None:
    """src.models.unet_multihead imports and exports correctly."""
    _assert_all("src.models.unet_multihead")


def test_import_models_package() -> None:
    """src.models package __init__ exports all declared symbols."""
    _assert_all("src.models")


# ---- src.losses ----

def test_import_losses_dice_loss() -> None:
    """src.losses.dice_loss imports and exports correctly."""
    _assert_all("src.losses.dice_loss")


def test_import_losses_sdf_loss() -> None:
    """src.losses.sdf_loss imports and exports correctly."""
    _assert_all("src.losses.sdf_loss")


def test_import_losses_boundary_loss() -> None:
    """src.losses.boundary_loss imports and exports correctly."""
    _assert_all("src.losses.boundary_loss")


def test_import_losses_combined_loss() -> None:
    """src.losses.combined_loss imports and exports correctly."""
    _assert_all("src.losses.combined_loss")


def test_import_losses_package() -> None:
    """src.losses package __init__ exports all declared symbols."""
    _assert_all("src.losses")


# ---- src.training ----

def test_import_training_trainer() -> None:
    """src.training.trainer imports and exports correctly."""
    _assert_all("src.training.trainer")


def test_import_training_callbacks() -> None:
    """src.training.callbacks imports and exports correctly."""
    _assert_all("src.training.callbacks")


def test_import_training_lr_scheduler() -> None:
    """src.training.lr_scheduler imports and exports correctly."""
    _assert_all("src.training.lr_scheduler")


def test_import_training_package() -> None:
    """src.training package __init__ exports all declared symbols."""
    _assert_all("src.training")


# ---- src.inference ----

def test_import_inference_predictor() -> None:
    """src.inference.predictor imports and exports correctly."""
    _assert_all("src.inference.predictor")


def test_import_inference_watershed() -> None:
    """src.inference.watershed_postprocess imports and exports correctly."""
    _assert_all("src.inference.watershed_postprocess")


def test_import_inference_package() -> None:
    """src.inference package __init__ exports all declared symbols."""
    _assert_all("src.inference")


# ---- src.evaluation ----

def test_import_evaluation_aji() -> None:
    """src.evaluation.aji imports and exports correctly."""
    _assert_all("src.evaluation.aji")


def test_import_evaluation_pq() -> None:
    """src.evaluation.panoptic_quality imports and exports correctly."""
    _assert_all("src.evaluation.panoptic_quality")


def test_import_evaluation_dice_jaccard() -> None:
    """src.evaluation.dice_jaccard imports and exports correctly."""
    _assert_all("src.evaluation.dice_jaccard")


def test_import_evaluation_boundary_f1() -> None:
    """src.evaluation.boundary_f1 imports and exports correctly."""
    _assert_all("src.evaluation.boundary_f1")


def test_import_evaluation_package() -> None:
    """src.evaluation package __init__ exports all declared symbols."""
    _assert_all("src.evaluation")


# ---- src.visualization ----

def test_import_visualization_channel_viz() -> None:
    """src.visualization.channel_viz imports and exports correctly."""
    _assert_all("src.visualization.channel_viz")


def test_import_visualization_prediction_viz() -> None:
    """src.visualization.prediction_viz imports and exports correctly."""
    _assert_all("src.visualization.prediction_viz")


def test_import_visualization_results_plots() -> None:
    """src.visualization.results_plots imports and exports correctly."""
    _assert_all("src.visualization.results_plots")


def test_import_visualization_package() -> None:
    """src.visualization package __init__ exports all declared symbols."""
    _assert_all("src.visualization")


# ---- functional smoke checks ----

def test_load_default_config() -> None:
    """Default config loads and contains all expected top-level sections."""
    from src.utils.config_loader import get_config

    config = get_config()
    for section in [
        "data", "preprocessing", "features", "augmentation",
        "model", "loss", "training", "inference", "evaluation",
    ]:
        assert section in config, f"Missing config section: {section}"


def test_merge_configs_deep() -> None:
    """merge_configs performs recursive deep merge correctly."""
    from src.utils.config_loader import merge_configs

    base = {"a": {"x": 1, "y": 2}, "b": 3}
    over = {"a": {"x": 99}, "c": 4}
    out = merge_configs(base, over)
    assert out["a"]["x"] == 99
    assert out["a"]["y"] == 2
    assert out["b"] == 3
    assert out["c"] == 4


def test_set_seed_no_error() -> None:
    """set_seed runs without raising exceptions."""
    from src.utils.seed import set_seed
    set_seed(0)
    set_seed(42)
    set_seed(2025)


def test_save_load_numpy_roundtrip(tmp_path) -> None:
    """save_numpy/load_numpy round-trip preserves values exactly."""
    import numpy as np
    from src.utils.io import load_numpy, save_numpy

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = str(tmp_path / "arr.npy")
    save_numpy(arr, p)
    np.testing.assert_array_equal(arr, load_numpy(p))
