"""Category B smoke tests for the visualization module.

All tests use the Agg backend so no display is required. Figures are saved
to a temporary directory and verified by file existence and object type.
"""

import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest


# ---- channel_viz.py tests ----

def test_visualize_six_channels_returns_figure():
    """visualize_six_channels returns a matplotlib Figure."""
    from src.visualization.channel_viz import visualize_six_channels

    channels = np.random.rand(64, 64, 6).astype(np.float32)
    fig = visualize_six_channels(channels)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_visualize_six_channels_saves_file():
    """visualize_six_channels saves figure to file when save_path is given."""
    from src.visualization.channel_viz import visualize_six_channels

    channels = np.random.rand(64, 64, 6).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "channels.png")
        fig = visualize_six_channels(channels, save_path=path)
        assert os.path.isfile(path), "Expected figure file to be saved"
        assert os.path.getsize(path) > 0
        plt.close(fig)


def test_visualize_six_channels_custom_titles():
    """visualize_six_channels accepts custom subplot titles."""
    from src.visualization.channel_viz import visualize_six_channels

    channels = np.random.rand(32, 32, 6).astype(np.float32)
    titles = ["A", "B", "C", "D", "E", "F"]
    fig = visualize_six_channels(channels, titles=titles)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_visualize_six_channels_invalid_shape():
    """visualize_six_channels raises ValueError for wrong channel count."""
    from src.visualization.channel_viz import visualize_six_channels

    with pytest.raises(ValueError):
        visualize_six_channels(np.random.rand(64, 64, 3))


# ---- prediction_viz.py tests ----

def test_visualize_prediction_runs():
    """visualize_prediction returns a Figure without error."""
    from src.visualization.prediction_viz import visualize_prediction

    image = np.random.rand(64, 64).astype(np.float32)
    prediction = {
        "semantic": np.random.rand(64, 64).astype(np.float32),
        "sdf": np.random.rand(64, 64).astype(np.float32) * 2 - 1,
        "boundary": np.random.rand(64, 64).astype(np.float32),
    }
    fig = visualize_prediction(image, prediction)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_visualize_prediction_with_gt():
    """visualize_prediction runs with ground_truth overlay."""
    from src.visualization.prediction_viz import visualize_prediction

    image = np.random.rand(64, 64).astype(np.float32)
    prediction = {
        "semantic": np.random.rand(64, 64).astype(np.float32),
        "sdf": np.random.rand(64, 64).astype(np.float32) * 2 - 1,
        "boundary": np.random.rand(64, 64).astype(np.float32),
    }
    ground_truth = {
        "semantic_mask": (np.random.rand(64, 64) > 0.5).astype(np.float32),
    }
    fig = visualize_prediction(image, prediction, ground_truth=ground_truth)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_visualize_prediction_saves_file():
    """visualize_prediction saves figure when save_path is provided."""
    from src.visualization.prediction_viz import visualize_prediction

    image = np.random.rand(64, 64).astype(np.float32)
    prediction = {
        "semantic": np.random.rand(64, 64).astype(np.float32),
        "sdf": np.random.rand(64, 64).astype(np.float32) * 2 - 1,
        "boundary": np.random.rand(64, 64).astype(np.float32),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "pred.png")
        fig = visualize_prediction(image, prediction, save_path=path)
        assert os.path.isfile(path)
        plt.close(fig)


def test_visualize_instance_map_runs():
    """visualize_instance_map returns a Figure without error."""
    from src.visualization.prediction_viz import visualize_instance_map

    image = np.random.rand(64, 64).astype(np.float32)
    instance_map = np.zeros((64, 64), dtype=np.int32)
    instance_map[10:25, 10:25] = 1
    instance_map[35:50, 35:50] = 2
    fig = visualize_instance_map(image, instance_map)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_visualize_instance_map_saves_file():
    """visualize_instance_map saves figure when save_path is provided."""
    from src.visualization.prediction_viz import visualize_instance_map

    image = np.random.rand(64, 64).astype(np.float32)
    instance_map = np.zeros((64, 64), dtype=np.int32)
    instance_map[10:25, 10:25] = 1
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "instances.png")
        fig = visualize_instance_map(image, instance_map, save_path=path)
        assert os.path.isfile(path)
        plt.close(fig)


# ---- results_plots.py tests ----

def test_plot_learning_curves_runs():
    """plot_learning_curves returns a Figure without error."""
    from src.visualization.results_plots import plot_learning_curves

    history = {
        "train_total": [1.0, 0.8, 0.6, 0.5],
        "val_total": [1.1, 0.9, 0.7, 0.6],
        "train_dice": [0.5, 0.6, 0.7, 0.75],
        "val_dice": [0.4, 0.55, 0.65, 0.7],
    }
    fig = plot_learning_curves(history, metrics=["total", "dice"])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_learning_curves_saves_file():
    """plot_learning_curves saves figure to file."""
    from src.visualization.results_plots import plot_learning_curves

    history = {"train_total": [1.0, 0.8, 0.6], "val_total": [1.1, 0.9, 0.7]}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "curves.png")
        fig = plot_learning_curves(history, save_path=path)
        assert os.path.isfile(path)
        plt.close(fig)


def test_plot_metric_comparison_runs():
    """plot_metric_comparison returns a Figure without error."""
    from src.visualization.results_plots import plot_metric_comparison

    results = {"Frangi": 0.45, "U-Net": 0.62, "Proposed": 0.71}
    fig = plot_metric_comparison(results, metric="aji")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_metric_comparison_saves_file():
    """plot_metric_comparison saves figure to file."""
    from src.visualization.results_plots import plot_metric_comparison

    results = {"A": 0.5, "B": 0.7}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "compare.png")
        fig = plot_metric_comparison(results, metric="aji", save_path=path)
        assert os.path.isfile(path)
        plt.close(fig)


def test_plot_data_efficiency_runs():
    """plot_data_efficiency returns a Figure without error."""
    from src.visualization.results_plots import plot_data_efficiency

    results = {
        "U-Net": {0.25: 0.50, 0.50: 0.60, 0.75: 0.65, 1.0: 0.68},
        "Proposed": {0.25: 0.58, 0.50: 0.66, 0.75: 0.70, 1.0: 0.73},
    }
    fig = plot_data_efficiency(results, metric="aji")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_ablation_heatmap_runs():
    """plot_ablation_heatmap returns a Figure without error."""
    from src.visualization.results_plots import plot_ablation_heatmap

    results = {
        "Dice Only": {"aji": 0.58, "pq": 0.54},
        "SDF Only": {"aji": 0.55, "pq": 0.50},
        "Combined": {"aji": 0.72, "pq": 0.68},
    }
    fig = plot_ablation_heatmap(results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_ablation_heatmap_saves_file():
    """plot_ablation_heatmap saves figure to file."""
    from src.visualization.results_plots import plot_ablation_heatmap

    results = {"Config A": {"aji": 0.6, "pq": 0.55}}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "heatmap.png")
        fig = plot_ablation_heatmap(results, save_path=path)
        assert os.path.isfile(path)
        plt.close(fig)


def test_visualization_package_imports():
    """Visualization package exports all expected symbols."""
    import src.visualization as viz

    expected = [
        "visualize_six_channels",
        "visualize_prediction",
        "visualize_instance_map",
        "plot_learning_curves",
        "plot_metric_comparison",
        "plot_data_efficiency",
        "plot_ablation_heatmap",
    ]
    for name in expected:
        assert hasattr(viz, name), f"Missing export: {name}"
