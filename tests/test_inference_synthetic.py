"""Category B smoke tests for the inference module using synthetic data."""

import numpy as np
import pytest
import torch


def make_two_well_sdf(size: int = 64, radius: int = 10) -> np.ndarray:
    """Create a synthetic SDF with two deep wells (nucleus centers).

    Inside each well the SDF is strongly negative; between and outside
    it rises toward positive values. Used to test watershed separation.
    """
    sdf = np.ones((size, size), dtype=np.float32)
    y, x = np.ogrid[:size, :size]
    cx1, cy1 = size // 4, size // 2
    cx2, cy2 = 3 * size // 4, size // 2
    dist1 = np.sqrt((x - cx1) ** 2 + (y - cy1) ** 2).astype(np.float32)
    dist2 = np.sqrt((x - cx2) ** 2 + (y - cy2) ** 2).astype(np.float32)
    # SDF: negative inside each blob, positive outside
    sdf = np.minimum(dist1 - radius, dist2 - radius)
    # Normalize to [-1, 1]
    sdf = sdf / (np.abs(sdf).max() + 1e-8)
    return sdf.astype(np.float32)


# ---- predictor.py tests ----

def test_predict_single_output_keys():
    """predict_single returns dict with semantic, sdf, boundary keys."""
    from src.inference.predictor import predict_single
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    image = torch.randn(6, 64, 64)
    result = predict_single(model, image, torch.device("cpu"))

    assert "semantic" in result
    assert "sdf" in result
    assert "boundary" in result


def test_predict_single_output_shapes():
    """predict_single output tensors have shape (1, 1, H, W)."""
    from src.inference.predictor import predict_single
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    image = torch.randn(6, 64, 64)
    result = predict_single(model, image, torch.device("cpu"))

    for key in ["semantic", "sdf", "boundary"]:
        assert result[key].shape == (1, 1, 64, 64), (
            f"{key} shape {result[key].shape} != (1, 1, 64, 64)"
        )


def test_predict_single_accepts_batched_input():
    """predict_single accepts (1, C, H, W) batched input without error."""
    from src.inference.predictor import predict_single
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    image = torch.randn(1, 6, 64, 64)
    result = predict_single(model, image, torch.device("cpu"))
    assert result["sdf"].shape == (1, 1, 64, 64)


def test_predict_single_output_on_cpu():
    """predict_single returns tensors on CPU regardless of input device."""
    from src.inference.predictor import predict_single
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    image = torch.randn(6, 64, 64)
    result = predict_single(model, image, torch.device("cpu"))
    for v in result.values():
        assert v.device.type == "cpu"


def test_predictor_class():
    """Predictor.predict runs without error and returns expected keys."""
    from src.inference.predictor import Predictor
    from src.models.unet_multihead import UNetMultiHead

    model = UNetMultiHead(in_channels=6, base_filters=4, num_levels=2)
    config = {"inference": {"device": "cpu"}}
    predictor = Predictor(model, config)
    image = torch.randn(6, 64, 64)
    result = predictor.predict(image)
    assert "sdf" in result


# ---- watershed_postprocess.py tests ----

def test_threshold_sdf_values():
    """threshold_sdf marks pixels with sdf < 0 as foreground."""
    from src.inference.watershed_postprocess import threshold_sdf

    sdf = np.array([[-0.5, -0.1, 0.0], [0.1, 0.5, -0.3]], dtype=np.float32)
    mask = threshold_sdf(sdf, threshold=0.0)
    assert mask[0, 0] == True
    assert mask[0, 2] == False
    assert mask[1, 1] == False
    assert mask[1, 2] == True


def test_threshold_sdf_invalid_input():
    """threshold_sdf raises ValueError for non-2D input."""
    from src.inference.watershed_postprocess import threshold_sdf

    with pytest.raises(ValueError):
        threshold_sdf(np.zeros((2, 4, 4)))


def test_find_instance_seeds_on_two_well_sdf():
    """find_instance_seeds detects two seeds from a two-well SDF."""
    from src.inference.watershed_postprocess import find_instance_seeds

    sdf = make_two_well_sdf(size=64, radius=10)
    seeds = find_instance_seeds(sdf, min_distance=5, threshold_abs=0.1)
    num_seeds = seeds.sum()
    assert num_seeds >= 2, f"Expected at least 2 seeds, found {num_seeds}"


def test_find_instance_seeds_shape():
    """find_instance_seeds returns boolean array with same shape as input."""
    from src.inference.watershed_postprocess import find_instance_seeds

    sdf = np.zeros((64, 64), dtype=np.float32)
    seeds = find_instance_seeds(sdf)
    assert seeds.shape == (64, 64)
    assert seeds.dtype == bool


def test_watershed_separates_two_instances():
    """apply_watershed produces two distinct instances from two-well SDF."""
    from src.inference.watershed_postprocess import (
        apply_watershed,
        find_instance_seeds,
        threshold_sdf,
    )

    sdf = make_two_well_sdf(size=64, radius=10)
    mask = threshold_sdf(sdf, threshold=0.0)
    seeds = find_instance_seeds(sdf, min_distance=5, threshold_abs=0.1)
    instance_map = apply_watershed(sdf, seeds, mask)

    unique_instances = np.unique(instance_map)
    unique_instances = unique_instances[unique_instances != 0]
    assert len(unique_instances) >= 2, (
        f"Expected at least 2 instances, found {len(unique_instances)}"
    )
    assert instance_map.shape == sdf.shape
    assert instance_map.dtype in (np.int32, np.int64)


def test_clean_small_instances_removes_tiny():
    """clean_small_instances removes instances below min_area."""
    from src.inference.watershed_postprocess import clean_small_instances

    instance_map = np.zeros((32, 32), dtype=np.int32)
    instance_map[5:10, 5:10] = 1    # 25 pixels - should survive min_area=20
    instance_map[20, 20] = 2        # 1 pixel - should be removed

    result = clean_small_instances(instance_map, min_area=20)
    assert 1 in np.unique(result), "Large instance should be kept"
    assert 2 not in np.unique(result), "Tiny instance should be removed"


def test_clean_small_instances_keeps_large():
    """clean_small_instances preserves instances above min_area."""
    from src.inference.watershed_postprocess import clean_small_instances

    instance_map = np.zeros((32, 32), dtype=np.int32)
    instance_map[5:20, 5:20] = 1    # 225 pixels

    result = clean_small_instances(instance_map, min_area=50)
    assert 1 in np.unique(result)


def test_fill_holes_per_instance():
    """fill_holes_per_instance fills holes within instances."""
    from src.inference.watershed_postprocess import fill_holes_per_instance

    instance_map = np.zeros((32, 32), dtype=np.int32)
    instance_map[5:25, 5:25] = 1
    instance_map[12:18, 12:18] = 0  # create a hole

    result = fill_holes_per_instance(instance_map)
    # The hole should now be filled
    assert result[15, 15] == 1, "Expected hole to be filled"


def test_full_postprocess_pipeline():
    """postprocess_to_instances returns integer instance map on synthetic data."""
    from src.inference.watershed_postprocess import postprocess_to_instances

    sdf = make_two_well_sdf(size=64, radius=10)
    predictions = {"sdf": torch.from_numpy(sdf).unsqueeze(0).unsqueeze(0)}
    config = {
        "inference": {
            "sdf_threshold": 0.0,
            "watershed_min_distance": 5,
            "watershed_threshold_abs": 0.1,
            "min_instance_area": 5,
        }
    }

    result = postprocess_to_instances(predictions, config)

    assert isinstance(result, np.ndarray)
    assert result.shape == (64, 64)
    assert result.dtype in (np.int32, np.int64)
    # Should produce at least one instance
    assert (result > 0).sum() > 0


def test_inference_package_imports():
    """Inference package exports all expected symbols."""
    import src.inference as inference

    expected = [
        "predict_single", "predict_batch", "Predictor",
        "threshold_sdf", "find_instance_seeds", "apply_watershed",
        "clean_small_instances", "fill_holes_per_instance",
        "postprocess_to_instances", "predict_and_postprocess",
    ]
    for name in expected:
        assert hasattr(inference, name), f"Missing export: {name}"
