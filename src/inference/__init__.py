"""Inference module: prediction and watershed post-processing."""

from src.inference.predictor import Predictor, predict_batch, predict_single
from src.inference.watershed_postprocess import (
    apply_watershed,
    clean_small_instances,
    fill_holes_per_instance,
    find_instance_seeds,
    postprocess_to_instances,
    predict_and_postprocess,
    threshold_sdf,
)

__all__ = [
    # predictor
    "predict_single",
    "predict_batch",
    "Predictor",
    # watershed post-processing (low-level)
    "threshold_sdf",
    "find_instance_seeds",
    "apply_watershed",
    "clean_small_instances",
    "fill_holes_per_instance",
    # high-level
    "postprocess_to_instances",
    "predict_and_postprocess",
]
