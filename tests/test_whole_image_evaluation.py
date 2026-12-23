"""Whole-image inference, post-processing fixes and per-image results."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import src.training.trainer as trainer_module
from src.evaluation import compute_aji_single, compute_pq_single, evaluator
from src.evaluation.evaluator import (
    CSV_COLUMNS,
    evaluate_loader,
    pool_metrics,
    read_per_image_csv,
    write_per_image_csv,
)
from src.inference.predictor import forward_whole_image, size_multiple
from src.inference.watershed_postprocess import fill_holes_per_instance, semantic_to_instances
from src.losses.combined_loss import CombinedLoss
from src.utils.config_loader import get_config

INSTANCE_DIR = Path("data/processed_v2/cryonuseg/instances")


class EchoModel(nn.Module):
    """Returns the first channel as the semantic mask and records input sizes."""

    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, x):
        self.sizes.append(tuple(x.shape[-2:]))
        first = x[:, :1]
        return {"semantic": first, "sdf": torch.zeros_like(first),
                "boundary": torch.zeros_like(first)}


def two_nuclei(size: int = 40) -> np.ndarray:
    gt = np.zeros((size, size), dtype=np.int32)
    gt[5:15, 5:15] = 1
    gt[22:34, 20:32] = 2
    return gt


def make_batch(gt: np.ndarray, name: str = "Human_Skin_01") -> dict:
    mask = torch.from_numpy((gt > 0).astype(np.float32))[None, None]
    return {
        "image": mask.repeat(1, 3, 1, 1), "semantic_mask": mask,
        "sdf": torch.zeros_like(mask), "boundary": torch.zeros_like(mask),
        "instance_mask": torch.from_numpy(gt)[None], "image_name": [name],
    }


# ---- inference ----

@pytest.mark.parametrize("size, padded", [((32, 48), (32, 48)), ((40, 50), (48, 64))])
def test_forward_pads_to_multiple_and_crops_back(size, padded):
    model = EchoModel()
    x = torch.rand(1, 3, *size)
    out = forward_whole_image(model, x, multiple=16)
    assert model.sizes == [padded]
    assert torch.equal(out["semantic"], x[:, :1])


def test_padding_is_reflection():
    seen = {}

    def model(x):
        seen["x"] = x
        return {"semantic": x}

    x = torch.rand(1, 1, 30, 32)
    forward_whole_image(model, x, multiple=16)
    assert torch.equal(seen["x"][..., 30:, :], x[..., [28, 27], :])


def test_size_multiple_follows_network_depth():
    assert size_multiple(get_config()) == 16
    assert size_multiple({"model": {"num_levels": 2}}) == 4


# ---- post-processing ----

def test_nucleus_at_image_border_is_kept():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[0:5, 10:20] = 1
    mask[20:30, 20:30] = 1
    result = semantic_to_instances(mask, get_config())
    assert len(np.unique(result[result > 0])) == 2


def test_semantic_path_fills_holes():
    """A central hole must not split the nucleus into several instances."""
    yy, xx = np.mgrid[:40, :40]
    disc = (yy - 20) ** 2 + (xx - 20) ** 2 <= 8**2
    mask = disc.astype(np.uint8)
    mask[19:22, 19:22] = 0
    result = semantic_to_instances(mask, get_config())
    assert len(np.unique(result[disc])) == 1
    assert np.array_equal(result > 0, disc)


def test_fill_holes_keeps_enclosed_instance():
    instances = np.zeros((20, 20), dtype=np.int32)
    instances[2:18, 2:18] = 1
    instances[6:14, 6:14] = 0
    instances[8:12, 8:12] = 2
    filled = fill_holes_per_instance(instances)
    assert (filled[8:12, 8:12] == 2).all()
    assert (filled[2:18, 2:18] > 0).all()


# ---- evaluation ----

def test_evaluate_loader_gives_one_row_per_image():
    gt = two_nuclei()
    loader = [make_batch(gt, "Human_Skin_01"), make_batch(gt, "Human_Larynx_02")]
    rows = evaluate_loader(EchoModel(), loader, get_config(), torch.device("cpu"))
    assert [(r["image"], r["organ"]) for r in rows] == [
        ("Human_Skin_01", "Skin"), ("Human_Larynx_02", "Larynx"),
    ]
    assert all(r["aji"] == r["pq"] == r["dice"] == 1.0 for r in rows)


def test_failed_evaluation_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("broken post-processing")

    monkeypatch.setattr(evaluator, "predictions_to_instances", broken)
    monkeypatch.setattr(trainer_module, "predictions_to_instances", broken)
    loader = [make_batch(two_nuclei())]
    cpu = torch.device("cpu")
    with pytest.raises(RuntimeError, match="broken"):
        evaluate_loader(EchoModel(), loader, get_config(), cpu)
    with pytest.raises(RuntimeError, match="broken"):
        trainer_module.validate(EchoModel(), loader, CombinedLoss(), cpu, get_config())


def test_validation_computes_aji_and_dice_only():
    result = trainer_module.validate(
        EchoModel(), [make_batch(two_nuclei())], CombinedLoss(),
        torch.device("cpu"), get_config(),
    )
    assert {k for k in result if k.startswith("val_")} == {"val_aji", "val_dice"}
    assert result["val_aji"] == result["val_dice"] == 1.0


def metric_row(aji: float, pairs: int, merged: int) -> dict:
    row = {k: 0.0 for k in ("pq", "sq", "rq", "dice", "boundary_f1")}
    return {**row, "aji": aji, "touching_pairs": pairs, "touching_merged": merged,
            "touching_merge_rate": merged / max(1, pairs)}


def test_touching_rate_is_pooled_not_averaged():
    pooled = pool_metrics([metric_row(0.2, 1, 1), metric_row(0.6, 9, 0)])
    assert pooled["aji"] == pytest.approx(0.4)
    assert pooled["touching_merge_rate"] == pytest.approx(0.1)  # the mean would be 0.5


def test_pooling_edge_cases():
    assert np.isnan(pool_metrics([metric_row(0.5, 0, 0)])["touching_merge_rate"])
    with pytest.raises(ValueError, match="No images"):
        pool_metrics([])


def test_per_image_csv_round_trip(tmp_path):
    row = {"variant": "rgb", "fold": 0, "seed": 42, "split": "test",
           "image": "Human_Skin_01", "organ": "Skin", **metric_row(0.5, 4, 1)}
    path = str(tmp_path / "per_image_metrics.csv")
    write_per_image_csv([row], path)
    (loaded,) = read_per_image_csv(path)
    assert tuple(loaded) == CSV_COLUMNS
    assert loaded == {k: str(row[k]) for k in CSV_COLUMNS}
    with pytest.raises(ValueError, match="organ"):
        write_per_image_csv([{k: v for k, v in row.items() if k != "organ"}], path)
    with pytest.raises(FileNotFoundError):
        read_per_image_csv(str(tmp_path / "missing.csv"))


@pytest.mark.skipif(not INSTANCE_DIR.is_dir(), reason="processed_v2 not built")
def test_ground_truth_against_itself_is_perfect():
    paths = sorted(INSTANCE_DIR.glob("*.npy"))
    assert len(paths) == 30
    for path in paths:
        gt = np.load(path)
        assert compute_aji_single(gt, gt) == 1.0, path.stem
        assert compute_pq_single(gt, gt)["pq"] == 1.0, path.stem
