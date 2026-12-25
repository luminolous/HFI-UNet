"""MoNuSeg annotations, preprocessing, split, patches and Stage 3a."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import scripts.eval_checkpoints as stage3a
from scripts.audit_monuseg import pick_examples
from src.data import preprocess
from src.data.folds import build_random_split, load_fold_images, organ_label
from src.data.monuseg import list_monuseg_images, read_annotation
from src.data.preprocessing import patch_origins
from src.evaluation import compute_aji_single, compute_pq_single
from src.training.scenario_runner import Run, list_runs, resolve_config
from src.training.train_pipeline import build_dataloader, build_model
from src.utils.config_loader import get_config, load_scenario_config, merge_configs

ROOT = Path(__file__).resolve().parents[1]
DATASET = get_config()["data"]["datasets"]["monuseg"]
FOLDS_PATH = ROOT / DATASET["folds_file"]
ARRAY_DIR = ROOT / "data" / "processed_v2" / "monuseg"


def square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def write_xml(path: Path, polygons) -> Path:
    regions = "".join(
        "<Region><Vertices>"
        + "".join(f'<Vertex X="{x}" Y="{y}"/>' for x, y in polygon)
        + "</Vertices></Region>"
        for polygon in polygons
    )
    path.write_text(f"<Annotations><Annotation><Regions>{regions}</Regions></Annotation></Annotations>")
    return path


# ---- annotations ----

def test_polygon_covers_the_pixels_between_its_corners(tmp_path):
    """x is the column, y the row, and corner (2, 1) is the corner of a pixel."""
    labels, _ = read_annotation(write_xml(tmp_path / "a.xml", [square(2, 1, 6, 4)]), (10, 12))
    expected = np.zeros((10, 12), dtype=np.int32)
    expected[1:4, 2:6] = 1
    np.testing.assert_array_equal(labels, expected)


def test_later_polygon_overwrites_and_labels_are_never_added(tmp_path):
    path = write_xml(tmp_path / "a.xml", [square(0, 0, 6, 6), square(3, 3, 9, 9)])
    labels, counts = read_annotation(path, (10, 10))
    assert set(np.unique(labels)) == {0, 1, 2}
    assert (labels[3:6, 3:6] == 2).all()
    assert (counts["n_instances"], counts["overlap_pixels"]) == (2, 9)


def test_every_polygon_is_accounted_for(tmp_path):
    path = write_xml(tmp_path / "a.xml", [
        square(1, 1, 3, 3),          # fully covered by the last one
        [(5, 5), (6, 6)],            # two vertices
        square(20, 20, 25, 25),      # outside the image
        square(-3, -3, 5, 5),        # cut by the border
    ])
    labels, counts = read_annotation(path, (10, 10))
    assert counts == {"n_polygons": 4, "n_degenerate": 1, "n_empty": 1, "n_overwritten": 1,
                      "n_instances": 1, "overlap_pixels": 4}
    assert (labels[:5, :5] == 4).all() and (labels > 0).sum() == 25


# ---- lists and preprocessing ----

def make_raw(root: Path) -> dict:
    """Write 3 training images (one excluded) and 1 test image; return a config."""
    rng = np.random.default_rng(0)
    for folder in ("img", "xml", "test", "cryo"):
        (root / folder).mkdir(parents=True)
    names = {"img": ["TCGA-A", "TCGA-B", "TCGA-X"], "test": ["TCGA-T"], "cryo": ["ref"]}
    for folder, images in names.items():
        for image in images:
            rgb = rng.integers(0, 256, (40, 44, 3), dtype=np.uint8)
            cv2.imwrite(str(root / folder / f"{image}.tif"), rgb)
            if folder != "cryo":
                target = root / ("xml" if folder == "img" else "test")
                write_xml(target / f"{image}.xml", [square(2, 2, 12, 12), square(20, 5, 30, 15)])
    return {
        "data": {"datasets": {
            "cryonuseg": {"image_dir": str(root / "cryo"), "stain_reference": "ref"},
            "monuseg": {
                "train_image_dir": str(root / "img"), "train_annotation_dir": str(root / "xml"),
                "test_image_dir": str(root / "test"), "test_annotation_dir": str(root / "test"),
                "excluded_images": ["TCGA-X"], "n_train_images": 2, "n_test_images": 1,
            },
        }},
        "preprocessing": {"stain_norm_method": "histogram", "sdf_max_distance": 20},
    }


def test_image_list_excludes_and_checks(tmp_path):
    cfg = make_raw(tmp_path)["data"]["datasets"]["monuseg"]
    files = list_monuseg_images(cfg)
    assert {k: list(v) for k, v in files.items()} == {"train": ["TCGA-A", "TCGA-B"], "test": ["TCGA-T"]}
    with pytest.raises(ValueError, match="Expected 3 train"):
        list_monuseg_images({**cfg, "n_train_images": 3})
    with pytest.raises(ValueError, match="Excluded"):
        list_monuseg_images({**cfg, "excluded_images": ["TCGA-Z"]})
    (tmp_path / "xml" / "TCGA-A.xml").unlink()
    with pytest.raises(FileNotFoundError, match="TCGA-A"):
        list_monuseg_images(cfg)


def test_preprocess_monuseg(tmp_path):
    config, out = make_raw(tmp_path / "raw"), tmp_path / "out"
    preprocess.preprocess_monuseg(config, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert [(e["image"], e["split"], e["n_instances"]) for e in manifest["images"]] == [
        ("TCGA-A", "train", 2), ("TCGA-B", "train", 2), ("TCGA-T", "test", 2),
    ]
    assert np.load(out / "rgb" / "TCGA-T.npy").shape == (40, 44, 3)
    assert np.load(out / "instances" / "TCGA-T.npy")[2:12, 2:12].min() == 1
    with pytest.raises(FileExistsError):
        preprocess.preprocess_monuseg(config, out)


# ---- split ----

def test_committed_split_is_the_one_from_the_config():
    images = {s: load_fold_images(FOLDS_PATH, 0, s) for s in ("train", "val", "test")}
    assert {k: len(v) for k, v in images.items()} == {"train": 24, "val": 6, "test": 14}
    names = [n for v in images.values() for n in v]
    assert len(set(names)) == 44 and not set(names) & set(DATASET["excluded_images"])
    pool = images["val"] + images["train"]
    rebuilt = build_random_split(pool, images["test"], DATASET["n_val_images"], DATASET["split_seed"])
    assert rebuilt == json.loads(FOLDS_PATH.read_text())["folds"]


def test_organ_label():
    assert organ_label("Human_Skin_01") == "Skin"
    assert organ_label("TCGA-2Z-A9J9-01A-01-TS1") == "not_recorded"


# ---- patches ----

def test_cover_edges_uses_every_pixel():
    assert len(patch_origins(1000, 1000, 256, 256)) == 9
    origins = patch_origins(1000, 1000, 256, 256, cover_edges=True)
    assert len(origins) == 16
    used = np.zeros((1000, 1000), dtype=bool)
    for y, x in origins:
        used[y : y + 256, x : x + 256] = True
        assert y + 256 <= 1000 and x + 256 <= 1000
    assert used.all()


def test_cover_edges_adds_nothing_when_the_stride_fits():
    assert patch_origins(512, 512, 256, 128, cover_edges=True) == patch_origins(512, 512, 256, 128)


# ---- configs ----

def test_stage3_uses_the_settings_of_stage2():
    def configs(stage):
        path = ROOT / "configs" / "revision" / f"{stage}.yaml"
        return {r.variant: resolve_config(r)["config"] for r in list_runs(load_scenario_config(str(path)))}

    runs = list_runs(load_scenario_config(str(ROOT / "configs/revision/stage3_monuseg.yaml")))
    assert len(runs) == 9 and {r.eval_split for r in runs} == {"test"}
    stage2, stage3 = configs("stage2_full"), configs("stage3_monuseg")
    assert list(stage3) == ["rgb", "rgb_hess", "rgb_noise"]
    for variant, config in stage3.items():
        for section in set(config) - {"data"}:
            assert config[section] == stage2[variant][section], (variant, section)
        assert config["data"]["patch_stride"] == 256 and config["data"]["patch_cover_edges"]


def test_resolved_config_holds_only_the_dataset_in_use():
    config = get_config()
    assert set(config["data"]["datasets"]) == {"cryonuseg", "monuseg"}
    resolved = resolve_config(Run("rgb", 0, 1, "val", config))
    assert set(resolved["config"]["data"]["datasets"]) == {"cryonuseg"}


# ---- Stage 3a ----

def test_evaluate_checkpoint_and_resume(tmp_path):
    config = merge_configs(get_config(), {
        "data": {"synthetic_mode": True, "synthetic_size": 32, "synthetic_count": 2},
        "model": {"type": "base", "input": "rgb", "base_filters": 2, "num_levels": 2},
        "training": {"batch_size": 1, "eval_num_workers": 0},
    })
    config = stage3a.transfer_config(config, "monuseg", DATASET)
    assert (config["data"]["dataset"], config["data"]["fold"]) == ("monuseg", 0)
    checkpoint = tmp_path / "best.pth"
    torch.save(build_model(config).state_dict(), checkpoint)
    run, folder = Run("rgb", 3, 42, "test", config), str(tmp_path / "out")
    args = (run, str(checkpoint), config, folder, torch.device("cpu"))
    rows = stage3a.evaluate_checkpoint(*args)
    assert [(r["variant"], r["fold"], r["seed"], r["split"]) for r in rows] == [
        ("rgb", "3", "42", "test")] * 2
    assert stage3a.evaluate_checkpoint(*args) == rows  # synthetic images are random

    torch.save(build_model(config).state_dict(), checkpoint)
    with pytest.raises(RuntimeError, match="another checkpoint"):
        stage3a.evaluate_checkpoint(*args)


def test_pick_examples():
    entries = [{"image": str(n), "n_instances": n} for n in (5, 1, 9, 3, 7)]
    assert [e["n_instances"] for e in pick_examples(entries)] == [1, 5, 9]


# ---- real data ----

@pytest.mark.skipif(not (ARRAY_DIR / "manifest.json").is_file(), reason="MoNuSeg not preprocessed")
def test_real_ground_truth_against_itself_is_perfect():
    paths = sorted((ARRAY_DIR / "instances").glob("*.npy"))
    assert len(paths) == 44
    for path in paths:
        gt = np.load(path)
        assert compute_aji_single(gt, gt) == 1.0, path.stem
        assert compute_pq_single(gt, gt)["pq"] == 1.0, path.stem


@pytest.mark.skipif(not (ARRAY_DIR / "manifest.json").is_file(), reason="MoNuSeg not preprocessed")
def test_real_loaders():
    path = ROOT / "configs/revision/stage3_monuseg.yaml"
    config = load_scenario_config(str(path), variants=["rgb_hess"])["experiments"][0]["config"]
    config["training"].update(num_workers=0, eval_num_workers=0)
    sizes = {s: len(build_dataloader(config, s).dataset) for s in ("train", "val", "test")}
    assert sizes == {"train": 24 * 16, "val": 6, "test": 14}
    sample = build_dataloader(config, "test").dataset[0]
    assert sample["image"].shape == (9, 1000, 1000)
