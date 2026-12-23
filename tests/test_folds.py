"""Tests for the committed CryoNuSeg fold file."""

import json
from collections import Counter
from pathlib import Path

import pytest

from src.data.folds import build_cross_organ_folds, load_fold_images, organ_of
from src.utils.config_loader import get_config

_ROOT = Path(__file__).resolve().parents[1]
_DATASET = get_config()["data"]["datasets"]["cryonuseg"]
_PATH = _ROOT / _DATASET["folds_file"]
_FOLDS = json.loads(_PATH.read_text(encoding="utf-8"))["folds"]

# Test organs per fold, copied from EXPERIMENT_PROTOCOL.md.
_PROTOCOL_TEST = [
    {"Skin", "Testes"},
    {"AdrenalGland", "Larynx"},
    {"LymphNodes", "Mediastinum"},
    {"Pancreas", "Pleura"},
    {"Thymus", "ThyroidGland"},
]


def test_folds_match_protocol() -> None:
    """Test and validation organs are the ones in the protocol table."""
    assert [f["fold"] for f in _FOLDS] == list(range(5))
    for i, fold in enumerate(_FOLDS):
        assert set(fold["organs"]["test"]) == _PROTOCOL_TEST[i]
        assert set(fold["organs"]["val"]) == _PROTOCOL_TEST[(i + 1) % 5]


@pytest.mark.parametrize("fold", _FOLDS, ids=lambda f: f"fold{f['fold']}")
def test_fold_is_disjoint_and_complete(fold: dict) -> None:
    """Splits share no image or organ, cover 30 images, and hold 3 images per organ."""
    images = fold["images"]
    assert {k: len(v) for k, v in images.items()} == {"train": 18, "val": 6, "test": 6}
    assert len({im for split in images.values() for im in split}) == 30
    organs = {split: {organ_of(im) for im in ims} for split, ims in images.items()}
    assert organs == {split: set(names) for split, names in fold["organs"].items()}
    assert len(organs["train"] | organs["val"] | organs["test"]) == 10
    counts = Counter(organ_of(im) for split in images.values() for im in split)
    assert set(counts.values()) == {3}


def test_every_organ_and_image_is_tested_once() -> None:
    """Over the five folds, each organ and each image is in one test split."""
    organs = Counter(o for f in _FOLDS for o in f["organs"]["test"])
    images = Counter(im for f in _FOLDS for im in f["images"]["test"])
    assert len(organs) == 10 and set(organs.values()) == {1}
    assert len(images) == 30 and set(images.values()) == {1}


def test_fold_file_is_reproducible_from_config() -> None:
    """The committed file equals what the config generates."""
    images = [im for split in _FOLDS[0]["images"].values() for im in split]
    assert build_cross_organ_folds(images, _DATASET["fold_test_organs"]) == _FOLDS


def test_build_folds_rejects_missing_organ() -> None:
    """An organ that is present but not listed raises an error."""
    with pytest.raises(ValueError, match="listed once"):
        build_cross_organ_folds(["Human_Skin_01", "Human_Liver_01"], [["Skin"]])


def test_load_fold_images() -> None:
    """The loader returns the requested split and rejects unknown folds."""
    assert load_fold_images(_PATH, 0, "test") == _FOLDS[0]["images"]["test"]
    with pytest.raises(KeyError, match="Fold 9"):
        load_fold_images(_PATH, 9, "test")
