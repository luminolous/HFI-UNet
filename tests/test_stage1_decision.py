"""Decision rules of scripts/stage1_decision.py."""

import pytest

from scripts.stage1_decision import choose_sigma, compare, organ_means

ORGANS = "ABCDEF"


def constant(value: float) -> dict:
    return {organ: value for organ in ORGANS}


def row(variant="rgb", split="val", seed="1", aji="0.5") -> dict:
    return {"variant": variant, "split": split, "fold": "0", "seed": seed,
            "image": "x", "organ": "A", "aji": aji}


def test_choose_sigma_takes_the_higher_mean():
    assert choose_sigma({"rgb_hess_s1": constant(0.5), "rgb_hess_s3": constant(0.6)}) == "rgb_hess_s3"
    assert choose_sigma({"rgb_hess_s1": constant(0.6), "rgb_hess_s3": constant(0.5)}) == "rgb_hess_s1"


@pytest.mark.parametrize("changes, won, ok", [
    ({}, 6, True),
    ({"A": 0.49}, 5, True),
    ({"A": 0.49, "B": 0.49}, 4, False),
])
def test_framing_needs_five_organs(changes, won, ok):
    means = {"h": {**constant(0.55), **changes}, "rgb": constant(0.5)}
    assert compare(means, "h", "rgb")[1:] == (won, ok)


def test_framing_needs_the_minimum_gain():
    means = {"h": constant(0.505), "rgb": constant(0.5)}
    gain, won, ok = compare(means, "h", "rgb")
    assert (gain, won, ok) == (pytest.approx(0.005), 6, False)


def test_organ_means_average_over_seeds():
    means = organ_means([row(seed="1", aji="0.4"), row(seed="2", aji="0.6")])
    assert means == {"rgb": {"A": pytest.approx(0.5)}}


def test_organ_means_reject_test_split_and_missing_runs():
    with pytest.raises(ValueError, match="validation split"):
        organ_means([row(split="test")])
    with pytest.raises(ValueError, match="same images"):
        organ_means([row(), row(seed="2"), row(variant="rgb_noise")])
