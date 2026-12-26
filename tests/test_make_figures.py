"""Rules of scripts/make_figures.py."""

import pytest

from scripts.make_figures import pick_cases, unit_label


def test_pick_cases_uses_the_metric():
    """Differences by image are -0.3, 0.0, 0.1 and 0.4, averaged over two seeds."""
    differences = {"a": (-0.5, -0.1), "b": (0.0, 0.0), "c": (0.05, 0.15), "d": (0.1, 0.7)}
    rows = []
    for image, by_seed in differences.items():
        for seed, d in zip("12", by_seed):
            rows.append({"variant": "new", "image": image, "seed": seed, "aji": str(0.5 + d)})
            rows.append({"variant": "old", "image": image, "seed": seed, "aji": "0.5"})
    cases = pick_cases(rows, "new", "old")
    assert [(case, image) for case, image, _, _ in cases] == [
        ("worst", "a"), ("typical", "b"), ("best", "d")]
    assert [mean for *_, mean in cases] == pytest.approx([-0.3, 0.0, 0.4])


def test_unit_label():
    assert unit_label("TCGA-2Z-A9J9-01A-01-TS1") == "2Z-A9J9"
    assert unit_label("Skin") == "Skin"
