"""Tests for scripts/audit_labels.py."""

import numpy as np

from scripts.audit_labels import classify_differing_regions


def test_classify_differing_regions() -> None:
    """An overlap holding the sum of its two neighbours is told apart from other values."""
    modified = np.zeros((20, 30), dtype=np.int32)
    modified[2:10, 2:8], modified[2:10, 8:14] = 5, 7
    modified[12:18, 20:28] = 9
    summed = modified.copy()
    summed[2:10, 7:9] = 12
    summed[14:16, 22:24] = 100
    counts = classify_differing_regions(summed, modified)
    assert counts == {"differing_regions": 2, "sum_of_two": 1, "sum_of_three": 0, "other": 1}
