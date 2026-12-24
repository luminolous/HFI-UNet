"""Decision rule of scripts/stage0_curves.py."""

import pytest

from scripts.stage0_curves import flat_from, round_up_to_ten, running_mean


def test_flat_from_is_the_last_improvement_of_the_best_value():
    assert flat_from([0.1, 0.5, 0.3, 0.6, 0.6, 0.2]) == 4


@pytest.mark.parametrize("epoch, expected", [(1, 10), (90, 90), (91, 100), (97, 100)])
def test_round_up_to_ten(epoch, expected):
    assert round_up_to_ten(epoch) == expected


def test_running_mean():
    assert running_mean([1.0, 2.0, 3.0, 4.0], window=2).tolist() == [1.5, 2.5, 3.5]
