"""Bin occupancy statistics tests (handoff §11.5, §21). CPU-only."""
import numpy as np
import pytest

from poscluster.simbin_style.bin_statistics import occupancy_stats


def test_balanced_bins():
    labels = np.repeat(np.arange(4), 25)          # 4 bins × 25, possible = 8
    s = occupancy_stats(labels, possible_bins=8)
    assert s["nonempty_bins"] == 4
    assert s["empty_fraction"] == pytest.approx(0.5)
    assert s["cv_occupancy"] == pytest.approx(0.0)
    assert s["mean_occupancy"] == 25
    assert s["singleton_bins"] == 0
    assert s["normalized_entropy"] == pytest.approx(1.0)   # uniform → max entropy


def test_imbalanced_bins_and_singletons():
    labels = np.array([0] * 97 + [1, 2, 3])       # one huge bin + 3 singletons
    s = occupancy_stats(labels, possible_bins=4)
    assert s["nonempty_bins"] == 4
    assert s["singleton_bins"] == 3
    assert s["max_occupancy"] == 97 and s["min_occupancy"] == 1
    assert s["cv_occupancy"] > 1.0
    assert s["normalized_entropy"] < 0.5          # concentrated → low entropy


def test_possible_vs_nonempty():
    labels = np.array([0, 0, 5, 5, 5])            # codes 0 and 5 used; possible 8
    s = occupancy_stats(labels, possible_bins=8)
    assert s["nonempty_bins"] == 2
    assert s["empty_fraction"] == pytest.approx(1 - 2 / 8)
