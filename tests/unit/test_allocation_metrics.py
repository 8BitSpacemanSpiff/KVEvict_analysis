"""Unit tests for allocation metrics (amendment G1A §17, §20). CPU-only."""
import numpy as np
import pytest

from poscluster.metrics.allocation_metrics import (
    retained_utility, regret, normalized_regret, recovery,
    gini, coefficient_of_variation, max_median_ratio, density_dispersion,
    quota_mismatch_l1,
)


def test_retained_utility_and_regret():
    assert retained_utility(8.0, 10.0) == pytest.approx(0.8)
    assert regret(10.0, 8.0) == pytest.approx(2.0)
    assert normalized_regret(0.8) == pytest.approx(0.2)


def test_recovery_basic_and_edges():
    # A0 -> 0, oracle-optimal -> 1
    assert recovery(4.0, 4.0, 10.0) == pytest.approx(0.0)
    assert recovery(10.0, 4.0, 10.0) == pytest.approx(1.0)
    assert recovery(7.0, 4.0, 10.0) == pytest.approx(0.5)
    # denominator zero or negative -> NA (None)
    assert recovery(5.0, 6.0, 6.0) is None          # denom == 0
    assert recovery(5.0, 7.0, 6.0) is None          # denom < 0


def test_gini_bounds():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0, abs=1e-12)
    # one group holds everything -> Gini -> (n-1)/n
    g = gini([0, 0, 0, 10.0])
    assert g == pytest.approx(3.0 / 4.0, abs=1e-9)
    assert gini([0, 0, 0]) == 0.0                    # degenerate -> 0


def test_cv_and_max_median():
    assert coefficient_of_variation([5, 5, 5]) == pytest.approx(0.0)
    assert coefficient_of_variation([0, 0, 0]) == 0.0
    x = np.array([1.0, 2.0, 3.0, 100.0])
    assert max_median_ratio(x) == pytest.approx(100.0 / 2.5)
    assert max_median_ratio([0.0, 0.0, 0.0]) is None  # median <= 0 -> NA


def test_density_dispersion_ignores_empty_groups():
    # G=4 but group 3 empty; densities computed over non-empty only
    labels = np.array([0, 0, 1, 2, 2, 2])
    importance = np.array([2.0, 2.0, 9.0, 1.0, 1.0, 1.0])
    d = density_dispersion(labels, importance, G=4)
    assert d["n_nonempty_groups"] == 3
    # densities: g0=4/2=2, g1=9/1=9, g2=3/3=1
    assert sorted(np.round(d["density"], 6).tolist()) == [1.0, 2.0, 9.0]
    assert d["cv"] > 0 and d["gini"] > 0
    assert d["max_median_ratio"] == pytest.approx(9.0 / 2.0)


def test_quota_mismatch_l1():
    a = np.array([2, 2, 0])
    opt = np.array([0, 1, 3])
    # |2-0|+|2-1|+|0-3| = 2+1+3 = 6; budget 4 -> 1.5
    assert quota_mismatch_l1(a, opt, 4) == pytest.approx(6.0 / 4.0)
    assert quota_mismatch_l1(a, a, 4) == 0.0
    assert quota_mismatch_l1(a, opt, 0) == 0.0
