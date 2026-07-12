"""A3 oracle-optimal allocation must recover the no-grouping ceiling for EVERY
grouping (amendment G1A H1 / §15 invariant), including tie cases. CPU-only."""
import numpy as np
import pytest

from poscluster.groupings.allocators import (
    alloc_oracle_optimal, utility_from_allocation,
)
from poscluster.groupings.no_grouping import no_grouping
from poscluster.groupings.position_bins import position_bins
from poscluster.groupings.random_matched import random_matched
from poscluster.metrics.utility import grouping_utility


def _global_topb(importance, budget):
    imp = np.sort(np.asarray(importance, dtype=np.float64))[::-1]
    return float(imp[:budget].sum())


def _random_grouping(rng, n, G):
    G = min(G, n)  # cannot have more non-empty groups than tokens
    labels = rng.integers(0, G, n)
    labels[:G] = np.arange(G)
    rng.shuffle(labels)
    return labels.astype(np.int64)


def test_A3_equals_no_grouping_ceiling_random_groupings():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(10, 200))
        G = int(rng.integers(1, min(n, 40)) + 1)
        importance = rng.random(n)
        budget = int(rng.integers(1, n))
        ceiling = grouping_utility(no_grouping(n)[0], importance, budget)[0]
        assert ceiling == pytest.approx(_global_topb(importance, budget), abs=1e-12)
        for labels in [_random_grouping(rng, n, G),
                       position_bins(n, G)[0],
                       random_matched(np.bincount(_random_grouping(rng, n, G), minlength=G), 5)[0]]:
            gmax = int(labels.max()) + 1
            alloc = alloc_oracle_optimal(labels, importance, budget)
            assert alloc.sum() == budget
            assert np.all(alloc <= np.bincount(labels, minlength=gmax))
            U, _ = utility_from_allocation(labels, importance, alloc)
            assert U == pytest.approx(ceiling, abs=1e-9), (n, G, budget)


def test_A3_invariant_with_heavy_ties():
    # many equal importances -> ties straddle the budget boundary and group borders
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(10, 120))
        G = int(rng.integers(2, 12))
        # importance drawn from a tiny set to force ties
        importance = rng.integers(0, 3, n).astype(np.float64)
        labels = _random_grouping(rng, n, G)
        budget = int(rng.integers(1, n))
        ceiling = _global_topb(importance, budget)
        alloc = alloc_oracle_optimal(labels, importance, budget)
        U, _ = utility_from_allocation(labels, importance, alloc)
        assert U == pytest.approx(ceiling, abs=1e-9)


def test_A3_full_budget_returns_full_occupancy():
    labels = np.array([0, 1, 1, 2, 2, 2])
    importance = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    alloc = alloc_oracle_optimal(labels, importance, 6)
    assert np.array_equal(alloc, np.bincount(labels))
