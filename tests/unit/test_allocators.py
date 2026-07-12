"""Unit tests for allocation rules A0-A4 (amendment G1A §20), CPU-only."""
import numpy as np
import pytest

from poscluster.groupings.allocation import allocate
from poscluster.groupings.allocators import (
    alloc_equal, alloc_occupancy, alloc_oracle_mass, alloc_oracle_optimal,
    alloc_keydiff, weighted_allocate, utility_from_allocation, group_mass,
)
from poscluster.metrics.utility import grouping_utility


def _rand_labels(rng, n, G):
    """Random labeling with all G groups non-empty."""
    labels = rng.integers(0, G, n)
    labels[:G] = np.arange(G)  # ensure every group present
    rng.shuffle(labels)
    return labels


def test_budget_conservation_and_capacity_all_allocators():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(20, 200))
        G = int(rng.integers(2, 12))
        labels = _rand_labels(rng, n, G)
        occ = np.bincount(labels, minlength=G)
        importance = rng.random(n)
        keys = rng.standard_normal((n, 16))
        budget = int(rng.integers(1, n))
        allocs = {
            "A0": alloc_occupancy(occ, budget),
            "A1": alloc_equal(occ, budget),
            "A2": alloc_oracle_mass(labels, importance, budget),
            "A3": alloc_oracle_optimal(labels, importance, budget),
            "A4": alloc_keydiff(labels, keys, budget),
        }
        for name, a in allocs.items():
            assert a.sum() == budget, (name, a.sum(), budget)
            assert np.all(a >= 0), name
            assert np.all(a <= occ), (name, "exceeds occupancy")


def test_budget_ge_total_returns_full_occupancy():
    occ = np.array([3, 5, 2])
    assert np.array_equal(alloc_occupancy(occ, 10), occ)
    assert np.array_equal(alloc_equal(occ, 99), occ)
    assert np.array_equal(weighted_allocate([1.0, 9.0, 0.0], occ, 10), occ)


def test_deterministic_tie_handling():
    # equal weights, equal occupancy -> deterministic, reproducible
    occ = np.array([4, 4, 4, 4])
    a1 = alloc_equal(occ, 6)
    a2 = alloc_equal(occ, 6)
    assert np.array_equal(a1, a2)
    assert a1.sum() == 6
    # remainder of 2 goes to lowest indices under the tie-break
    assert list(a1) == [2, 2, 1, 1]


def test_equal_allocator_on_uneven_occupancies_caps_small_groups():
    # group 0 can hold only 1; equal share would be 4 each -> group 0 capped, overflow spread
    occ = np.array([1, 100, 100])
    a = alloc_equal(occ, 12)
    assert a.sum() == 12
    assert np.all(a <= occ)
    assert a[0] == 1  # small group capacity-capped
    # the 11 remaining split as evenly as possible over the two big groups
    assert sorted(a[1:]) == [5, 6]


def test_capacity_overflow_redistribution():
    # weight fully on a tiny group -> must overflow to others, conserving budget
    occ = np.array([2, 10, 10])
    a = weighted_allocate([100.0, 1.0, 1.0], occ, 8)
    assert a.sum() == 8
    assert a[0] == 2  # capped at capacity
    assert np.all(a <= occ)


def test_oracle_mass_zero_mass_group_gets_none_unless_forced():
    # group 0 has zero oracle mass; with slack elsewhere it receives 0 slots
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    importance = np.array([0.0, 0.0, 0.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5])
    a = alloc_oracle_mass(labels, importance, 4)
    assert a.sum() == 4
    assert a[0] == 0  # zero-mass group excluded when others have capacity


def test_oracle_mass_zero_mass_group_forced_when_budget_needs_it():
    # budget exceeds combined capacity of the positive-mass groups -> zero-mass forced
    labels = np.array([0, 0, 0, 0, 1, 2])
    importance = np.array([0.0, 0.0, 0.0, 0.0, 9.0, 8.0])
    occ = np.bincount(labels)
    a = alloc_oracle_mass(labels, importance, 5)  # groups 1,2 hold only 2 -> 3 forced to group0
    assert a.sum() == 5
    assert np.all(a <= occ)
    assert a[0] == 3


def test_A0_reproduces_frozen_grouping_utility():
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(20, 150))
        G = int(rng.integers(2, 10))
        labels = _rand_labels(rng, n, G)
        occ = np.bincount(labels, minlength=G)
        importance = rng.random(n)
        budget = int(rng.integers(1, n))
        U_ref, _ = grouping_utility(labels, importance, budget)
        U_a0, _ = utility_from_allocation(labels, importance, alloc_occupancy(occ, budget))
        assert U_a0 == pytest.approx(U_ref, abs=1e-12)


def test_group_mass_matches_bincount():
    labels = np.array([0, 1, 1, 2, 2, 2])
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    m = group_mass(labels, vals, 3)
    assert np.allclose(m, [1.0, 5.0, 15.0])


def test_no_group_exceeds_its_occupancy_property():
    rng = np.random.default_rng(3)
    for _ in range(30):
        G = int(rng.integers(2, 20))
        occ = rng.integers(1, 30, G)
        budget = int(rng.integers(1, occ.sum()))
        w = rng.random(G)
        a = weighted_allocate(w, occ, budget)
        assert a.sum() == budget
        assert np.all(a <= occ)
        assert np.all(a >= 0)
