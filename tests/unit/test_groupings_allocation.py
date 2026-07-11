"""Unit tests for allocation, occupancy-matched random sampler, groupings, utility."""
import numpy as np
import pytest

from poscluster.groupings.allocation import allocate
from poscluster.groupings.random_matched import random_matched
from poscluster.groupings.position_bins import position_bins
from poscluster.groupings.no_grouping import no_grouping
from poscluster.metrics.utility import grouping_utility


# ---- allocation ----
def test_allocation_conserves_budget_and_respects_occupancy():
    for occ in ([10, 20, 30], [1, 1, 1, 97], [0, 5, 0, 5], [100], [3, 3, 3, 3, 3]):
        occ = np.array(occ)
        total = occ.sum()
        for frac in (0.125, 0.25, 0.5, 0.9):
            budget = int(round(total * frac))
            alloc = allocate(occ, budget)
            assert alloc.sum() == budget
            assert np.all(alloc <= occ)
            assert np.all(alloc >= 0)


def test_allocation_budget_ge_total_returns_occupancy():
    occ = np.array([3, 5, 2])
    assert np.array_equal(allocate(occ, 10), occ)
    assert np.array_equal(allocate(occ, 100), occ)


def test_allocation_empty_groups_get_zero():
    occ = np.array([0, 10, 0, 10])
    alloc = allocate(occ, 8)
    assert alloc[0] == 0 and alloc[2] == 0
    assert alloc.sum() == 8


def test_allocation_proportional_awkward():
    # near-cap group must not exceed occupancy; overflow redistributed
    occ = np.array([1, 1, 98])
    alloc = allocate(occ, 50)
    assert alloc.sum() == 50 and np.all(alloc <= occ)


def test_allocation_deterministic():
    occ = np.array([7, 11, 13, 2])
    a = allocate(occ, 15)
    b = allocate(occ, 15)
    assert np.array_equal(a, b)


# ---- occupancy-matched random sampler ----
def test_random_matched_exact_counts():
    occ = np.array([5, 0, 12, 3, 20])
    labels, occ_out = random_matched(occ, seed=7)
    assert len(labels) == occ.sum()
    assert np.array_equal(np.bincount(labels, minlength=len(occ)), occ)
    assert np.array_equal(occ_out, occ)


def test_random_matched_reproducible_and_varies():
    occ = np.array([10, 10, 10])
    a, _ = random_matched(occ, seed=1)
    b, _ = random_matched(occ, seed=1)
    c, _ = random_matched(occ, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# ---- groupings ----
def test_position_bins_equal_width_counts_to_C():
    labels, occ = position_bins(100, 10)
    assert occ.sum() == 100 and len(occ) == 10
    assert np.all(np.abs(occ - 10) <= 1)  # equal-width -> near-uniform


def test_no_grouping_single_group():
    labels, occ = no_grouping(50)
    assert len(occ) == 1 and occ[0] == 50 and set(labels.tolist()) == {0}


# ---- utility ----
def test_utility_no_grouping_is_top_k_ceiling():
    rng = np.random.default_rng(0)
    imp = rng.random(100)
    labels, _ = no_grouping(100)
    U, retained = grouping_utility(labels, imp, budget=25)
    # no-grouping ceiling == sum of top-25 importances overall
    assert len(retained) == 25
    assert np.isclose(U, np.sort(imp)[::-1][:25].sum())


def test_utility_grouped_le_ceiling():
    rng = np.random.default_rng(1)
    imp = rng.random(200)
    budget = 50
    U_ceiling, _ = grouping_utility(no_grouping(200)[0], imp, budget)
    labels, _ = position_bins(200, 8)
    U_group, ret = grouping_utility(labels, imp, budget)
    assert len(ret) == budget
    assert U_group <= U_ceiling + 1e-9  # grouping constraint can only cost utility
