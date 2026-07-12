"""Webster / Hamilton / equal eviction-allocation tests (handoff §12, §21). CPU-only."""
import numpy as np
import pytest

from poscluster.simbin_style.webster import webster_evictions, hamilton_evictions, equal_evictions


def _brute_webster(occ, E):
    """Sequential highest-averages reference: priority = n_g/(e_g+0.5)."""
    occ = np.asarray(occ, dtype=np.int64)
    e = np.zeros_like(occ)
    for _ in range(int(E)):
        prio = np.where(e < occ, occ / (e + 0.5), -np.inf)
        e[int(np.argmax(prio))] += 1        # argmax -> lowest index on ties
    return e


def test_webster_hand_examples():
    assert list(webster_evictions([3, 3], 2)) == [1, 1]
    assert list(webster_evictions([4, 2], 3)) == [2, 1]
    # tie at the very first assignment goes to lower bin id
    assert list(webster_evictions([5, 5], 1)) == [1, 0]


def test_webster_matches_sequential_reference():
    rng = np.random.default_rng(0)
    for _ in range(200):
        G = int(rng.integers(2, 12))
        occ = rng.integers(1, 30, G)
        E = int(rng.integers(0, occ.sum() + 1))
        assert np.array_equal(webster_evictions(occ, E), _brute_webster(occ, E)), (occ, E)


def test_webster_conservation_and_capacity():
    rng = np.random.default_rng(1)
    for _ in range(100):
        occ = rng.integers(1, 50, int(rng.integers(2, 20)))
        E = int(rng.integers(0, occ.sum() + 1))
        e = webster_evictions(occ, E)
        assert e.sum() == E
        assert np.all(e <= occ) and np.all(e >= 0)


def test_webster_edge_budgets():
    occ = np.array([3, 5, 2])
    assert list(webster_evictions(occ, 0)) == [0, 0, 0]
    assert np.array_equal(webster_evictions(occ, 10), occ)      # E >= N -> evict all
    assert np.array_equal(webster_evictions(occ, 99), occ)


def test_webster_deterministic():
    occ = np.array([7, 4, 9, 2])
    assert np.array_equal(webster_evictions(occ, 8), webster_evictions(occ, 8))


def test_hamilton_and_equal_conservation():
    rng = np.random.default_rng(2)
    for _ in range(100):
        occ = rng.integers(1, 40, int(rng.integers(2, 15)))
        E = int(rng.integers(0, occ.sum() + 1))
        h = hamilton_evictions(occ, E)
        q = equal_evictions(occ, E)
        assert h.sum() == E and np.all(h <= occ)
        assert q.sum() == E and np.all(q <= occ)


def test_equal_spreads_evenly_when_capacity_allows():
    # equal evictions over equal-capacity bins
    e = equal_evictions([10, 10, 10, 10], 6)
    assert e.sum() == 6 and sorted(e) == [1, 1, 2, 2]
