"""Within-bin selector + global baseline tests (handoff §13, §21). CPU-only."""
import numpy as np
import pytest

from poscluster.simbin_style.selectors import (
    evict_within_bins, retained_mask, global_retained_mask,
)


def test_oldest_within_bin_evicts_smallest_positions():
    # bin 0 = tokens {0,1,2,3}, bin 1 = {4,5,6,7}; positions = index
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    positions = np.arange(8)
    e = np.array([2, 1])                       # evict 2 oldest from bin0, 1 from bin1
    ret = retained_mask(labels, e, "oldest", positions, keydiff=None, oracle=None, seed=0)
    assert not ret[0] and not ret[1]           # oldest two of bin0 evicted
    assert ret[2] and ret[3]
    assert not ret[4]                          # oldest of bin1 evicted
    assert ret[5] and ret[6] and ret[7]
    assert ret.sum() == 8 - e.sum()


def test_evict_within_bins_conserves_budget_and_capacity():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(20, 200))
        G = int(rng.integers(2, 15))
        labels = rng.integers(0, G, n)
        labels[:G] = np.arange(G)
        occ = np.bincount(labels, minlength=G)
        e = np.minimum(rng.integers(0, 5, G), occ)
        ret = evict_within_bins(labels, e, rng.random(n))
        assert (~ret).sum() == int(e.sum())     # exactly e evicted
        # per-bin: evicted count == e[g]
        for g in range(G):
            assert (~ret[labels == g]).sum() == e[g]


def test_keydiff_within_bin_evicts_lowest_score():
    labels = np.zeros(6, dtype=np.int64)
    keydiff = np.array([0.5, -0.9, 0.2, -0.1, 0.8, -0.5])  # lowest two: idx 1 (-0.9), 5 (-0.5)
    ret = retained_mask(labels, np.array([2]), "keydiff", np.arange(6), keydiff, None, 0)
    assert not ret[1] and not ret[5]
    assert ret[0] and ret[2] and ret[3] and ret[4]


def test_global_oracle_is_ceiling_topB():
    rng = np.random.default_rng(1)
    n, E = 100, 70
    oracle = rng.random(n)
    ret = global_retained_mask(n, E, "oracle", np.arange(n), None, oracle, 0)
    assert ret.sum() == n - E
    # retained = top (n-E) by oracle importance
    topB = set(np.argsort(oracle)[::-1][:n - E].tolist())
    assert set(np.nonzero(ret)[0].tolist()) == topB


def test_global_oldest_retains_most_recent():
    n, E = 50, 30
    ret = global_retained_mask(n, E, "oldest", np.arange(n), None, None, 0)
    assert ret.sum() == n - E
    assert set(np.nonzero(ret)[0].tolist()) == set(range(E, n))  # last n-E positions kept


def test_deterministic_tie_handling_random_selector():
    labels = np.zeros(10, dtype=np.int64)
    a = retained_mask(labels, np.array([4]), "random", np.arange(10), None, None, seed=7)
    b = retained_mask(labels, np.array([4]), "random", np.arange(10), None, None, seed=7)
    assert np.array_equal(a, b)
