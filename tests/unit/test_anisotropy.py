"""Anisotropy metric tests (handoff §21). CPU-only, synthetic."""
import numpy as np
import pytest

from poscluster.analysis.anisotropy import (
    mean_resultant_length, mean_pairwise_cosine, effective_rank, concentration,
    global_metrics, token_metrics, axis_alignment,
)
from poscluster.analysis.keyspaces import mean_and_axis


def test_mrl_isotropic_low_conical_high():
    rng = np.random.default_rng(0)
    d = 32
    iso = rng.standard_normal((4000, d))
    assert mean_resultant_length(iso) < 0.1                 # random directions cancel
    axis = rng.standard_normal(d)
    cone = axis + 0.15 * rng.standard_normal((4000, d))     # tight cone around axis
    assert mean_resultant_length(cone) > 0.9


def test_mean_pairwise_cosine_matches_bruteforce_small():
    rng = np.random.default_rng(1)
    K = rng.standard_normal((60, 8))
    # exhaustive path (n small) should equal explicit brute force
    U = K / np.linalg.norm(K, axis=1, keepdims=True)
    i, j = np.triu_indices(60, k=1)
    brute = (U[i] * U[j]).sum(1).mean()
    assert mean_pairwise_cosine(K, n_pairs=10**9) == pytest.approx(brute, abs=1e-12)


def test_mean_pairwise_cosine_isotropic_near_zero():
    rng = np.random.default_rng(2)
    K = rng.standard_normal((3000, 40))
    assert abs(mean_pairwise_cosine(K, n_pairs=50000, seed=3)) < 0.05


def test_effective_rank_bounds():
    assert effective_rank(np.ones(10)) == pytest.approx(10.0)     # uniform spectrum
    assert effective_rank(np.array([1.0, 0, 0, 0])) == pytest.approx(1.0)  # rank-1
    assert effective_rank(np.array([0.0, 0, 0])) == 0.0


def test_concentration_centered_vs_uncentered():
    rng = np.random.default_rng(4)
    d = 20
    # data on a cone: big shared mean (dominates uncentred) + small isotropic spread
    axis = np.zeros(d); axis[0] = 10.0
    K = axis + 0.1 * rng.standard_normal((2000, d))
    unc = concentration(K, centered=False)
    cen = concentration(K, centered=True)
    # uncentred is dominated by the mean direction; centring removes it
    assert unc["top1_fraction"] > 0.99
    assert cen["top1_fraction"] < unc["top1_fraction"]
    assert cen["effective_rank"] > unc["effective_rank"]


def test_global_and_token_metrics_order_invariant():
    rng = np.random.default_rng(5)
    K = rng.standard_normal((500, 16)) + np.array([3.0] + [0] * 15)
    mu, axis = mean_and_axis(K)
    g1 = global_metrics(K, axis, n_pairs=10**9)
    perm = rng.permutation(500)
    mu2, axis2 = mean_and_axis(K[perm])
    g2 = global_metrics(K[perm], axis2, n_pairs=10**9)
    for k in g1:
        assert g1[k] == pytest.approx(g2[k], abs=1e-9), k
    # token metric permutes with the tokens
    tm = token_metrics(K, mu, axis)
    tm_p = token_metrics(K[perm], mu, axis)
    assert np.allclose(tm["distance_to_mean"][perm], tm_p["distance_to_mean"])


def test_axis_alignment_range():
    rng = np.random.default_rng(6)
    K = rng.standard_normal((200, 12))
    _, axis = mean_and_axis(K)
    a = axis_alignment(K, axis)
    assert np.all(a <= 1.0 + 1e-9) and np.all(a >= -1.0 - 1e-9)
