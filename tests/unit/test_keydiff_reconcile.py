"""Phase D.1 KeyDiff reconciliation tests (handoff D.1 §4, §7). CPU-only."""
import numpy as np
import pytest

from poscluster.analysis.keydiff_reconcile import (
    pairwise_keydiff, normalized_anchor_keydiff, raw_anchor_keydiff,
    block_local_keydiff, euclidean_residual, key_norm, rank_equivalence, partial_spearman,
)


def _brute_pairwise(K):
    U = K / np.linalg.norm(K, axis=1, keepdims=True)
    C = U @ U.T
    return -C.sum(axis=1)


def test_pairwise_matches_bruteforce():
    K = np.random.default_rng(0).standard_normal((80, 16))
    assert np.allclose(pairwise_keydiff(K), _brute_pairwise(K), atol=1e-9)


def test_pairwise_rank_equivalent_to_normalized_anchor():
    """Core D.1 §4 identity: s_pair = (N‖μ_u‖)·s_norm ⇒ identical ranking."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        K = rng.standard_normal((rng.integers(30, 200), rng.integers(4, 64)))
        assert rank_equivalence(pairwise_keydiff(K), normalized_anchor_keydiff(K)) == pytest.approx(1.0, abs=1e-9)


def test_normalized_anchor_matches_kvpress_score():
    from poscluster.groupings.allocators import keydiff_scores  # exact upstream KeyDiffPress
    K = np.random.default_rng(2).standard_normal((50, 32))
    # same formula; keydiff_scores runs in float32 (torch), this in float64 → ~1e-6 agreement
    assert np.allclose(normalized_anchor_keydiff(K), keydiff_scores(K), atol=1e-5)


def test_raw_and_normalized_anchor_generally_differ():
    # with heteroscedastic norms the raw-mean and normalized-mean anchors diverge
    rng = np.random.default_rng(3)
    K = rng.standard_normal((300, 16))
    K[:100] *= 20.0                       # a subset with large norm skews the raw mean
    r = rank_equivalence(normalized_anchor_keydiff(K), raw_anchor_keydiff(K))
    assert r < 0.999                      # not identical


def test_radial_metrics_are_not_keydiff():
    rng = np.random.default_rng(4)
    K = rng.standard_normal((200, 16)) + 5.0
    # Euclidean residual / norm are magnitude metrics, generally not rank-equal to angular KD
    assert rank_equivalence(euclidean_residual(K), normalized_anchor_keydiff(K)) < 0.999
    assert euclidean_residual(K).shape == (200,)
    assert np.all(key_norm(K) > 0)


def test_block_local_keydiff_per_block():
    K = np.random.default_rng(5).standard_normal((300, 16))
    b = block_local_keydiff(K, block=128)
    assert b.shape == (300,)
    # first block score equals normalized-anchor computed on that block alone
    assert np.allclose(b[:128], normalized_anchor_keydiff(K[:128]), atol=1e-9)


def test_partial_spearman_perfect_and_controlled():
    rng = np.random.default_rng(6)
    z = rng.standard_normal(500)
    x = z + 0.01 * rng.standard_normal(500)
    # y depends only on z (through x's shared part); given z, y ⟂ x
    y = z + 0.01 * rng.standard_normal(500)
    assert partial_spearman(y, x, []) > 0.9              # marginal corr high
    assert abs(partial_spearman(y, x, [z])) < 0.3       # controlling z removes it
    # perfect dependence
    w = np.arange(200.0)
    assert partial_spearman(w, w, []) == pytest.approx(1.0, abs=1e-9)
