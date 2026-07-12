"""Phase D.1 KeyDiff reconciliation tests (handoff D.1 §4, §7 + review). CPU-only."""
import numpy as np
import torch
import pytest

from poscluster.analysis.keydiff_reconcile import (
    pairwise_objective_score, normalized_anchor_exact_objective,
    raw_anchor_paper_evaluated_variant, isolated_block_anchor_keydiff,
    euclidean_residual, key_norm, rank_equivalence, partial_spearman, predictor_diagnostics,
)
from poscluster.analysis.importance_geometry import position_matched_diff

kvpress = pytest.importorskip("kvpress")
from kvpress.presses.keydiff_press import KeyDiffPress  # noqa: E402


def _brute_pairwise(K):
    U = K / np.linalg.norm(K, axis=1, keepdims=True)
    return -(U @ U.T).sum(axis=1)


def _upstream_score(K):
    """Genuine upstream KeyDiffPress score for one head [n, d] -> [n]."""
    keys = torch.tensor(np.asarray(K), dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,n,d]
    s = KeyDiffPress().score(module=None, hidden_states=None, keys=keys,
                             values=None, attentions=None, kwargs={})
    return s[0, 0].numpy()


def test_pairwise_matches_bruteforce():
    K = np.random.default_rng(0).standard_normal((80, 16))
    assert np.allclose(pairwise_objective_score(K), _brute_pairwise(K), atol=1e-9)


def test_pairwise_rank_equivalent_to_normalized_anchor():
    """Core D.1 §4 identity: pairwise objective = (N‖μ_u‖)·normalized-anchor ⇒ same ranking."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        K = rng.standard_normal((rng.integers(30, 200), rng.integers(4, 64)))
        assert rank_equivalence(pairwise_objective_score(K),
                                normalized_anchor_exact_objective(K)) == pytest.approx(1.0, abs=1e-9)


def test_normalized_anchor_matches_UPSTREAM_scores_and_topk():
    """NON-circular: compare against the pinned upstream kvpress KeyDiffPress directly,
    both the scores AND the top-k retained index sets (handoff D.1 §2 review)."""
    rng = np.random.default_rng(2)
    for _ in range(10):
        K = rng.standard_normal((int(rng.integers(60, 160)), 32))
        up = _upstream_score(K)
        mine = normalized_anchor_exact_objective(K)
        assert np.allclose(mine, up, atol=1e-5, rtol=1e-4)         # scores agree
        for frac in (0.125, 0.25):
            k = max(1, int(round(frac * len(K))))
            up_keep = set(np.argsort(up)[::-1][:k].tolist())        # KeyDiff keeps highest score
            my_keep = set(np.argsort(mine)[::-1][:k].tolist())
            assert up_keep == my_keep                               # retained indices agree
    # pairwise objective (rank-equivalent) also reproduces the upstream top-k
    K = rng.standard_normal((100, 32))
    up = _upstream_score(K)
    k = 25
    assert (set(np.argsort(up)[::-1][:k].tolist())
            == set(np.argsort(pairwise_objective_score(K))[::-1][:k].tolist()))


def test_raw_and_normalized_anchor_generally_differ():
    rng = np.random.default_rng(3)
    K = rng.standard_normal((300, 16))
    K[:100] *= 20.0                       # heteroscedastic norms skew the raw mean
    assert rank_equivalence(normalized_anchor_exact_objective(K),
                            raw_anchor_paper_evaluated_variant(K)) < 0.999


def test_radial_metrics_are_not_keydiff():
    rng = np.random.default_rng(4)
    K = rng.standard_normal((200, 16)) + 5.0
    assert rank_equivalence(euclidean_residual(K), normalized_anchor_exact_objective(K)) < 0.999
    assert euclidean_residual(K).shape == (200,)
    assert np.all(key_norm(K) > 0)


def test_isolated_block_anchor_per_slice():
    K = np.random.default_rng(5).standard_normal((300, 16))
    b = isolated_block_anchor_keydiff(K, block=128)
    assert b.shape == (300,)
    # each 128-slice uses its OWN anchor, independent of other slices
    assert np.allclose(b[:128], normalized_anchor_exact_objective(K[:128]), atol=1e-9)
    assert np.allclose(b[128:256], normalized_anchor_exact_objective(K[128:256]), atol=1e-9)


def test_partial_spearman_perfect_and_controlled():
    rng = np.random.default_rng(6)
    z = rng.standard_normal(500)
    x = z + 0.01 * rng.standard_normal(500)
    y = z + 0.01 * rng.standard_normal(500)
    assert partial_spearman(y, x, []) > 0.9
    assert abs(partial_spearman(y, x, [z])) < 0.3
    w = np.arange(200.0)
    assert partial_spearman(w, w, []) == pytest.approx(1.0, abs=1e-9)


def test_position_matched_diff_uses_original_positions_under_mask():
    """metric constant within each ORIGINAL position bin ⇒ within-bin contrast is 0
    even after masking, IFF bins use original index/length (not compressed)."""
    N, nb = 1000, 10
    metric = (nb * np.arange(N) // N).astype(float)     # constant within each original bin
    rng = np.random.default_rng(7)
    importance = rng.random(N)
    assert position_matched_diff(metric, importance, nb) == pytest.approx(0.0, abs=1e-9)
    mask = rng.random(N) > 0.3                           # drop ~30% of tokens
    # original-position binning keeps metric constant within each bin -> still 0
    assert position_matched_diff(metric, importance, nb, mask=mask) == pytest.approx(0.0, abs=1e-9)


def test_predictor_diagnostics_collinearity():
    rng = np.random.default_rng(8)
    a = rng.standard_normal(1000)
    b = a + 0.001 * rng.standard_normal(1000)            # nearly collinear with a
    c = rng.standard_normal(1000)                        # independent
    d = predictor_diagnostics([a, b, c], ["a", "b", "c"])
    assert d["vif"]["a"] > 20 and d["vif"]["b"] > 20     # a,b inflate each other
    assert d["vif"]["c"] < 2.0                           # c independent
    assert d["condition_number"] > 10                    # ill-conditioned design
    assert d["corr_matrix"]["a"]["b"] > 0.99
    assert abs(d["corr_matrix"]["a"]["c"]) < 0.15
