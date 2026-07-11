"""Unit tests for permutation / scaling / relative-bin interventions (CPU only)."""
import numpy as np
import pytest

from poscluster.interventions.permutation import permute_positions
from poscluster.interventions.scaling import scale_positions, PositionScalingUnsupported
from poscluster.interventions.position_labels import relative_bins
from poscluster.metrics.clustering_metrics import relative_position_bins


def test_permutation_preserves_multiset_and_is_reproducible():
    pos = np.arange(500)
    a = permute_positions(pos, seed=1101)
    b = permute_positions(pos, seed=1101)
    assert a["multiset_preserved"]
    assert a["permutation_sha256"] == b["permutation_sha256"]
    assert np.array_equal(np.sort(a["new_positions"]), pos)
    # a different seed gives a different permutation
    c = permute_positions(pos, seed=2202)
    assert a["permutation_sha256"] != c["permutation_sha256"]


def test_scaling_doubles_positions_within_domain():
    pos = np.arange(1000)
    m = scale_positions(pos, factor=2, max_position_embeddings=131072)
    assert np.array_equal(m["new_positions"], pos * 2)
    assert m["within_domain"]
    assert m["max_scaled_position"] == 1998


def test_scaling_raises_outside_domain():
    pos = np.arange(5000)
    with pytest.raises(PositionScalingUnsupported):
        scale_positions(pos, factor=2, max_position_embeddings=8192)


def test_relative_bins_identity_matches_ordinal_rule():
    T = 320
    pos = np.arange(T)
    assert np.array_equal(relative_bins(pos, R=16), relative_position_bins(T, R=16))


def test_relative_bins_follow_assigned_positions():
    # a monotone reindex preserves ranks -> same bins; a reversal flips them
    pos = np.arange(64)
    rev = pos[::-1]
    b = relative_bins(rev, R=16)
    assert b[0] == 15 and b[-1] == 0
