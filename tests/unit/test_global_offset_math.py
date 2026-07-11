"""Global-offset invariance math on synthetic keys (E0-T6/T7/T8 logic),
independent of any model download."""
import numpy as np

from poscluster.capture.rope import RopeConfig
from poscluster.interventions.global_offset import check_global_offset_invariance


def test_global_offset_invariance_synthetic():
    rng = np.random.default_rng(0)
    seq, hd = 128, 64
    pre = rng.standard_normal((seq, hd)).astype(np.float64)
    positions = np.arange(seq)
    rc = RopeConfig(head_dim=hd, rope_theta=100000.0, rope_scaling=None)

    out = check_global_offset_invariance(pre, positions, rc, delta=257, n_clusters=8, seed=101)

    assert out["cosine_invariant"], out["max_pairwise_cosine_diff"]
    assert out["ari_is_one"], out["ari"]
    assert out["ami_invariant"], out["ami_diff"]


def test_offset_changes_absolute_but_not_relative_geometry():
    """A shared offset must preserve pairwise cosine (single orthogonal rotation)."""
    rng = np.random.default_rng(1)
    seq, hd = 64, 64
    pre = rng.standard_normal((seq, hd)).astype(np.float64)
    positions = np.arange(seq)
    rc = RopeConfig(head_dim=hd, rope_theta=50000.0, rope_scaling=None)
    out = check_global_offset_invariance(pre, positions, rc, delta=1000, n_clusters=16, seed=7)
    assert out["max_pairwise_cosine_diff"] < 1e-4
