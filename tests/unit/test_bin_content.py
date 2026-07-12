"""Phase F.1 bin-content metric tests (handoff F.1 §1-§2). CPU-only."""
import numpy as np
import pytest

from poscluster.analysis.bin_content import (
    ami, ari, rel_position_bins, within_bin_position_stats, same_bin_vs_distance,
    within_bin_and_matched_cosine, token_type_enrichment,
)


def test_ami_ari_identical_and_random():
    lab = np.repeat(np.arange(8), 50)
    assert ami(lab, lab) == pytest.approx(1.0, abs=1e-9)
    assert ari(lab, lab) == pytest.approx(1.0, abs=1e-9)
    rng = np.random.default_rng(0)
    r = rng.integers(0, 8, 400)
    assert abs(ami(lab, r)) < 0.05
    assert abs(ari(lab, r)) < 0.05


def test_rel_position_bins():
    assert list(rel_position_bins(10, 5)) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert rel_position_bins(1000, 16).max() == 15


def test_position_stats_contiguous_vs_scattered():
    n = 400
    contig = rel_position_bins(n, 8)           # each bin = contiguous position block
    scattered = np.tile(np.arange(8), n // 8)  # each bin spread across all positions
    sc = within_bin_position_stats(contig, n)
    ss = within_bin_position_stats(scattered, n)
    assert sc["norm_position_variance"] < ss["norm_position_variance"]   # contiguous = concentrated
    assert sc["max_contiguous_run"] > ss["max_contiguous_run"]


def test_same_bin_vs_distance_decreasing_for_contiguous():
    n = 2000
    lab = rel_position_bins(n, 20)             # contiguous position blocks
    c = same_bin_vs_distance(lab, n, n_bins=10, seed=0)
    p = np.array([x for x in c["p_same_bin"] if x is not None])
    assert p[0] > p[-1]                        # near pairs share a bin far more often


def test_semantic_gain_zero_for_random_labels():
    rng = np.random.default_rng(1)
    n, d = 1500, 32
    keys = rng.standard_normal((n, d))
    lab = rng.integers(0, 16, n)               # labels unrelated to key geometry
    out = within_bin_and_matched_cosine(lab, keys, n, seed=0)
    assert abs(out["semantic_gain"]) < 0.02    # no content structure -> ~0 gain


def test_semantic_gain_positive_for_geometric_bins():
    rng = np.random.default_rng(2)
    n, d = 1500, 16
    centers = rng.standard_normal((8, d)) * 3
    lab = rng.integers(0, 8, n)
    keys = centers[lab] + 0.3 * rng.standard_normal((n, d))   # same-bin keys are similar
    out = within_bin_and_matched_cosine(lab, keys, n, seed=0)
    assert out["semantic_gain"] > 0.1          # strong within-bin similarity


def test_token_type_enrichment_shapes():
    rng = np.random.default_rng(3)
    n = 800
    lab = rng.integers(0, 8, n)
    tok = rng.integers(0, 50, n)
    out = token_type_enrichment(lab, tok, n, seed=0)
    assert 0.0 <= out["same_bin_same_token_rate"] <= 1.0
    assert 0.0 <= out["random_same_token_rate"] <= 1.0
