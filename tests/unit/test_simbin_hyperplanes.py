"""SimBin-style hyperplane / hashing tests (handoff §21). CPU-only."""
import numpy as np
import pytest

from poscluster.simbin_style.hyperplanes import (
    num_bits_for_length, make_hyperplanes, hash_codes, hyperplane_margins,
)


def test_hyperplanes_orthonormal():
    H = make_hyperplanes(dim=128, num_bits=7, seed=0)
    assert H.shape == (128, 7)
    gram = H.T @ H
    assert np.allclose(gram, np.eye(7), atol=1e-10)   # orthonormal columns


def test_hyperplanes_deterministic_and_sign_fixed():
    H1 = make_hyperplanes(64, 6, seed=3)
    H2 = make_hyperplanes(64, 6, seed=3)
    assert np.array_equal(H1, H2)                      # deterministic
    for j in range(H1.shape[1]):
        col = H1[:, j]
        assert col[int(np.argmax(np.abs(col)))] > 0    # largest-|.| entry positive


def test_hyperplanes_reject_too_many_bits():
    with pytest.raises(ValueError):
        make_hyperplanes(dim=4, num_bits=5, seed=0)


def test_hash_codes_correct_and_deterministic():
    H = make_hyperplanes(8, 3, seed=1)
    K = np.random.default_rng(0).standard_normal((50, 8))
    codes = hash_codes(K, H)
    # recompute from bits explicitly
    bits = (K @ H >= 0).astype(np.int64)
    expect = sum(bits[:, j] * (1 << j) for j in range(3))
    assert np.array_equal(codes, expect)
    assert np.all(codes >= 0) and np.all(codes < 2 ** 3)
    assert np.array_equal(codes, hash_codes(K, H))     # deterministic


def test_zero_vector_hashes_to_all_ones_bit():
    H = make_hyperplanes(8, 3, seed=2)
    z = np.zeros((1, 8))
    # all projections == 0 -> bit (>=0) = 1 for every plane -> code = 2^3 - 1
    assert hash_codes(z, H)[0] == 2 ** 3 - 1


def test_num_bits_sqrt_scaling():
    assert num_bits_for_length(4096, "primary") == 6      # 0.5*log2(4096)=6
    assert num_bits_for_length(16384, "primary") == 7     # 0.5*log2(16384)=7
    # small/large bracket the primary
    for T in [3000, 4096, 12000, 16384, 20000]:
        s = num_bits_for_length(T, "small")
        p = num_bits_for_length(T, "primary")
        L = num_bits_for_length(T, "large")
        assert s <= p <= L and L - s <= 1
    assert num_bits_for_length(2, "primary") >= 1         # floor at 1


def test_possible_vs_nonempty_bins():
    T = 4096
    b = num_bits_for_length(T, "primary")
    possible = 2 ** b
    H = make_hyperplanes(128, b, seed=0)
    K = np.random.default_rng(0).standard_normal((T, 128))
    codes = hash_codes(K, H)
    nonempty = len(np.unique(codes))
    assert nonempty <= possible                          # non-empty ≤ possible
    assert possible == 64


def test_margins_shapes_and_nonneg():
    H = make_hyperplanes(16, 4, seed=0)
    K = np.random.default_rng(0).standard_normal((30, 16))
    Kc = K - K.mean(0)
    m = hyperplane_margins(Kc, H)
    for key in ("raw_margin", "normalized_margin", "minimum_margin"):
        assert m[key].shape == (30,)
        assert np.all(m[key] >= -1e-12)
    # normalized margins are cosines with unit vectors -> <= 1
    assert np.all(m["normalized_margin"] <= 1.0 + 1e-9)
    assert np.all(m["minimum_margin"] <= m["normalized_margin"] + 1e-12)
