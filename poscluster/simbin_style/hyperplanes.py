"""SimBin-style orthogonal LSH hyperplanes and sign-bit hashing (handoff §11.4).

Hyperplane normals are the left-singular vectors of a seeded Gaussian matrix (so
they are orthonormal), with a deterministic sign convention. Keys are hashed by the
signs of their projections onto the hyperplanes; the bit vector is packed into an
integer bin code. Everything is deterministic given (dim, num_bits, seed).
"""
from __future__ import annotations

import numpy as np


def num_bits_for_length(context_length: int, mode: str = "primary") -> int:
    """SimBin bin scaling: possible bins ≈ sqrt(context_length) ⇒ bits ≈ 0.5·log2(T).

    mode: 'small' = floor, 'primary' = round, 'large' = ceil (≈ sqrt(T)/2, sqrt(T),
    2·sqrt(T) possible bins). Always ≥ 1.
    """
    x = 0.5 * np.log2(max(int(context_length), 2))
    if mode == "small":
        b = int(np.floor(x))
    elif mode == "large":
        b = int(np.ceil(x))
    else:
        b = int(np.round(x))
    return max(1, b)


def make_hyperplanes(dim: int, num_bits: int, seed: int) -> np.ndarray:
    """Return [dim, num_bits] orthonormal hyperplane normals (columns), deterministic.

    num_bits <= dim required (SVD gives at most `dim` orthonormal directions).
    Sign convention: each column's largest-magnitude entry is made positive (ties →
    lowest index), so orientation is fixed regardless of SVD sign ambiguity.
    """
    if num_bits > dim:
        raise ValueError(f"num_bits {num_bits} > dim {dim}: cannot orthogonalize")
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, num_bits))
    U, _, _ = np.linalg.svd(G, full_matrices=False)  # U: [dim, num_bits], orthonormal columns
    H = np.asarray(U, dtype=np.float64)
    for j in range(num_bits):
        col = H[:, j]
        idx = int(np.argmax(np.abs(col)))  # argmax returns first max on ties
        if col[idx] < 0:
            H[:, j] = -col
    return H


def hash_codes(keys_centered: np.ndarray, hyperplanes: np.ndarray) -> np.ndarray:
    """Bin code per token: pack sign bits of projections into an integer.

    bit_ij = 1[(k_i · h_j) >= 0]; code_i = Σ_j bit_ij · 2^j. Zero projections map to
    bit 1 (>= 0) deterministically. Returns int64 [n].
    """
    keys_centered = np.asarray(keys_centered, dtype=np.float64)
    proj = keys_centered @ hyperplanes            # [n, num_bits]
    bits = (proj >= 0.0).astype(np.int64)         # [n, num_bits]
    powers = (1 << np.arange(bits.shape[1], dtype=np.int64))
    return (bits * powers).sum(axis=1)            # [n]


def hyperplane_margins(keys_centered: np.ndarray, hyperplanes: np.ndarray) -> dict:
    """Per-token margins to the hyperplanes (handoff §9.3).

    raw_margin_i        = mean_j |(k_i-μ) · h_j|
    normalized_margin_i = mean_j |normalize(k_i-μ) · h_j|
    minimum_margin_i    = min_j  |normalize(k_i-μ) · h_j|
    """
    K = np.asarray(keys_centered, dtype=np.float64)
    proj = K @ hyperplanes                          # [n, B]
    nrm = np.linalg.norm(K, axis=1, keepdims=True)
    unit_proj = proj / np.clip(nrm, 1e-12, None)    # projections of the unit vector
    ap = np.abs(proj)
    aup = np.abs(unit_proj)
    return {
        "raw_margin": ap.mean(axis=1),
        "normalized_margin": aup.mean(axis=1),
        "minimum_margin": aup.min(axis=1),
    }
