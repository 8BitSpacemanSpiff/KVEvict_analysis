"""Uniform random position permutation intervention (protocol §2.4.3, handoff §9.2).

Reassign the observed position indices across tokens, preserving the position
*distribution* while breaking the original content-position pairing. Pre-RoPE
keys are kept fixed; the caller applies RoPE at the reassigned positions.
Positional AMI is computed against the reassigned positions.
"""
from __future__ import annotations

import hashlib

import numpy as np


def permute_positions(positions: np.ndarray, seed: int) -> dict:
    """Return a permutation of `positions` and reproducible metadata.

    The multiset of positions is preserved exactly (it is a permutation).
    """
    positions = np.asarray(positions)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(positions.shape[0])
    new_positions = positions[perm]
    perm_hash = hashlib.sha256(perm.astype(np.int64).tobytes()).hexdigest()
    return {
        "scheme": "permutation",
        "seed": int(seed),
        "permutation": perm,
        "new_positions": new_positions,
        "permutation_sha256": perm_hash,
        "multiset_preserved": bool(np.array_equal(np.sort(new_positions), np.sort(positions))),
    }
