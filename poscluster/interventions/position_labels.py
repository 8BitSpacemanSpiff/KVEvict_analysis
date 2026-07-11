"""Relative-position bin labels (protocol §2.6, §2.4.3).

For the identity/real condition the label is r_i = floor(R * i / T) over the token
ordinal i. For synthetic conditions the label must be computed from the
*assigned* positions p' (never the original positions). We use a rank-based
definition so it (a) equals floor(R*i/T) exactly when positions are the contiguous
0..T-1 sequence, and (b) is well-defined for any reassignment: the label of a
token is R * (rank of its assigned position) / T, floored. R=16 fixed.
"""
from __future__ import annotations

import numpy as np


def relative_bins(positions: np.ndarray, R: int = 16) -> np.ndarray:
    positions = np.asarray(positions)
    T = positions.shape[0]
    # rank of each position among all assigned positions (0 = smallest)
    order = np.argsort(positions, kind="stable")
    ranks = np.empty(T, dtype=np.int64)
    ranks[order] = np.arange(T)
    return np.floor(R * ranks / T).astype(np.int64)
