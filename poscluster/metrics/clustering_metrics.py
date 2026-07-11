"""Cluster/position association metrics (protocol §2.6).

AMI (adjusted, not raw NMI) between cluster assignment and position bin, and ARI
for label-agnostic comparison of two clusterings (handoff §10.2).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def relative_position_bins(n_tokens: int, R: int = 16) -> np.ndarray:
    """r_i = floor(R * i / T), R=16 fixed (protocol §2.6)."""
    i = np.arange(n_tokens)
    return np.floor(R * i / n_tokens).astype(np.int64)


def position_ami(labels: np.ndarray, n_tokens: int, R: int = 16) -> float:
    bins = relative_position_bins(n_tokens, R)
    return float(adjusted_mutual_info_score(bins, labels))


def ami(a: np.ndarray, b: np.ndarray) -> float:
    return float(adjusted_mutual_info_score(a, b))


def ari(a: np.ndarray, b: np.ndarray) -> float:
    return float(adjusted_rand_score(a, b))
