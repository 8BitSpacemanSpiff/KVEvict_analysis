"""Learned key-cluster grouping (protocol §3.1 row 1): spherical k-means on the
post-RoPE keys, C groups. Returns per-token group labels and the occupancy vector."""
from __future__ import annotations

import numpy as np

from ..clustering.spherical_kmeans import spherical_kmeans


def learned_clusters(keys: np.ndarray, C: int, seed: int):
    labels = spherical_kmeans(keys, C, seed).labels
    occ = np.bincount(labels, minlength=C)
    return labels, occ
