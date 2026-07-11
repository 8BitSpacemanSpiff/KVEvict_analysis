"""Spherical k-means on L2-normalized keys (cosine geometry, protocol §2.3).

Gate implementation per handoff §10.1: L2-normalize keys and run deterministic
KMeans in FP32 with n_init=1 (seeds explicitly enumerated), fixed max_iter/tol.
No MiniBatchKMeans in the primary gate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms < eps):
        raise ValueError("Zero-norm key encountered before normalization (handoff §10.3).")
    return x / norms


@dataclass
class ClusteringResult:
    labels: np.ndarray
    centroids: np.ndarray  # in normalized space
    inertia: float
    n_iter: int
    converged: bool


def spherical_kmeans(
    keys: np.ndarray,
    n_clusters: int,
    seed: int,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> ClusteringResult:
    if not np.all(np.isfinite(keys)):
        raise ValueError("NaN/inf key encountered (handoff §10.3).")
    unit = l2_normalize(keys)
    km = KMeans(
        n_clusters=n_clusters,
        n_init=1,
        random_state=seed,
        max_iter=max_iter,
        tol=tol,
    )
    labels = km.fit_predict(unit)
    converged = km.n_iter_ < max_iter
    return ClusteringResult(
        labels=labels,
        centroids=km.cluster_centers_,
        inertia=float(km.inertia_),
        n_iter=int(km.n_iter_),
        converged=converged,
    )


def assign_to_centroids(keys: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Nearest-centroid assignment matching sklearn KMeans (Euclidean distance to
    the given centroids, computed on L2-normalized keys — the same space the
    centroids were fit in). Centroids are NOT re-normalized: KMeans centroids are
    means of unit vectors and generally have norm < 1, and Euclidean nearest to
    them is what `KMeans.predict` uses. Using Euclidean here makes the
    global-offset rotated-centroid reassignment provably label-identical, because
    the RoPE offset R_Delta is orthogonal (norm- and distance-preserving)."""
    unit = l2_normalize(keys)
    # ||u - c||^2 = ||u||^2 - 2 u.c + ||c||^2 ; ||u||^2 constant across c -> argmin over (||c||^2 - 2 u.c)
    d = (centroids ** 2).sum(axis=1)[None, :] - 2.0 * (unit @ centroids.T)
    return np.argmin(d, axis=1)
