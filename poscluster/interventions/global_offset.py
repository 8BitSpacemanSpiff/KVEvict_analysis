"""Global-offset invariance negative control (protocol §2.4.4, handoff §9.4).

A common offset p'_i = p_i + Delta applies one shared orthogonal rotation R_Delta
to every key, because R_{p+Delta} R_p^{-1} = R_Delta independent of p. It is an
implementation self-test, NOT a causal intervention, and is excluded from
Delta_synth_lh.

Given captured pre-RoPE keys we can synthesize both conditions exactly and assert:
  1. pairwise cosine matrices unchanged (E0-T6),
  2. fixed centroids + data both rotated by R_Delta -> identical assignments,
     hence ARI == 1 (E0-T7),
  3. AMI with position bins unchanged (E0-T8).
"""
from __future__ import annotations

import numpy as np
import torch

from ..clustering.spherical_kmeans import assign_to_centroids, l2_normalize
from ..metrics.clustering_metrics import ari, position_ami
from ..capture.rope import RopeConfig, apply_rope


def offset_positions(positions: torch.Tensor, delta: int) -> torch.Tensor:
    return positions + int(delta)


def pairwise_cosine(x: np.ndarray) -> np.ndarray:
    unit = l2_normalize(x)
    return unit @ unit.T


def rotate_by_delta(vectors: np.ndarray, delta: int, rc: RopeConfig) -> np.ndarray:
    """Apply the shared rotation R_Delta to a set of head_dim vectors.

    R_Delta v == apply_rope(v, position=Delta): rotating a vector as if it sat at
    absolute position Delta yields the common offset rotation.
    """
    t = torch.as_tensor(vectors, dtype=torch.float32)
    pos = torch.full((t.shape[0],), float(delta))
    rotated = apply_rope(t, pos, rc)
    return rotated.numpy()


def check_global_offset_invariance(
    pre_rope_keys: np.ndarray,
    positions: np.ndarray,
    rc: RopeConfig,
    delta: int,
    n_clusters: int,
    seed: int,
    cos_tol: float = 1e-4,
    ami_tol: float = 1e-6,
) -> dict:
    """Run the three invariance checks on one (layer, head) capture.

    pre_rope_keys: [seq, head_dim] FP32.
    """
    from ..clustering.spherical_kmeans import spherical_kmeans

    pos_t = torch.as_tensor(positions, dtype=torch.float32)
    keys_t = torch.as_tensor(pre_rope_keys, dtype=torch.float32)

    post_orig = apply_rope(keys_t, pos_t, rc).numpy()
    post_off = apply_rope(keys_t, pos_t + int(delta), rc).numpy()

    # (1) pairwise cosine invariance
    cos_orig = pairwise_cosine(post_orig)
    cos_off = pairwise_cosine(post_off)
    max_cos_diff = float(np.max(np.abs(cos_orig - cos_off)))

    # (2) fixed-centroid rotated assignment -> identical labels -> ARI == 1
    res = spherical_kmeans(post_orig, n_clusters=n_clusters, seed=seed)
    labels_orig = res.labels
    rotated_centroids = rotate_by_delta(res.centroids, delta, rc)
    labels_off = assign_to_centroids(post_off, rotated_centroids)
    ari_val = ari(labels_orig, labels_off)

    # (3) AMI with position bins unchanged (relative bins are ordinal -> identical)
    n = post_orig.shape[0]
    ami_orig = position_ami(labels_orig, n)
    ami_off = position_ami(labels_off, n)
    ami_diff = abs(ami_orig - ami_off)

    return {
        "delta": int(delta),
        "n_clusters": int(n_clusters),
        "seed": int(seed),
        "max_pairwise_cosine_diff": max_cos_diff,
        "cosine_invariant": max_cos_diff <= cos_tol,
        "ari": ari_val,
        "ari_is_one": abs(ari_val - 1.0) <= 1e-9,
        "ami_orig": ami_orig,
        "ami_offset": ami_off,
        "ami_diff": ami_diff,
        "ami_invariant": ami_diff <= ami_tol,
    }
