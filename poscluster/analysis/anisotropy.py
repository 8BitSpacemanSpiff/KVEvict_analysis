"""Anisotropy / low-dimensional-concentration metrics (handoff §9.2-9.3).

Terminology: centred PCA concentration is reported as "low-dimensional
concentration", NOT equated with an anisotropic cone (handoff §9.2, §22).
"""
from __future__ import annotations

import numpy as np


def _unit(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return K / np.clip(np.linalg.norm(K, axis=1, keepdims=True), 1e-12, None)


def mean_resultant_length(K: np.ndarray) -> float:
    """MRL = ||mean_i normalize(k_i)||, in [0,1]; 1 ⇒ perfectly aligned directions."""
    return float(np.linalg.norm(_unit(K).mean(axis=0)))


def mean_pairwise_cosine(K: np.ndarray, n_pairs: int = 20000, seed: int = 0) -> float:
    """Mean cosine over deterministically sampled distinct token pairs."""
    U = _unit(K)
    n = U.shape[0]
    if n < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    max_pairs = n * (n - 1) // 2
    if max_pairs <= n_pairs:  # exhaustive
        i, j = np.triu_indices(n, k=1)
    else:
        i = rng.integers(0, n, n_pairs)
        j = rng.integers(0, n, n_pairs)
        m = i != j
        i, j = i[m], j[m]
    return float((U[i] * U[j]).sum(axis=1).mean())


def axis_alignment(K: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """cos(k_i, axis) per token."""
    U = _unit(K)
    a = np.asarray(axis, dtype=np.float64)
    an = np.linalg.norm(a)
    if an == 0:
        return np.zeros(U.shape[0])
    return U @ (a / an)


def _spectrum(M: np.ndarray) -> np.ndarray:
    """Sorted-desc non-negative eigenvalues of a symmetric PSD matrix."""
    w = np.linalg.eigvalsh(M)
    w = np.clip(w, 0.0, None)
    return np.sort(w)[::-1]


def effective_rank(eigs: np.ndarray) -> float:
    """exp(Shannon entropy of the normalized eigenvalue distribution)."""
    e = np.asarray(eigs, dtype=np.float64)
    s = e.sum()
    if s <= 0:
        return 0.0
    p = e / s
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def concentration(K: np.ndarray, centered: bool) -> dict:
    """Spectral concentration of the second-moment (uncentred) or covariance (centred)
    matrix: top / top-5 / top-10 eigenvalue fractions and effective rank."""
    X = np.asarray(K, dtype=np.float64)
    if centered:
        X = X - X.mean(axis=0, keepdims=True)
    n = X.shape[0]
    M = (X.T @ X) / max(n, 1)
    eigs = _spectrum(M)
    tot = eigs.sum()
    frac = (lambda k: float(eigs[:k].sum() / tot) if tot > 0 else 0.0)
    return {
        "top1_fraction": frac(1),
        "top5_fraction": frac(5),
        "top10_fraction": frac(10),
        "effective_rank": effective_rank(eigs),
    }


def global_metrics(K: np.ndarray, axis: np.ndarray, n_pairs: int = 20000, seed: int = 0) -> dict:
    """All global anisotropy metrics for one [n, d] key matrix."""
    unc = concentration(K, centered=False)
    cen = concentration(K, centered=True)
    return {
        "mean_resultant_length": mean_resultant_length(K),
        "mean_pairwise_cosine": mean_pairwise_cosine(K, n_pairs, seed),
        "mean_axis_alignment": float(axis_alignment(K, axis).mean()),
        "uncentered_top1": unc["top1_fraction"], "uncentered_top5": unc["top5_fraction"],
        "uncentered_top10": unc["top10_fraction"], "uncentered_effective_rank": unc["effective_rank"],
        "centered_top1": cen["top1_fraction"], "centered_top5": cen["top5_fraction"],
        "centered_top10": cen["top10_fraction"], "centered_effective_rank": cen["effective_rank"],
    }


def token_metrics(K: np.ndarray, mu: np.ndarray, axis: np.ndarray) -> dict:
    """Per-token geometry (handoff §9.3)."""
    X = np.asarray(K, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    resid = X - m
    return {
        "distance_to_mean": np.linalg.norm(resid, axis=1),
        "axis_alignment": axis_alignment(K, axis),
        "key_norm": np.linalg.norm(X, axis=1),
        "centered_residual_norm": np.linalg.norm(resid, axis=1),
    }
