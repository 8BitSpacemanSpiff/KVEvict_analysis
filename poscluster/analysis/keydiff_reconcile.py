"""Phase D.1 — reconcile KeyDiff's ANGULAR score with RADIAL geometry (importance).

Separates three families that Phase D conflated:
  ANGULAR (KeyDiff): cosine dissimilarity to an anchor.
    - pairwise:          s_pair(i) = −Σ_j cos(k_i, k_j)
    - normalized-anchor: s_norm(i) = −cos(k_i, mean_j normalize(k_j))   [kvpress KeyDiffPress]
    - raw-anchor:        s_raw(i)  = −cos(k_i, mean_j k_j)              [paper approximation]
  RADIAL: Euclidean residual ‖k_i − mean(K)‖ and key norm ‖k_i‖ (NOT KeyDiff).

Algebraic identity (⇒ rank-equivalence up to ties):
  Σ_j cos(k_i,k_j) = ⟨u_i, Σ_j u_j⟩ = N·‖μ_u‖·cos(k_i, μ_u),   u=normalize(k),
so s_pair = (N·‖μ_u‖)·s_norm with N·‖μ_u‖>0 → identical ranking.

KeyDiff KEEPS high-score (distinctive) tokens; a POSITIVE corr(score, importance)
means KeyDiff keeps the more important tokens (agrees).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def _unit(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return K / np.clip(np.linalg.norm(K, axis=1, keepdims=True), 1e-12, None)


def pairwise_keydiff(K: np.ndarray) -> np.ndarray:
    """s_pair(i) = −Σ_j cos(k_i,k_j), computed in O(n·d) via the unit-sum identity."""
    U = _unit(K)
    return -(U @ U.sum(axis=0))


def normalized_anchor_keydiff(K: np.ndarray) -> np.ndarray:
    """s_norm(i) = −cos(k_i, mean_j normalize(k_j)) — exact upstream KeyDiffPress score."""
    U = _unit(K)
    a = U.mean(axis=0)
    na = np.linalg.norm(a)
    if na == 0:
        return np.zeros(U.shape[0])
    return -(U @ (a / na))


def raw_anchor_keydiff(K: np.ndarray) -> np.ndarray:
    """s_raw(i) = −cos(k_i, mean_j k_j) — raw-mean anchor approximation."""
    U = _unit(K)
    mu = np.asarray(K, dtype=np.float64).mean(axis=0)
    nm = np.linalg.norm(mu)
    if nm == 0:
        return np.zeros(U.shape[0])
    return -(U @ (mu / nm))


def euclidean_residual(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return np.linalg.norm(K - K.mean(axis=0, keepdims=True), axis=1)


def key_norm(K: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(K, dtype=np.float64), axis=1)


def block_local_keydiff(K: np.ndarray, block: int = 128) -> np.ndarray:
    """KeyDiff normalized-anchor score with a per-block anchor (B=128 boundaries):
    within each contiguous block the anchor is the mean of that block's normalized
    keys. Approximates the block-wise upstream trajectory offline (handoff D.1 §8)."""
    K = np.asarray(K, dtype=np.float64)
    n = K.shape[0]
    out = np.zeros(n)
    for s in range(0, n, block):
        e = min(s + block, n)
        out[s:e] = normalized_anchor_keydiff(K[s:e])
    return out


def rank_equivalence(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman between two score vectors; 1.0 ⇒ identical ranking up to ties."""
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def partial_spearman(y: np.ndarray, x: np.ndarray, controls) -> float:
    """Rank-based partial correlation of y with x, controlling for `controls`
    (list of arrays). Ranks everything, residualizes x and y on the controls by
    least squares, returns Pearson of the residuals."""
    y = rankdata(y).astype(np.float64)
    x = rankdata(x).astype(np.float64)
    if not controls:
        cx, cy = x - x.mean(), y - y.mean()
        d = np.linalg.norm(cx) * np.linalg.norm(cy)
        return float(cx @ cy / d) if d > 0 else float("nan")
    Z = np.column_stack([rankdata(c).astype(np.float64) for c in controls])
    Z = np.column_stack([np.ones(len(y)), Z])            # intercept
    beta_x, *_ = np.linalg.lstsq(Z, x, rcond=None)
    beta_y, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ beta_x
    ry = y - Z @ beta_y
    d = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(rx @ ry / d) if d > 0 else float("nan")
