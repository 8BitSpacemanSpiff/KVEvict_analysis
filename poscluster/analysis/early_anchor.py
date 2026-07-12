"""Early-Established Anchor Status — analysis estimators (§5, §8, §9, §12).

Rank-based, position-aware. The position basis {p, p², p³, log(1+N−i)} is FROZEN and
used both to partial position from received mass (§5) and from movement (§12).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

EPS = 1e-9


def rank_percentile(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    return rankdata(x, method="average") / n if n else x


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")            # constant variable -> undefined
    return float(spearmanr(a, b).correlation)


def position_basis(positions, N):
    """[n, 5] design: intercept, p, p², p³, log(1+N−i) with p = i/(N−1)."""
    i = np.asarray(positions, dtype=np.float64)
    p = i / max(N - 1, 1)
    return np.column_stack([np.ones_like(p), p, p ** 2, p ** 3, np.log(1.0 + (N - i))])


def _residual_on(y_rank, Z):
    beta, *_ = np.linalg.lstsq(Z, y_rank, rcond=None)
    return y_rank - Z @ beta


def rank_residual_on_position(values, positions, N):
    """Residual of rank(values) after regressing on the frozen position basis (§5)."""
    return _residual_on(rankdata(values, method="average").astype(np.float64), position_basis(positions, N))


def partial_corr_position(y, x, positions, N):
    """Corr(y, x) with the position basis partialled from BOTH (rank-based)."""
    Z = position_basis(positions, N)
    ry = _residual_on(rankdata(y, method="average").astype(np.float64), Z)
    rx = _residual_on(rankdata(x, method="average").astype(np.float64), Z)
    d = np.linalg.norm(ry) * np.linalg.norm(rx)
    return float(ry @ rx / d) if d > 0 else float("nan")


def partial_corr_controls(y, x, controls):
    """Rank-based partial corr of y with x controlling for `controls` (list of arrays)."""
    Z = np.column_stack([np.ones(len(y))] + [rankdata(c, method="average").astype(np.float64) for c in controls])
    ry = _residual_on(rankdata(y, method="average").astype(np.float64), Z)
    rx = _residual_on(rankdata(x, method="average").astype(np.float64), Z)
    d = np.linalg.norm(ry) * np.linalg.norm(rx)
    return float(ry @ rx / d) if d > 0 else float("nan")


def absorption_controlled(mass, movement, R_start, positions, N):
    """Primary §12 estimate: ρ(mass, movement | R_start, p, p², p³) — rank-based."""
    Z = np.column_stack([np.ones(len(mass)),
                         rankdata(R_start, method="average").astype(np.float64)] + list(position_basis(positions, N).T[1:4]))
    rm = _residual_on(rankdata(mass, method="average").astype(np.float64), Z)
    rt = _residual_on(rankdata(movement, method="average").astype(np.float64), Z)
    d = np.linalg.norm(rm) * np.linalg.norm(rt)
    return float(rm @ rt / d) if d > 0 else float("nan")


def movement_toward_anchor(R_layer, R_next):
    """T = R_ℓ − R_{ℓ+1}; positive ⇒ percentile distance-rank decreased (toward anchor)."""
    return np.asarray(R_layer, dtype=np.float64) - np.asarray(R_next, dtype=np.float64)


# ------------------------- anchors / distances (shared) -------------------- #
def euclidean_distances(keys, exclude=None):
    K = np.asarray(keys, dtype=np.float64)
    mask = np.ones(len(K), bool) if exclude is None else ~exclude
    mu = K[mask].mean(0)
    return np.linalg.norm(K - mu, axis=1), mu


def angular_distances(keys, exclude=None):
    K = np.asarray(keys, dtype=np.float64)
    u = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-6)
    mask = np.ones(len(K), bool) if exclude is None else ~exclude
    s = u[mask].sum(0); a = s / (np.linalg.norm(s) + 1e-6)
    return 1.0 - u @ a, a


def anchor_cosine(mu_a, mu_b):
    return float(mu_a @ mu_b / (np.linalg.norm(mu_a) * np.linalg.norm(mu_b) + 1e-9))


def cone_profile(keys):
    """Exact mean pairwise cosine over distinct token pairs (§13)."""
    K = np.asarray(keys, dtype=np.float64)
    u = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-6)
    n = len(u); s = u.sum(0)
    return float((s @ s - n) / (n * (n - 1))) if n > 1 else 0.0
