"""Phase D.1 — reconcile KeyDiff's ANGULAR score with RADIAL geometry (importance).

Separates three families that Phase D conflated:
  ANGULAR (KeyDiff cosine dissimilarity to an anchor):
    - pairwise_objective_score:          s(i) = −Σ_j cos(k_i, k_j)
    - normalized_anchor_exact_objective: s(i) = −cos(k_i, mean_j normalize(k_j))
    - raw_anchor_paper_evaluated_variant: s(i) = −cos(k_i, mean_j k_j)
  RADIAL: Euclidean residual ‖k_i − mean(K)‖ and key norm ‖k_i‖ (NOT KeyDiff).

Algebraic identity (⇒ rank-equivalence up to ties):
  Σ_j cos(k_i,k_j) = ⟨u_i, Σ_j u_j⟩ = N·‖μ_u‖·cos(k_i, μ_u),   u=normalize(k),
so pairwise_objective_score = (N·‖μ_u‖)·normalized_anchor_exact_objective, N·‖μ_u‖>0
→ identical ranking. The normalized anchor is thus the EXACT efficient form of the
pairwise objective. The raw-anchor variant is a distinct (paper-evaluated) statistic:
the KeyDiff paper reports using the raw-key mean in subsequent experiments even though
it is only near-rank-equivalent to the pairwise objective.

KeyDiff KEEPS high-score (angularly distinctive) tokens; a POSITIVE corr(score,
importance) means KeyDiff keeps the more important tokens (agrees).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def _unit(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return K / np.clip(np.linalg.norm(K, axis=1, keepdims=True), 1e-12, None)


def pairwise_objective_score(K: np.ndarray) -> np.ndarray:
    """s(i) = −Σ_j cos(k_i,k_j), computed in O(n·d) via the unit-sum identity."""
    U = _unit(K)
    return -(U @ U.sum(axis=0))


def normalized_anchor_exact_objective(K: np.ndarray) -> np.ndarray:
    """s(i) = −cos(k_i, mean_j normalize(k_j)) — exact efficient form of the pairwise
    objective (== upstream KeyDiffPress score)."""
    U = _unit(K)
    a = U.mean(axis=0)
    na = np.linalg.norm(a)
    if na == 0:
        return np.zeros(U.shape[0])
    return -(U @ (a / na))


def raw_anchor_paper_evaluated_variant(K: np.ndarray) -> np.ndarray:
    """s(i) = −cos(k_i, mean_j k_j) — raw-key-mean anchor (paper's evaluated variant)."""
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


def isolated_block_anchor_keydiff(K: np.ndarray, block: int = 128) -> np.ndarray:
    """Anchor-SCOPE diagnostic (a.k.a. within-block-anchor diagnostic): normalized-anchor
    KeyDiff score with an INDEPENDENT
    anchor inside each contiguous `block`-token slice (anchor = mean of that slice's
    normalized keys).

    This is NOT operational blockwise KeyDiff. Real blockwise KeyDiff (kvpress
    BlockPress) scores `current_retained_cache + incoming_block` together, evicts, and
    carries the resulting cache forward to the next block; the anchor there is over the
    surviving cache, not an isolated fresh slice. This function only probes how the
    score's ANCHOR SCOPE (global vs 128-local) shifts the importance association; treat
    its result strictly as an anchor-scope diagnostic, not a trajectory approximation."""
    K = np.asarray(K, dtype=np.float64)
    n = K.shape[0]
    out = np.zeros(n)
    for s in range(0, n, block):
        e = min(s + block, n)
        out[s:e] = normalized_anchor_exact_objective(K[s:e])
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


def predictor_diagnostics(cols, names) -> dict:
    """Rank-based collinearity diagnostics for the partial-correlation predictors.

    cols: list of predictor arrays (same length). Returns the Spearman correlation
    matrix, per-predictor VIF (1/(1−R²) from regressing each on the others), and the
    condition number sqrt(λ_max/λ_min) of the rank-correlation matrix.
    """
    R = np.column_stack([rankdata(c).astype(np.float64) for c in cols])
    p = R.shape[1]
    C = np.corrcoef(R, rowvar=False)
    vif = {}
    for j in range(p):
        others = [k for k in range(p) if k != j]
        Z = np.column_stack([np.ones(R.shape[0]), R[:, others]])
        beta, *_ = np.linalg.lstsq(Z, R[:, j], rcond=None)
        resid = R[:, j] - Z @ beta
        ss_tot = float(((R[:, j] - R[:, j].mean()) ** 2).sum())
        r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
        vif[names[j]] = float(1.0 / max(1e-9, 1.0 - r2))
    eig = np.linalg.eigvalsh(C)
    eig = np.clip(eig, 1e-12, None)
    cond = float(np.sqrt(eig.max() / eig.min()))
    return {"corr_matrix": {names[i]: {names[k]: float(C[i, k]) for k in range(p)} for i in range(p)},
            "vif": vif, "condition_number": cond}
