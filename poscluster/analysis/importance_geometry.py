"""Importance × geometry association helpers (handoff §8, §9.4-9.5).

Importance is ALWAYS the true decode oracle (never KeyDiff/cluster/distance).
Contrasts are low vs high oracle importance; position-matched contrasts control for
relative position so a geometry effect is not just a position effect.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

EPS = 1e-12


def log_importance(importance: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(importance, dtype=np.float64) + EPS)


def importance_tertiles(importance: np.ndarray) -> np.ndarray:
    """0 = bottom 20%, 1 = middle 60%, 2 = top 20% (handoff §8)."""
    imp = np.asarray(importance, dtype=np.float64)
    lo, hi = np.quantile(imp, [0.2, 0.8])
    lab = np.ones(len(imp), dtype=np.int64)
    lab[imp <= lo] = 0
    lab[imp >= hi] = 2
    return lab


def quintiles(importance: np.ndarray) -> np.ndarray:
    imp = np.asarray(importance, dtype=np.float64)
    edges = np.quantile(imp, [0.2, 0.4, 0.6, 0.8])
    return np.searchsorted(edges, imp, side="right").astype(np.int64)


def sink_recent_flags(n: int, n_sink: int = 4, n_recent: int = 128):
    idx = np.arange(n)
    return idx < n_sink, idx >= (n - n_recent)


def spearman_importance(metric: np.ndarray, importance: np.ndarray) -> float:
    m = np.asarray(metric, dtype=np.float64)
    imp = np.asarray(importance, dtype=np.float64)
    if len(m) < 3 or np.all(m == m[0]) or np.all(imp == imp[0]):
        return float("nan")
    return float(spearmanr(m, imp).correlation)


def bottom_top_quintile_diff(metric: np.ndarray, importance: np.ndarray) -> float:
    """mean(metric | bottom-importance quintile) − mean(metric | top-importance quintile).

    Positive ⇒ the metric is LARGER for low-importance tokens (the A2-A5 direction for
    distance/alignment/margin-style metrics where 'low importance' is predicted high)."""
    q = quintiles(importance)
    lo = metric[q == 0]
    hi = metric[q == 4]
    if lo.size == 0 or hi.size == 0:
        return float("nan")
    return float(np.mean(lo) - np.mean(hi))


def position_matched_diff(metric: np.ndarray, importance: np.ndarray, n_pos_bins: int = 10,
                          mask: np.ndarray = None) -> float:
    """Within-relative-position-bin low−high importance contrast, aggregated.

    Splits tokens into `n_pos_bins` equal-width relative-position bins BY THEIR
    ORIGINAL index and the ORIGINAL sequence length; in each bin compares below-median
    vs above-median importance tokens; returns the occupancy-weighted mean of
    (mean_low − mean_high). Masking (e.g. sink/recent exclusion) removes tokens but
    does NOT recompute/compress their relative positions (handoff §9.5, D.1 §4)."""
    metric = np.asarray(metric, dtype=np.float64)
    importance = np.asarray(importance, dtype=np.float64)
    N = len(metric)                       # ORIGINAL sequence length (before masking)
    orig_idx = np.arange(N)
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)
        metric, importance, orig_idx = metric[keep], importance[keep], orig_idx[keep]
    n = len(metric)
    if n < 2 * n_pos_bins:
        return float("nan")
    # relative-position bin from ORIGINAL index / ORIGINAL length (positions not compressed)
    pos_bin = np.minimum((n_pos_bins * orig_idx // N).astype(np.int64), n_pos_bins - 1)
    diffs, weights = [], []
    for b in range(n_pos_bins):
        m = pos_bin == b
        if m.sum() < 4:
            continue
        imp_b = importance[m]
        med = np.median(imp_b)
        low = metric[m][imp_b < med]
        high = metric[m][imp_b >= med]
        if low.size == 0 or high.size == 0:
            continue
        diffs.append(np.mean(low) - np.mean(high))
        weights.append(m.sum())
    if not diffs:
        return float("nan")
    w = np.asarray(weights, dtype=np.float64)
    return float(np.average(diffs, weights=w))
