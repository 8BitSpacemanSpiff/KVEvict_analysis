"""Metrics for the Grouping × Allocation study (amendment G1A §17).

All utilities are per experimental unit (doc, layer, head, C, budget). Aggregation
(seed-median collapse, example-clustered bootstrap) lives in the experiment/gate.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


# ----------------------------- retained utility ---------------------------- #
def retained_utility(u_grouped: float, u_none: float) -> float:
    """f = U_grouped / U_none (fraction of the no-grouping ceiling)."""
    return float(u_grouped) / float(u_none)


def regret(u_none: float, u_grouped: float) -> float:
    return float(u_none) - float(u_grouped)


def normalized_regret(f: float) -> float:
    return 1.0 - float(f)


def recovery(u_a: float, u_occupancy: float, u_oracle_optimal: float):
    """Recovery(A) = (U_A - U_occ) / (U_oracle_optimal - U_occ); NA if denom <= 0."""
    denom = float(u_oracle_optimal) - float(u_occupancy)
    if denom <= 0.0:
        return None
    return (float(u_a) - float(u_occupancy)) / denom


# --------------------------- density dispersion ---------------------------- #
def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative array (0 = equal, ->1 = concentrated)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    s = x.sum()
    if n == 0 or s <= 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) - (n + 1) * s) / (n * s))


def coefficient_of_variation(x: np.ndarray) -> float:
    """Population CV = std/mean (0 if mean == 0)."""
    x = np.asarray(x, dtype=np.float64)
    m = x.mean()
    if m == 0:
        return 0.0
    return float(x.std() / m)


def max_median_ratio(x: np.ndarray):
    """max/median; None if median <= 0."""
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    if med <= 0:
        return None
    return float(x.max() / med)


def density_dispersion(labels: np.ndarray, importance: np.ndarray, G: int) -> dict:
    """Importance density per group = Σ importance / occupancy, over NON-EMPTY groups,
    with CV / Gini / max-median ratio of that density vector."""
    labels = np.asarray(labels)
    importance = np.asarray(importance, dtype=np.float64)
    occ = np.bincount(labels, minlength=G).astype(np.float64)
    mass = np.bincount(labels, weights=importance, minlength=G).astype(np.float64)
    nz = occ > 0
    density = mass[nz] / occ[nz]
    return {
        "density": density.tolist(),
        "cv": coefficient_of_variation(density),
        "gini": gini(density),
        "max_median_ratio": max_median_ratio(density),
        "n_nonempty_groups": int(nz.sum()),
    }


# ------------------------------ quota mismatch ----------------------------- #
def quota_mismatch_l1(alloc: np.ndarray, alloc_oracle_optimal: np.ndarray, budget: int) -> float:
    """L1 distance between an allocator's quotas and the oracle-optimal quotas,
    normalized by the budget: Σ_g |slots_g - opt_g| / budget."""
    a = np.asarray(alloc, dtype=np.int64)
    o = np.asarray(alloc_oracle_optimal, dtype=np.int64)
    budget = int(budget)
    if budget <= 0:
        return 0.0
    return float(np.abs(a - o).sum()) / float(budget)


# --------------------- mechanism correlation (Spearman) -------------------- #
def spearman_point(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).correlation)


def spearman_clustered_bootstrap(x, y, doc_ids, n_boot: int = 10000, seed: int = 0,
                                 ci=(2.5, 97.5)) -> dict:
    """Spearman(x, y) with an example-clustered bootstrap CI (resample documents,
    keep all of a document's units together)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    doc_ids = np.asarray(doc_ids)
    docs = sorted(set(doc_ids.tolist()))
    by_doc = {d: np.nonzero(doc_ids == d)[0] for d in docs}
    point = spearman_point(x, y)
    rng = np.random.default_rng(seed)
    n = len(docs)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([by_doc[docs[i]] for i in pick])
        stats.append(spearman_point(x[idx], y[idx]))
    stats = np.asarray(stats, dtype=np.float64)
    finite = stats[np.isfinite(stats)]
    lo, hi = (float(np.percentile(finite, ci[0])), float(np.percentile(finite, ci[1]))) \
        if finite.size else (float("nan"), float("nan"))
    return {"spearman": point, "ci_low": lo, "ci_high": hi,
            "n_units": int(len(x)), "n_docs": n, "n_boot": n_boot}
