"""Eviction-count allocation across bins (handoff §12). SimBin-style Webster
apportionment distributes the NUMBER OF EVICTIONS proportional to bin occupancy.

For bin g with occupancy n_g and total evictions E:
  target e_g ≈ E·n_g/N,   Σ_g e_g = E,   0 ≤ e_g ≤ n_g.

Webster (Sainte-Laguë) is a highest-averages rule with priority n_g/(e_g+0.5); the
next eviction goes to the eligible bin (e_g<n_g) of maximum priority, ties broken by
lowest bin id. Hamilton (largest-remainder) and equal allocation are provided for the
allocation-rule comparison; both are capacity-capped and budget-conserving.
"""
from __future__ import annotations

import numpy as np

from ..groupings.allocation import allocate
from ..groupings.allocators import weighted_allocate


def webster_evictions(occupancy: np.ndarray, E: int) -> np.ndarray:
    """Webster/Sainte-Laguë highest-averages allocation of E evictions over bins.

    Vectorized exact form: the k-th eviction assigned to bin g (k=1..n_g) has priority
    n_g/(k−0.5); the E globally-highest priorities are selected. Deterministic
    tie-break by lower bin id. Equivalent to the sequential priority = n_g/(e_g+0.5)
    rule, O(N log N) instead of O(E·G).
    """
    occ = np.asarray(occupancy, dtype=np.int64)
    G = len(occ)
    N = int(occ.sum())
    E = int(E)
    if E <= 0:
        return np.zeros(G, dtype=np.int64)
    if E >= N:
        return occ.copy()
    # per-eviction priorities for every (bin, k) with k=1..n_g
    bins = np.repeat(np.arange(G), occ)
    ks = np.concatenate([np.arange(1, n + 1) for n in occ]) if N else np.array([], dtype=np.int64)
    prio = occ[bins] / (ks - 0.5)
    # select E highest priorities; tie-break: higher priority first, then lower bin id
    order = np.lexsort((bins, -prio))          # primary −prio (asc), secondary bins (asc)
    chosen = bins[order[:E]]
    e = np.bincount(chosen, minlength=G).astype(np.int64)
    assert int(e.sum()) == E and np.all(e <= occ)
    return e


def hamilton_evictions(occupancy: np.ndarray, E: int) -> np.ndarray:
    """Largest-remainder (Hamilton) allocation of E evictions, capped at occupancy."""
    return allocate(np.asarray(occupancy, dtype=np.int64), int(E))


def equal_evictions(occupancy: np.ndarray, E: int) -> np.ndarray:
    """Approximately equal evictions per bin, capacity-capped and budget-conserving."""
    occ = np.asarray(occupancy, dtype=np.int64)
    return weighted_allocate(np.ones(len(occ), dtype=np.float64), occ, int(E))


ALLOCATORS = {"webster": webster_evictions, "hamilton": hamilton_evictions, "equal": equal_evictions}
