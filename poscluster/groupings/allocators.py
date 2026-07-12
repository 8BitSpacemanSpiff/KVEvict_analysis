"""Slot-allocation rules for the Grouping × Allocation study (amendment G1A).

Every allocator returns an integer slot vector `alloc` with `alloc.sum() == budget`
and `alloc[g] <= occupancy[g]` for all g. Token selection *inside* each group is
always the true decode oracle (see `utility_from_allocation`); allocators differ
only in how many slots each group receives.

- A0 occupancy-proportional  -> reuses the FROZEN `allocation.allocate` (unchanged).
- A1 equal                   -> ~equal slots, capacity-capped, budget-conserving.
- A2 oracle-mass-proportional -> slots ∝ Σ oracle importance (diagnostic).
- A3 oracle-optimal marginal  -> global top-B counts; U == no-grouping ceiling.
- A4 KeyDiff-profiled         -> slots ∝ Σ max(KeyDiff score, 0), exact upstream score.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .allocation import allocate  # A0, frozen


# --------------------------------------------------------------------------- #
# shared capacity-aware weighted rounding (A1/A2/A4)                           #
# --------------------------------------------------------------------------- #
def weighted_allocate(weights: np.ndarray, occupancy: np.ndarray, budget: int) -> np.ndarray:
    """Allocate `budget` slots ∝ `weights`, each group capped at its occupancy.

    Largest-remainder on the weight shares, then cap overflow and redistribute to
    groups with spare capacity (same deterministic structure as `allocate`). If all
    weights are zero, falls back to occupancy-proportional allocation.
    """
    occ = np.asarray(occupancy, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    if len(w) != len(occ):
        raise ValueError("weights/occupancy length mismatch")
    G = len(occ)
    total = int(occ.sum())
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget >= total:
        return occ.copy()
    W = float(w.sum())
    if W <= 0.0:
        return allocate(occ, budget)  # no signal -> occupancy proportional

    shares = budget * w / W
    alloc = np.floor(shares).astype(np.int64)
    remainder = budget - int(alloc.sum())
    if remainder > 0:
        frac = shares - alloc
        # deterministic: larger fractional part, then larger weight, larger occ, lower idx
        order = sorted(range(G), key=lambda g: (-frac[g], -w[g], -occ[g], g))
        for g in order[:remainder]:
            alloc[g] += 1

    # cap at occupancy, redistribute overflow to spare-capacity groups (as in `allocate`)
    overflow = 0
    for g in range(G):
        if alloc[g] > occ[g]:
            overflow += alloc[g] - occ[g]
            alloc[g] = occ[g]
    while overflow > 0:
        spare = [g for g in range(G) if alloc[g] < occ[g]]
        if not spare:
            break
        spare.sort(key=lambda g: (-(occ[g] - alloc[g]), -occ[g], g))
        for g in spare:
            if overflow == 0:
                break
            alloc[g] += 1
            overflow -= 1

    assert int(alloc.sum()) == budget, (int(alloc.sum()), budget)
    assert np.all(alloc <= occ), "allocation exceeds occupancy"
    return alloc


def group_mass(labels: np.ndarray, values: np.ndarray, G: int) -> np.ndarray:
    """Σ of `values` within each group id 0..G-1."""
    labels = np.asarray(labels)
    values = np.asarray(values, dtype=np.float64)
    return np.bincount(labels, weights=values, minlength=G).astype(np.float64)


# --------------------------------------------------------------------------- #
# the five allocators                                                          #
# --------------------------------------------------------------------------- #
def alloc_occupancy(occ: np.ndarray, budget: int) -> np.ndarray:
    """A0 — frozen occupancy-proportional baseline."""
    return allocate(occ, budget)


def alloc_equal(occ: np.ndarray, budget: int) -> np.ndarray:
    """A1 — approximately equal slots per group, capacity-capped."""
    occ = np.asarray(occ, dtype=np.int64)
    return weighted_allocate(np.ones(len(occ), dtype=np.float64), occ, budget)


def alloc_oracle_mass(labels: np.ndarray, importance: np.ndarray, budget: int) -> np.ndarray:
    """A2 — slots ∝ Σ oracle importance in each group (diagnostic, oracle-informed)."""
    G = int(np.asarray(labels).max()) + 1
    occ = np.bincount(labels, minlength=G)
    mass = group_mass(labels, importance, G)
    return weighted_allocate(mass, occ, budget)


def alloc_oracle_optimal(labels: np.ndarray, importance: np.ndarray, budget: int) -> np.ndarray:
    """A3 — global top-B by oracle importance, counted per group.

    `utility_from_allocation(labels, importance, this)` == global top-B utility ==
    the no-grouping ceiling (the token-value invariant), for any grouping.
    """
    labels = np.asarray(labels)
    importance = np.asarray(importance, dtype=np.float64)
    G = int(labels.max()) + 1
    n = len(importance)
    budget = int(budget)
    if budget >= n:
        return np.bincount(labels, minlength=G).astype(np.int64)
    top = np.argsort(importance, kind="stable")[::-1][:budget]
    return np.bincount(labels[top], minlength=G).astype(np.int64)


def keydiff_scores(keys) -> np.ndarray:
    """Exact upstream KeyDiffPress score for one head's keys [n, d].

    score_i = -cosine_similarity(k_i, mean_j normalize(k_j)); higher = more
    distinctive (retained). Matches kvpress.presses.KeyDiffPress.score with the
    seq axis = dim 0 here (single (batch, head) slice).
    """
    K = torch.tensor(np.asarray(keys), dtype=torch.float32)  # copy (safetensors arrays are read-only)
    anchor = F.normalize(K, p=2, dim=-1).mean(dim=0, keepdim=True)  # [1, d]
    return (-F.cosine_similarity(K, anchor, dim=-1)).cpu().numpy().astype(np.float64)


def keydiff_retention_weight(keys) -> np.ndarray:
    """Non-negative KeyDiff retention weight per token = cosine distance to the mean
    key pattern = (1 - cos) = 1 + upstream_score, in [0, 2]. This is KeyDiff's stated
    retention criterion ("distance from the average key pattern"): more distinctive
    keys → larger weight. Monotonic in the exact upstream score, and non-degenerate
    (the raw -cos score is negative for essentially all tokens). See
    docs/AMENDMENT_G1A_grouping_allocation.md §A4.
    """
    return 1.0 + keydiff_scores(keys)  # 1 - cos(key, anchor) >= 0


def alloc_keydiff(labels: np.ndarray, keys, budget: int) -> np.ndarray:
    """A4 — slots ∝ Σ KeyDiff cosine-distance retention weight per group."""
    labels = np.asarray(labels)
    G = int(labels.max()) + 1
    occ = np.bincount(labels, minlength=G)
    mass = group_mass(labels, keydiff_retention_weight(keys), G)
    return weighted_allocate(mass, occ, budget)


# --------------------------------------------------------------------------- #
# utility under a fixed allocation (oracle selector inside each group)         #
# --------------------------------------------------------------------------- #
def utility_from_allocation(labels: np.ndarray, importance: np.ndarray, alloc: np.ndarray):
    """U = Σ of the top-`alloc[g]` oracle-importance tokens within each group g.

    Selection tie-break matches `metrics.utility.grouping_utility` exactly (stable
    argsort, descending), so A0 here reproduces the frozen G1 utility.
    """
    labels = np.asarray(labels)
    importance = np.asarray(importance, dtype=np.float64)
    alloc = np.asarray(alloc, dtype=np.int64)
    retained = []
    for g in range(len(alloc)):
        k = int(alloc[g])
        if k <= 0:
            continue
        idx = np.nonzero(labels == g)[0]
        if k >= len(idx):
            retained.append(idx)
        else:
            retained.append(idx[np.argsort(importance[idx], kind="stable")[::-1][:k]])
    retained = np.concatenate(retained) if retained else np.array([], dtype=np.int64)
    return float(importance[retained].sum()), retained
