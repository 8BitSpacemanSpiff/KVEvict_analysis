"""Proportional retention allocation (protocol §3.2, handoff §13.3, frozen).

Retention slots per group are allocated **proportional to group occupancy**,
identical across grouping rows 1–3. Deterministic largest-remainder (Hamilton)
rounding; no group may receive more slots than its occupancy; overflow is
redistributed while conserving the total budget.
"""
from __future__ import annotations

import numpy as np


def allocate(occupancy: np.ndarray, budget: int) -> np.ndarray:
    """Return integer slots per group, summing exactly to `budget`, each ≤ occupancy.

    occupancy: non-negative counts per group (sum = total tokens). budget ≤ total.
    """
    occ = np.asarray(occupancy, dtype=np.int64)
    total = int(occ.sum())
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget >= total:
        return occ.copy()  # retain everything

    # largest-remainder proportional allocation
    shares = budget * occ / total
    alloc = np.floor(shares).astype(np.int64)
    remainder = budget - int(alloc.sum())
    if remainder > 0:
        frac = shares - alloc
        # deterministic tie-break: larger fractional part, then larger occupancy, then lower index
        order = sorted(range(len(occ)), key=lambda g: (-frac[g], -occ[g], g))
        for g in order[:remainder]:
            alloc[g] += 1

    # cap at occupancy, redistribute overflow to groups with spare capacity
    overflow = 0
    for g in range(len(occ)):
        if alloc[g] > occ[g]:
            overflow += alloc[g] - occ[g]
            alloc[g] = occ[g]
    while overflow > 0:
        spare = [g for g in range(len(occ)) if alloc[g] < occ[g]]
        if not spare:
            break  # cannot place more (budget <= total guarantees this won't happen)
        # give to groups with most remaining capacity first (then larger occ, lower idx)
        spare.sort(key=lambda g: (-(occ[g] - alloc[g]), -occ[g], g))
        for g in spare:
            if overflow == 0:
                break
            alloc[g] += 1
            overflow -= 1

    assert int(alloc.sum()) == budget, (int(alloc.sum()), budget)
    assert np.all(alloc <= occ), "allocation exceeds occupancy"
    return alloc
