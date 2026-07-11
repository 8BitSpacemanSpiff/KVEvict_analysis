"""Grouped oracle utility U(g, oracle) (protocol §3.4).

Within each group, oracle selection keeps the highest oracle-importance tokens up
to that group's allocated budget; U(g, oracle) = Σ_{i∈S_g} I_i. Retention slots
per group come from the frozen proportional allocation (§3.2).
"""
from __future__ import annotations

import numpy as np

from ..groupings.allocation import allocate


def grouping_utility(labels: np.ndarray, importance: np.ndarray, budget: int):
    """Return (U, retained_indices) for a grouping under matched budget.

    labels: [n] group id per token. importance: [n] oracle importance I_i.
    """
    labels = np.asarray(labels)
    importance = np.asarray(importance, dtype=np.float64)
    n = len(labels)
    G = int(labels.max()) + 1 if n else 0
    occ = np.bincount(labels, minlength=G)
    alloc = allocate(occ, budget)

    retained = []
    for g in range(G):
        k = int(alloc[g])
        if k <= 0:
            continue
        idx = np.nonzero(labels == g)[0]
        # highest-importance k tokens within the group
        top = idx[np.argsort(importance[idx], kind="stable")[::-1][:k]]
        retained.append(top)
    retained = np.concatenate(retained) if retained else np.array([], dtype=np.int64)
    U = float(importance[retained].sum())
    return U, retained
