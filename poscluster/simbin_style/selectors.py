"""Within-bin eviction selectors and global baselines (handoff §13).

Given bin labels and a per-bin eviction count e_g, a selector chooses WHICH e_g tokens
to evict from each bin by an eviction-priority key: the e_g tokens with the SMALLEST
key are evicted (stable tie-break by token index). Retained = the rest.

  - oldest  : key = context position      → evict the oldest (smallest-position) tokens
  - random  : key = seeded random         → evict random tokens
  - keydiff : key = normalized-anchor KeyDiff score → evict LOWEST-score (least distinctive)
  - oracle  : key = decode-oracle importance → evict LEAST important (diagnostic)

Global baselines are the single-bin case (one bin over all tokens, e = E).
"""
from __future__ import annotations

import numpy as np


def evict_within_bins(labels: np.ndarray, evictions: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """Return a boolean RETAINED mask. In each bin g, evict the `evictions[g]` tokens
    with the smallest `priority` (stable by index)."""
    labels = np.asarray(labels)
    priority = np.asarray(priority, dtype=np.float64)
    e = np.asarray(evictions, dtype=np.int64)
    retained = np.ones(len(labels), dtype=bool)
    for g in range(len(e)):
        eg = int(e[g])
        if eg <= 0:
            continue
        idx = np.nonzero(labels == g)[0]
        if eg >= len(idx):
            retained[idx] = False
            continue
        evict = idx[np.argsort(priority[idx], kind="stable")[:eg]]
        retained[evict] = False
    return retained


def priority_key(selector: str, n: int, positions: np.ndarray, keydiff: np.ndarray,
                 oracle: np.ndarray, seed: int) -> np.ndarray:
    """Per-token eviction-priority (smaller ⇒ evicted first) for a named selector."""
    if selector == "oldest":
        return positions.astype(np.float64)                 # smallest position = oldest = evicted
    if selector == "random":
        return np.random.default_rng(seed).random(n)
    if selector == "keydiff":
        return keydiff.astype(np.float64)                   # lowest KeyDiff score evicted
    if selector == "oracle":
        return oracle.astype(np.float64)                    # least important evicted
    raise ValueError(f"unknown selector {selector!r}")


def retained_mask(labels, evictions, selector, positions, keydiff, oracle, seed):
    pr = priority_key(selector, len(labels), positions, keydiff, oracle, seed)
    return evict_within_bins(labels, evictions, pr)


def global_retained_mask(n: int, E: int, selector: str, positions, keydiff, oracle, seed):
    """Single-bin (no grouping) baseline: evict E tokens globally by the selector."""
    labels = np.zeros(n, dtype=np.int64)
    return retained_mask(labels, np.array([E], dtype=np.int64), selector,
                         positions, keydiff, oracle, seed)
