"""Occupancy-matched random partition (protocol §3.1 rows 3a/3b): a uniformly
random labeling with EXACTLY the given occupancy counts. Each grouping is
compared against the random control matched to ITS OWN occupancy vector, so that
group-size imbalance is never mistaken for useful structure."""
from __future__ import annotations

import numpy as np


def random_matched(occupancy: np.ndarray, seed: int):
    occ = np.asarray(occupancy, dtype=np.int64)
    labels = np.repeat(np.arange(len(occ)), occ)   # exact counts per group
    rng = np.random.default_rng(seed)
    rng.shuffle(labels)                             # uniform over consistent assignments
    return labels.astype(np.int64), occ.copy()
