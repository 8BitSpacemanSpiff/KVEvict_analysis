"""No-grouping ceiling (protocol §3.1 row 4): a single group over all tokens."""
from __future__ import annotations

import numpy as np


def no_grouping(seq_len: int):
    labels = np.zeros(seq_len, dtype=np.int64)
    occ = np.array([seq_len], dtype=np.int64)
    return labels, occ
